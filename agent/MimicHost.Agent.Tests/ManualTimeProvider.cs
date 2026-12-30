namespace MimicHost.Agent.Tests;

/// <summary>
/// Minimal deterministic <see cref="TimeProvider"/> for testing session limits
/// and cancellable <c>sleep</c> delays without real-time waits.
/// </summary>
public sealed class ManualTimeProvider : TimeProvider
{
    private readonly object _lock = new();
    private readonly DateTimeOffset _start;
    private readonly List<ManualTimer> _timers = new();
    private readonly List<TimeSpan> _scheduledDueTimes = new();
    private readonly List<Waiter> _scheduledWaiters = new();
    private readonly List<Waiter> _disposedWaiters = new();
    private DateTimeOffset _now;
    private int _disposedCount;

    public ManualTimeProvider(DateTimeOffset? start = null)
    {
        _start = start ?? new DateTimeOffset(2026, 1, 1, 0, 0, 0, TimeSpan.Zero);
        _now = _start;
    }

    public override long TimestampFrequency => TimeSpan.TicksPerSecond;

    public IReadOnlyList<TimeSpan> ScheduledDueTimes
    {
        get
        {
            lock (_lock)
            {
                return _scheduledDueTimes.ToArray();
            }
        }
    }

    public int DisposedTimerCount
    {
        get
        {
            lock (_lock)
            {
                return _disposedCount;
            }
        }
    }

    public override DateTimeOffset GetUtcNow()
    {
        lock (_lock)
        {
            return _now;
        }
    }

    public override long GetTimestamp()
    {
        lock (_lock)
        {
            return (_now - _start).Ticks;
        }
    }

    public override ITimer CreateTimer(TimerCallback callback, object? state, TimeSpan dueTime, TimeSpan period)
    {
        ArgumentNullException.ThrowIfNull(callback);
        var timer = new ManualTimer(this, callback, state);
        lock (_lock)
        {
            _timers.Add(timer);
        }
        timer.Change(dueTime, period);
        return timer;
    }

    public void Advance(TimeSpan delta)
    {
        if (delta < TimeSpan.Zero)
        {
            throw new ArgumentOutOfRangeException(nameof(delta), "delta must be non-negative");
        }

        List<(TimerCallback Callback, object? State)> due = new();
        lock (_lock)
        {
            _now += delta;
            for (int i = _timers.Count - 1; i >= 0; i--)
            {
                var timer = _timers[i];
                if (timer.TryTakeDue(_now, out var callback, out var state))
                {
                    due.Add((callback, state));
                }
            }
        }

        foreach (var (callback, state) in due)
        {
            callback(state);
        }
    }

    public Task WaitForScheduledTimerCountAsync(int expectedCount, CancellationToken cancellationToken = default)
    {
        lock (_lock)
        {
            if (_scheduledDueTimes.Count >= expectedCount)
            {
                return Task.CompletedTask;
            }
            var waiter = new Waiter(expectedCount);
            _scheduledWaiters.Add(waiter);
            return waiter.Task.WaitAsync(cancellationToken);
        }
    }

    public Task WaitForDisposedTimerCountAsync(int expectedCount, CancellationToken cancellationToken = default)
    {
        lock (_lock)
        {
            if (_disposedCount >= expectedCount)
            {
                return Task.CompletedTask;
            }
            var waiter = new Waiter(expectedCount);
            _disposedWaiters.Add(waiter);
            return waiter.Task.WaitAsync(cancellationToken);
        }
    }

    private void RecordScheduled(TimeSpan dueTime)
    {
        List<TaskCompletionSource>? toSignal = null;
        lock (_lock)
        {
            _scheduledDueTimes.Add(dueTime);
            toSignal = CollectSignaled(_scheduledWaiters, _scheduledDueTimes.Count);
        }
        Signal(toSignal);
    }

    private void OnTimerDisposed(ManualTimer timer)
    {
        List<TaskCompletionSource>? toSignal = null;
        lock (_lock)
        {
            if (_timers.Remove(timer))
            {
                _disposedCount++;
                toSignal = CollectSignaled(_disposedWaiters, _disposedCount);
            }
        }
        Signal(toSignal);
    }

    private static List<TaskCompletionSource>? CollectSignaled(List<Waiter> waiters, int currentCount)
    {
        List<TaskCompletionSource>? ready = null;
        for (int i = waiters.Count - 1; i >= 0; i--)
        {
            if (currentCount >= waiters[i].TargetCount)
            {
                ready ??= new List<TaskCompletionSource>();
                ready.Add(waiters[i].Source);
                waiters.RemoveAt(i);
            }
        }
        return ready;
    }

    private static void Signal(List<TaskCompletionSource>? sources)
    {
        if (sources is null) return;
        foreach (var source in sources)
        {
            source.TrySetResult();
        }
    }

    private sealed class Waiter
    {
        public Waiter(int targetCount)
        {
            TargetCount = targetCount;
            Source = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        }

        public int TargetCount { get; }
        public TaskCompletionSource Source { get; }
        public Task Task => Source.Task;
    }

    private sealed class ManualTimer : ITimer
    {
        private readonly ManualTimeProvider _owner;
        private readonly TimerCallback _callback;
        private readonly object? _state;
        private DateTimeOffset? _dueAt;
        private TimeSpan _period = Timeout.InfiniteTimeSpan;
        private bool _disposed;

        public ManualTimer(ManualTimeProvider owner, TimerCallback callback, object? state)
        {
            _owner = owner;
            _callback = callback;
            _state = state;
        }

        public bool Change(TimeSpan dueTime, TimeSpan period)
        {
            bool fireImmediately = false;
            bool recordScheduled = false;
            lock (_owner._lock)
            {
                if (_disposed) return false;
                _period = period;
                if (dueTime == Timeout.InfiniteTimeSpan)
                {
                    _dueAt = null;
                }
                else if (dueTime <= TimeSpan.Zero)
                {
                    _dueAt = period > TimeSpan.Zero ? _owner._now + period : null;
                    fireImmediately = true;
                }
                else
                {
                    _dueAt = _owner._now + dueTime;
                    recordScheduled = true;
                }
            }

            if (recordScheduled)
            {
                _owner.RecordScheduled(dueTime);
            }

            if (fireImmediately)
            {
                ThreadPool.QueueUserWorkItem(_ =>
                {
                    lock (_owner._lock)
                    {
                        if (_disposed) return;
                    }
                    _callback(_state);
                });
            }

            return true;
        }

        public bool TryTakeDue(DateTimeOffset now, out TimerCallback callback, out object? state)
        {
            if (!_disposed && _dueAt is DateTimeOffset dueAt && now >= dueAt)
            {
                _dueAt = _period > TimeSpan.Zero ? now + _period : null;
                callback = _callback;
                state = _state;
                return true;
            }

            callback = null!;
            state = null;
            return false;
        }

        public void Dispose()
        {
            lock (_owner._lock)
            {
                if (_disposed) return;
                _disposed = true;
                _dueAt = null;
            }
            _owner.OnTimerDisposed(this);
        }

        public ValueTask DisposeAsync()
        {
            Dispose();
            return ValueTask.CompletedTask;
        }
    }
}
