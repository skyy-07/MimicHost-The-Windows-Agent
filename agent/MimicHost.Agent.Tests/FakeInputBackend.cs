using MimicHost.Agent.Input;

namespace MimicHost.Agent.Tests;

/// <summary>
/// Test double for <see cref="IInputBackend"/> that never emits OS input and
/// thread-safely records every invocation for assertions.
/// </summary>
public sealed class FakeInputBackend : IInputBackend
{
    public sealed record MoveCall(int X, int Y);
    public sealed record ButtonCall(string Button, bool Down);
    public sealed record KeyCall(string Key, bool Down);
    public sealed record RecordedCall(string Kind, object? Value);

    private readonly object _lock = new();
    private readonly List<RecordedCall> _calls = new();
    private int _disposeCount;

    public string Name { get; init; } = "fake";
    public bool SupportsHardwareLevel { get; init; }

    public int DisposeCount => Volatile.Read(ref _disposeCount);

    public IReadOnlyList<RecordedCall> Calls
    {
        get
        {
            lock (_lock)
            {
                return _calls.ToArray();
            }
        }
    }

    public int CallCount
    {
        get
        {
            lock (_lock)
            {
                return _calls.Count;
            }
        }
    }

    public void Move(int x, int y) => Record("move", new MoveCall(x, y));

    public void Button(string button, bool down) => Record("button", new ButtonCall(button, down));

    public void Wheel(int delta) => Record("wheel", delta);

    public void Key(string key, bool down) => Record("key", new KeyCall(key, down));

    public void Text(string text) => Record("text", text);

    public void Clear()
    {
        lock (_lock)
        {
            _calls.Clear();
        }
    }

    public void Dispose()
    {
        Interlocked.Increment(ref _disposeCount);
    }

    private void Record(string kind, object? value)
    {
        lock (_lock)
        {
            _calls.Add(new RecordedCall(kind, value));
        }
    }
}
