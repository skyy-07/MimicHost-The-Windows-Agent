using System.Collections.Concurrent;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using MimicHost.Agent.Protocol;
using Xunit;

namespace MimicHost.Agent.Tests;

public sealed class AgentServerTests
{
    private static readonly TimeSpan TestTimeout = TimeSpan.FromSeconds(5);
    private static readonly TimeSpan ConnectRefusedTimeout = TimeSpan.FromSeconds(10);

    [Fact]
    public async Task Hello_RejectsInvalidMissingEmptyAndNonStringToken_ThenAcceptsValidToken()
    {
        var policy = new AgentPolicy { Token = "secret-token" };
        await using var harness = await ServerHarness.StartAsync(policy);
        using var client = await harness.ConnectAsync();

        await client.SendRequestOnlyAsync(1, "hello", new { token = "wrong" });
        using (var c1 = new CancellationTokenSource(TestTimeout))
            await harness.Time.WaitForScheduledTimerCountAsync(1, c1.Token);
        harness.Time.Advance(TimeSpan.FromMilliseconds(200));
        var wrong = await client.ReadReplyAsync();
        Assert.Equal(1, wrong.Id);
        Assert.False(wrong.Ok);
        Assert.Equal("invalid handshake token", wrong.Error);

        await client.SendRequestOnlyAsync(2, "hello");
        using (var c2 = new CancellationTokenSource(TestTimeout))
            await harness.Time.WaitForScheduledTimerCountAsync(2, c2.Token);
        harness.Time.Advance(TimeSpan.FromMilliseconds(400));
        var missing = await client.ReadReplyAsync();
        Assert.Equal(2, missing.Id);
        Assert.False(missing.Ok);
        Assert.Equal("invalid handshake token", missing.Error);

        await client.SendRequestOnlyAsync(3, "hello", new { token = "" });
        using (var c3 = new CancellationTokenSource(TestTimeout))
            await harness.Time.WaitForScheduledTimerCountAsync(3, c3.Token);
        harness.Time.Advance(TimeSpan.FromMilliseconds(800));
        var empty = await client.ReadReplyAsync();
        Assert.Equal(3, empty.Id);
        Assert.False(empty.Ok);
        Assert.Equal("invalid handshake token", empty.Error);

        await client.SendRequestOnlyAsync(4, "hello", new { token = 123 });
        using (var c4 = new CancellationTokenSource(TestTimeout))
            await harness.Time.WaitForScheduledTimerCountAsync(4, c4.Token);
        harness.Time.Advance(TimeSpan.FromMilliseconds(1600));
        var nonString = await client.ReadReplyAsync();
        Assert.Equal(4, nonString.Id);
        Assert.False(nonString.Ok);
        Assert.Equal("invalid handshake token", nonString.Error);

        var accepted = await client.SendRequestAsync(5, "hello", new { token = "secret-token" });
        Assert.Equal(5, accepted.Id);
        Assert.True(accepted.Ok);
        Assert.Equal("MimicHost.Agent", accepted.GetDataString("agent"));
        Assert.Equal("fake", accepted.GetDataString("backend"));
        Assert.Equal(1, accepted.GetDataInt("protocol"));
        Assert.False(accepted.GetDataBool("launch_enabled"));

        var ping = await client.SendRequestAsync(6, "ping");
        Assert.Equal(6, ping.Id);
        Assert.True(ping.Ok);
        Assert.NotNull(ping.GetDataString("pong"));
    }

    [Fact]
    public async Task Hello_WhenTokenUnconfigured_AcceptsHelloWithoutToken()
    {
        await using var harness = await ServerHarness.StartAsync(new AgentPolicy());
        using var client = await harness.ConnectAsync();

        var reply = await client.SendRequestAsync(1, "hello");

        Assert.Equal(1, reply.Id);
        Assert.True(reply.Ok);
        Assert.Equal("MimicHost.Agent", reply.GetDataString("agent"));
        Assert.Equal("fake", reply.GetDataString("backend"));
    }

    [Theory]
    [InlineData("ping")]
    [InlineData("capabilities")]
    [InlineData("move")]
    [InlineData("sleep")]
    [InlineData("launch")]
    [InlineData("abort")]
    public async Task CommandsBeforeHandshake_ReturnHandshakeRequired_AndDoNotInvokeInput(string op)
    {
        var policy = new AgentPolicy { Token = "secret-token" };
        await using var harness = await ServerHarness.StartAsync(policy);
        using var client = await harness.ConnectAsync();

        var reply = await client.SendRequestAsync(10, op, new { x = 0.5, y = 0.5, ms = 100, executable = "notepad.exe" });

        Assert.Equal(10, reply.Id);
        Assert.False(reply.Ok);
        Assert.Equal("handshake required", reply.Error);
        Assert.Equal(0, harness.Input.CallCount);
        Assert.False(harness.ServerTask.IsCompleted);
    }

    [Fact]
    public async Task MalformedJson_ReturnsError_AndKeepsConnectionUsable()
    {
        await using var harness = await ServerHarness.StartAsync(new AgentPolicy());
        using var client = await harness.ConnectAsync();

        await client.SendRawLineAsync("{not valid json");
        var reply = await client.ReadReplyAsync();

        Assert.Equal(0, reply.Id);
        Assert.False(reply.Ok);
        Assert.NotNull(reply.Error);
        Assert.StartsWith("malformed json:", reply.Error);

        var ping = await client.SendRequestAsync(2, "ping");
        Assert.True(ping.Ok);
        Assert.Equal(2, ping.Id);
    }

    [Fact]
    public async Task EmptyRequest_ReturnsError_AndBlankLineIsSkipped()
    {
        await using var harness = await ServerHarness.StartAsync(new AgentPolicy());
        using var client = await harness.ConnectAsync();

        await client.SendRawLineAsync("");
        await client.SendRawLineAsync("null");
        var emptyReply = await client.ReadReplyAsync();

        Assert.Equal(0, emptyReply.Id);
        Assert.False(emptyReply.Ok);
        Assert.Equal("empty request", emptyReply.Error);

        var ping = await client.SendRequestAsync(7, "ping");
        Assert.True(ping.Ok);
        Assert.Equal(7, ping.Id);
    }

    [Fact]
    public async Task EmptyObjectAndUnknownOp_ReturnExpectedErrors()
    {
        await using var harness = await ServerHarness.StartAsync(new AgentPolicy());
        using var client = await harness.ConnectAsync();

        await client.SendRawLineAsync("{}");
        var emptyObjectReply = await client.ReadReplyAsync();
        Assert.Equal(0, emptyObjectReply.Id);
        Assert.False(emptyObjectReply.Ok);
        Assert.Equal("unknown op ''", emptyObjectReply.Error);

        var unknownReply = await client.SendRequestAsync(42, "no_such_op");
        Assert.Equal(42, unknownReply.Id);
        Assert.False(unknownReply.Ok);
        Assert.Equal("unknown op 'no_such_op'", unknownReply.Error);
    }

    [Fact]
    public async Task Launch_WhenDisallowedByPolicy_ReturnsPolicyErrorWithoutLaunching()
    {
        await using var harness = await ServerHarness.StartAsync(AgentPolicy.DenyAll);
        using var client = await harness.ConnectAsync();

        var reply = await client.SendRequestAsync(50, "launch", new { executable = "notepad.exe" });

        Assert.Equal(50, reply.Id);
        Assert.False(reply.Ok);
        Assert.Equal("process launching is disabled (start the agent with --allow-launch)", reply.Error);
    }

    [Fact]
    public async Task InputOps_RecordInvocationsOnFakeBackend()
    {
        await using var harness = await ServerHarness.StartAsync(new AgentPolicy());
        using var client = await harness.ConnectAsync();

        Assert.True((await client.SendRequestAsync(1, "move", new { x = 0.5, y = 0.5 })).Ok);
        Assert.True((await client.SendRequestAsync(2, "button", new { button = "right", down = true, x = 0.0, y = 1.0 })).Ok);
        Assert.True((await client.SendRequestAsync(3, "wheel", new { delta = -120 })).Ok);
        Assert.True((await client.SendRequestAsync(4, "key", new { key = "enter", down = true })).Ok);
        Assert.True((await client.SendRequestAsync(5, "text", new { text = "hello" })).Ok);

        var calls = harness.Input.Calls;
        Assert.Equal(6, calls.Count);
        Assert.Equal("move", calls[0].Kind);
        Assert.Equal("move", calls[1].Kind);
        Assert.Equal(new FakeInputBackend.ButtonCall("right", true), calls[2].Value);
        Assert.Equal(-120, calls[3].Value);
        Assert.Equal(new FakeInputBackend.KeyCall("enter", true), calls[4].Value);
        Assert.Equal("hello", calls[5].Value);
    }

    [Fact]
    public async Task ClientReplacement_ClosesAndDisposesPreviousExactlyOnce_AndDoesNotLeakReplies()
    {
        await using var harness = await ServerHarness.StartAsync(new AgentPolicy());
        using var client1 = await harness.ConnectAsync();

        var firstPing = await client1.SendRequestAsync(100, "ping");
        Assert.Equal(100, firstPing.Id);
        Assert.True(firstPing.Ok);

        // Start an uncompleted sleep on client 1 so replacement cancels it in flight.
        await client1.SendRequestOnlyAsync(101, "sleep", new { ms = 60_000 });
        using var waitCts = new CancellationTokenSource(TestTimeout);
        await harness.Time.WaitForScheduledTimerCountAsync(1, waitCts.Token);

        using var client2 = await harness.ConnectAsync();

        await harness.WaitForSessionDisposedAsync(1);
        Assert.Equal(1, harness.GetSessionDisposeCount(1));
        await client1.ExpectDisconnectAsync();

        var client2Ping = await client2.SendRequestAsync(200, "ping");
        Assert.Equal(200, client2Ping.Id);
        Assert.True(client2Ping.Ok);

        // Advance past client 1's sleep duration to verify no delayed reply leaks to client 2.
        harness.Time.Advance(TimeSpan.FromSeconds(60));
        var client2FollowUp = await client2.SendRequestAsync(201, "ping");
        Assert.Equal(201, client2FollowUp.Id);
        Assert.True(client2FollowUp.Ok);

        await harness.DisposeAsync();
        Assert.Equal(1, harness.GetSessionDisposeCount(1));
        Assert.Equal(1, harness.GetSessionDisposeCount(2));
    }

    [Fact]
    public async Task ClientReplacement_WhenPreviousClientIdleInRead_ClosesPreviousOnceAndIsolatesAuth()
    {
        var policy = new AgentPolicy { Token = "secret-token" };
        await using var harness = await ServerHarness.StartAsync(policy);
        using var client1 = await harness.ConnectAsync();

        Assert.True((await client1.SendRequestAsync(1, "hello", new { token = "secret-token" })).Ok);
        Assert.True((await client1.SendRequestAsync(2, "ping")).Ok);

        using var client2 = await harness.ConnectAsync();

        await harness.WaitForSessionDisposedAsync(1);
        Assert.Equal(1, harness.GetSessionDisposeCount(1));
        await client1.ExpectDisconnectAsync();

        // Replacement session must authenticate independently rather than inheriting client 1's auth.
        var unauthenticated = await client2.SendRequestAsync(3, "ping");
        Assert.Equal(3, unauthenticated.Id);
        Assert.False(unauthenticated.Ok);
        Assert.Equal("handshake required", unauthenticated.Error);

        Assert.True((await client2.SendRequestAsync(4, "hello", new { token = "secret-token" })).Ok);
        var moveReply = await client2.SendRequestAsync(5, "move", new { x = 0.25, y = 0.75 });
        Assert.Equal(5, moveReply.Id);
        Assert.True(moveReply.Ok);
        Assert.Single(harness.Input.Calls);
        Assert.Equal("move", harness.Input.Calls[0].Kind);

        await harness.DisposeAsync();
        Assert.Equal(1, harness.GetSessionDisposeCount(1));
        Assert.Equal(1, harness.GetSessionDisposeCount(2));
    }

    [Fact]
    public async Task Sleep_DoesNotHoldDispatchLock_AndCompletesWhenTimeAdvances()
    {
        await using var harness = await ServerHarness.StartAsync(new AgentPolicy());
        using var client = await harness.ConnectAsync();

        await client.SendRequestOnlyAsync(1, "sleep", new { ms = 30_000 });
        using var waitCts = new CancellationTokenSource(TestTimeout);
        await harness.Time.WaitForScheduledTimerCountAsync(1, waitCts.Token);

        // Check from another thread so Monitor.TryEnter detects whether sleep holds _dispatchLock.
        bool lockAcquired = await Task.Run(() => harness.Server.TryAcquireDispatchLockForTest())
            .WaitAsync(TestTimeout);
        Assert.True(lockAcquired);

        harness.Time.Advance(TimeSpan.FromSeconds(30));

        var reply = await client.ReadReplyAsync();
        Assert.Equal(1, reply.Id);
        Assert.True(reply.Ok);
    }

    [Fact]
    public async Task Sleep_ClampsNegativeAndExcessiveDurations()
    {
        await using var harness = await ServerHarness.StartAsync(new AgentPolicy());
        using var client = await harness.ConnectAsync();

        // Negative duration clamps to 0 ms and completes without scheduling a timer.
        var negativeReply = await client.SendRequestAsync(1, "sleep", new { ms = -500 });
        Assert.True(negativeReply.Ok);
        Assert.Empty(harness.Time.ScheduledDueTimes);

        // Duration above 60_000 ms clamps to 60_000 ms.
        await client.SendRequestOnlyAsync(2, "sleep", new { ms = 999_999 });
        using var waitCts = new CancellationTokenSource(TestTimeout);
        await harness.Time.WaitForScheduledTimerCountAsync(1, waitCts.Token);
        Assert.Equal(TimeSpan.FromMilliseconds(60_000), harness.Time.ScheduledDueTimes[0]);

        harness.Time.Advance(TimeSpan.FromMilliseconds(60_000));
        var clampedReply = await client.ReadReplyAsync();
        Assert.Equal(2, clampedReply.Id);
        Assert.True(clampedReply.Ok);
    }

    [Fact]
    public async Task Sleep_IsCancelledByClientReplacement_AndAllowsConcurrentDispatch()
    {
        await using var harness = await ServerHarness.StartAsync(new AgentPolicy());
        using var client1 = await harness.ConnectAsync();

        await client1.SendRequestOnlyAsync(1, "sleep", new { ms = 60_000 });
        using var scheduledCts = new CancellationTokenSource(TestTimeout);
        await harness.Time.WaitForScheduledTimerCountAsync(1, scheduledCts.Token);

        using var client2 = await harness.ConnectAsync();

        using var disposedCts = new CancellationTokenSource(TestTimeout);
        await harness.Time.WaitForDisposedTimerCountAsync(1, disposedCts.Token);
        await harness.WaitForSessionDisposedAsync(1);
        await client1.ExpectDisconnectAsync();

        // Replacement client dispatches immediately without advancing ManualTimeProvider past the 60s sleep.
        var move = await client2.SendRequestAsync(2, "move", new { x = 0.5, y = 0.5 });
        Assert.Equal(2, move.Id);
        Assert.True(move.Ok);
        Assert.Single(harness.Input.Calls);

        var ping = await client2.SendRequestAsync(3, "ping");
        Assert.Equal(3, ping.Id);
        Assert.True(ping.Ok);
    }

    [Fact]
    public async Task Sleep_IsCancelledByAbortCancellation()
    {
        await using var harness = await ServerHarness.StartAsync(new AgentPolicy());
        using var client = await harness.ConnectAsync();

        await client.SendRequestOnlyAsync(1, "sleep", new { ms = 60_000 });
        using var scheduledCts = new CancellationTokenSource(TestTimeout);
        await harness.Time.WaitForScheduledTimerCountAsync(1, scheduledCts.Token);

        harness.ServerCts.Cancel();

        using var disposedCts = new CancellationTokenSource(TestTimeout);
        await harness.Time.WaitForDisposedTimerCountAsync(1, disposedCts.Token);
        await harness.ServerTask.WaitAsync(TestTimeout);
        await client.ExpectDisconnectAsync();
        Assert.Equal(0, harness.Input.CallCount);
    }

    [Fact]
    public async Task AbortOp_ReturnsStoppingReply_AndStopsListener()
    {
        await using var harness = await ServerHarness.StartAsync(new AgentPolicy());
        using var client = await harness.ConnectAsync();

        var reply = await client.SendRequestAsync(9, "abort");
        Assert.Equal(9, reply.Id);
        Assert.True(reply.Ok);
        Assert.True(reply.GetDataBool("stopping"));

        await harness.ServerTask.WaitAsync(TestTimeout);
        await client.ExpectDisconnectAsync();
        await harness.ExpectListenerStoppedAsync();
    }

    [Fact]
    public async Task MaxSession_OnDispatch_ReturnsError_AndStopsListener()
    {
        var policy = new AgentPolicy { MaxSession = TimeSpan.FromMinutes(5) };
        await using var harness = await ServerHarness.StartAsync(policy);
        using var client = await harness.ConnectAsync();

        harness.Time.Advance(TimeSpan.FromMinutes(5));
        var boundaryPing = await client.SendRequestAsync(1, "ping");
        Assert.True(boundaryPing.Ok);

        harness.Time.Advance(TimeSpan.FromMilliseconds(1));
        var expiredReply = await client.SendRequestAsync(2, "ping");

        Assert.Equal(2, expiredReply.Id);
        Assert.False(expiredReply.Ok);
        Assert.Equal("session limit reached; stopping", expiredReply.Error);

        await harness.ServerTask.WaitAsync(TestTimeout);
        await client.ExpectDisconnectAsync();
        await harness.ExpectListenerStoppedAsync();
    }

    [Fact]
    public async Task MaxSession_OnSleep_ReturnsErrorWithoutDelaying_AndStopsListener()
    {
        var policy = new AgentPolicy { MaxSession = TimeSpan.FromMinutes(5) };
        await using var harness = await ServerHarness.StartAsync(policy);
        using var client = await harness.ConnectAsync();

        harness.Time.Advance(TimeSpan.FromMinutes(5) + TimeSpan.FromSeconds(1));
        var reply = await client.SendRequestAsync(3, "sleep", new { ms = 60_000 });

        Assert.Equal(3, reply.Id);
        Assert.False(reply.Ok);
        Assert.Equal("session limit reached; stopping", reply.Error);
        Assert.Empty(harness.Time.ScheduledDueTimes);

        await harness.ServerTask.WaitAsync(TestTimeout);
        await client.ExpectDisconnectAsync();
        await harness.ExpectListenerStoppedAsync();
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task AbortAndMaxSession_AfterClientReplacement_DeliverReplyOnlyToActiveClient(bool useAbortOp)
    {
        var policy = new AgentPolicy { MaxSession = TimeSpan.FromMinutes(5) };
        await using var harness = await ServerHarness.StartAsync(policy);
        using var client1 = await harness.ConnectAsync();
        Assert.True((await client1.SendRequestAsync(1, "ping")).Ok);

        using var client2 = await harness.ConnectAsync();
        await harness.WaitForSessionDisposedAsync(1);
        await client1.ExpectDisconnectAsync();

        if (useAbortOp)
        {
            var abortReply = await client2.SendRequestAsync(55, "abort");
            Assert.Equal(55, abortReply.Id);
            Assert.True(abortReply.Ok);
            Assert.True(abortReply.GetDataBool("stopping"));
        }
        else
        {
            harness.Time.Advance(TimeSpan.FromMinutes(5) + TimeSpan.FromSeconds(1));
            var limitReply = await client2.SendRequestAsync(77, "ping");
            Assert.Equal(77, limitReply.Id);
            Assert.False(limitReply.Ok);
            Assert.Equal("session limit reached; stopping", limitReply.Error);
        }

        await harness.ServerTask.WaitAsync(TestTimeout);
        await client2.ExpectDisconnectAsync();
        await harness.ExpectListenerStoppedAsync();
    }

    [Fact]
    public async Task Dispose_CancelsPendingReadPromptly()
    {
        await using var harness = await ServerHarness.StartAsync(new AgentPolicy());
        using var client = await harness.ConnectAsync();

        // Confirm the session is established and now waiting in ReadLineAsync.
        Assert.True((await client.SendRequestAsync(1, "ping")).Ok);

        await Task.Run(harness.Server.Dispose).WaitAsync(TestTimeout);
        await harness.ServerTask.WaitAsync(TestTimeout);
        await client.ExpectDisconnectAsync();
        Assert.Equal(1, harness.Input.DisposeCount);
    }

    [Fact]
    public async Task Hello_AfterMaxFailedAttempts_DisconnectsClient()
    {
        var policy = new AgentPolicy { Token = "secret-token" };
        await using var harness = await ServerHarness.StartAsync(policy);
        using var client = await harness.ConnectAsync();

        for (int attempt = 1; attempt <= AgentServer.MaxFailedAuthAttempts; attempt++)
        {
            await client.SendRequestOnlyAsync(attempt, "hello", new { token = "wrong" });
            using var waitCts = new CancellationTokenSource(TestTimeout);
            await harness.Time.WaitForScheduledTimerCountAsync(attempt, waitCts.Token);
            harness.Time.Advance(TimeSpan.FromMilliseconds(AgentServer.MaxAuthFailureDelayMs));
            var reply = await client.ReadReplyAsync();
            Assert.Equal(attempt, reply.Id);
            Assert.False(reply.Ok);
            Assert.Equal("invalid handshake token", reply.Error);
        }

        await client.ExpectDisconnectAsync();
        await harness.WaitForSessionDisposedAsync(1);
    }

    [Fact]
    public async Task OversizedLine_ReturnsErrorAndDisconnects()
    {
        await using var harness = await ServerHarness.StartAsync(new AgentPolicy());
        using var client = await harness.ConnectAsync();

        string oversized = new string('a', AgentServer.MaxRequestLineLength + 16);
        await client.SendRawNoNewlineAsync(oversized);
        var reply = await client.ReadReplyAsync();

        Assert.Equal(0, reply.Id);
        Assert.False(reply.Ok);
        Assert.NotNull(reply.Error);
        Assert.Contains("maximum length", reply.Error);
        await client.ExpectDisconnectAsync();
    }

    [Fact]
    public async Task BoundedLineReader_HandlesSplitCrLfAndMultipleLines()
    {
        var reader = new AgentServer.BoundedLineReader(new StringReader("one\r\ntwo\nthree"), 16);
        var r1 = await reader.ReadLineAsync(CancellationToken.None);
        var r2 = await reader.ReadLineAsync(CancellationToken.None);
        var r3 = await reader.ReadLineAsync(CancellationToken.None);
        var r4 = await reader.ReadLineAsync(CancellationToken.None);

        Assert.Equal(new AgentServer.BoundedLineResult("one", false), r1);
        Assert.Equal(new AgentServer.BoundedLineResult("two", false), r2);
        Assert.Equal(new AgentServer.BoundedLineResult("three", false), r3);
        Assert.Equal(new AgentServer.BoundedLineResult(null, false), r4);
    }

    [Theory]
    [InlineData(double.NaN, 0.5)]
    [InlineData(0.5, double.NaN)]
    [InlineData(double.PositiveInfinity, 0.5)]
    [InlineData(0.5, double.NegativeInfinity)]
    public void ScaleNormalisedPoint_RejectsNonFiniteCoordinates(double nx, double ny)
    {
        Assert.Throws<ArgumentException>(() =>
            AgentServer.ScaleNormalisedPoint(nx, ny, 0, 0, 1920, 1080));
    }

    [Fact]
    public async Task Move_RejectsNonNumericOrInfiniteCoordinates()
    {
        await using var harness = await ServerHarness.StartAsync(new AgentPolicy());
        using var client = await harness.ConnectAsync();

        var nonNumeric = await client.SendRequestAsync(1, "move", new { x = "bad", y = 0.5 });
        Assert.False(nonNumeric.Ok);
        Assert.Equal("coordinates must be finite numbers", nonNumeric.Error);
        Assert.Equal(0, harness.Input.CallCount);
    }

    [Fact]
    public async Task Dispose_CancelsPendingSleepDelayPromptly()
    {
        await using var harness = await ServerHarness.StartAsync(new AgentPolicy());
        using var client = await harness.ConnectAsync();

        await client.SendRequestOnlyAsync(1, "sleep", new { ms = 60_000 });
        using var scheduledCts = new CancellationTokenSource(TestTimeout);
        await harness.Time.WaitForScheduledTimerCountAsync(1, scheduledCts.Token);

        await Task.Run(harness.Server.Dispose).WaitAsync(TestTimeout);
        using var disposedCts = new CancellationTokenSource(TestTimeout);
        await harness.Time.WaitForDisposedTimerCountAsync(1, disposedCts.Token);
        await harness.ServerTask.WaitAsync(TestTimeout);
        await client.ExpectDisconnectAsync();
        Assert.Equal(1, harness.Input.DisposeCount);
    }

    private sealed class ServerHarness : IAsyncDisposable
    {
        private readonly SessionTracker _sessions;
        private bool _disposed;

        private ServerHarness(
            AgentServer server,
            FakeInputBackend input,
            ManualTimeProvider time,
            CancellationTokenSource serverCts,
            SessionTracker sessions)
        {
            Server = server;
            Input = input;
            Time = time;
            ServerCts = serverCts;
            _sessions = sessions;
            ServerTask = Task.Run(() => Server.Run(ServerCts.Token));
        }

        public AgentServer Server { get; }
        public FakeInputBackend Input { get; }
        public ManualTimeProvider Time { get; }
        public CancellationTokenSource ServerCts { get; }
        public Task ServerTask { get; }
        public IPEndPoint EndPoint { get; private set; } = null!;

        public static async Task<ServerHarness> StartAsync(AgentPolicy policy)
        {
            var input = new FakeInputBackend();
            var time = new ManualTimeProvider();
            var cts = new CancellationTokenSource();
            var sessions = new SessionTracker();

            var server = new AgentServer("127.0.0.1", 0, policy, input, new Version(0, 1, 0), time)
            {
                OnClientSessionDisposed = sessions.RecordDisposed,
            };

            var harness = new ServerHarness(server, input, time, cts, sessions);
            using var timeoutCts = new CancellationTokenSource(TestTimeout);
            harness.EndPoint = await server.WaitForListeningAsync(timeoutCts.Token);
            return harness;
        }

        public async Task<TestClient> ConnectAsync()
        {
            var tcp = await ConnectRawAsync(TestTimeout);
            return new TestClient(tcp);
        }

        public Task ExpectListenerStoppedAsync() =>
            Assert.ThrowsAnyAsync<SocketException>(() => ConnectRawAsync(ConnectRefusedTimeout));

        private async Task<TcpClient> ConnectRawAsync(TimeSpan timeout)
        {
            var tcp = new TcpClient { NoDelay = true };
            using var timeoutCts = new CancellationTokenSource(timeout);
            try
            {
                await tcp.ConnectAsync(EndPoint.Address, EndPoint.Port, timeoutCts.Token);
                return tcp;
            }
            catch
            {
                tcp.Dispose();
                throw;
            }
        }

        public int GetSessionDisposeCount(long generation) => _sessions.GetDisposeCount(generation);

        public Task<int> WaitForSessionDisposedAsync(long generation) => _sessions.WaitForDisposedAsync(generation);

        private sealed class SessionTracker
        {
            private readonly ConcurrentDictionary<long, int> _disposeCounts = new();
            private readonly ConcurrentDictionary<long, TaskCompletionSource<int>> _disposedSignals = new();

            public int GetDisposeCount(long generation) =>
                _disposeCounts.TryGetValue(generation, out int count) ? count : 0;

            public Task<int> WaitForDisposedAsync(long generation)
            {
                var tcs = _disposedSignals.GetOrAdd(
                    generation,
                    _ => new TaskCompletionSource<int>(TaskCreationOptions.RunContinuationsAsynchronously));
                return tcs.Task.WaitAsync(TestTimeout);
            }

            public void RecordDisposed(long generation)
            {
                int count = _disposeCounts.AddOrUpdate(generation, 1, (_, existing) => existing + 1);
                var tcs = _disposedSignals.GetOrAdd(
                    generation,
                    _ => new TaskCompletionSource<int>(TaskCreationOptions.RunContinuationsAsynchronously));
                tcs.TrySetResult(count);
            }
        }

        public async ValueTask DisposeAsync()
        {
            if (_disposed) return;
            _disposed = true;

            try
            {
                ServerCts.Cancel();
            }
            catch (ObjectDisposedException)
            {
            }

            try
            {
                Server.Dispose();
            }
            catch (ObjectDisposedException)
            {
            }

            try
            {
                await ServerTask.WaitAsync(TestTimeout);
            }
            catch (OperationCanceledException)
            {
            }

            ServerCts.Dispose();
        }
    }

    private sealed class TestClient : IDisposable
    {
        private readonly TcpClient _client;
        private readonly StreamReader _reader;
        private readonly StreamWriter _writer;

        public TestClient(TcpClient client)
        {
            _client = client;
            var stream = client.GetStream();
            var utf8 = new UTF8Encoding(false);
            _reader = new StreamReader(stream, utf8);
            _writer = new StreamWriter(stream, utf8) { AutoFlush = true };
        }

        public async Task SendRawLineAsync(string line)
        {
            using var timeoutCts = new CancellationTokenSource(TestTimeout);
            await _writer.WriteLineAsync(line.AsMemory(), timeoutCts.Token);
        }

        public async Task SendRawNoNewlineAsync(string content)
        {
            using var timeoutCts = new CancellationTokenSource(TestTimeout);
            await _writer.WriteAsync(content.AsMemory(), timeoutCts.Token);
            await _writer.FlushAsync(timeoutCts.Token);
        }

        public Task SendRequestOnlyAsync(long id, string op, object? args = null)
        {
            string json = args is null
                ? JsonSerializer.Serialize(new { id, op })
                : JsonSerializer.Serialize(new { id, op, args });
            return SendRawLineAsync(json);
        }

        public async Task<ReplyEnvelope> SendRequestAsync(long id, string op, object? args = null)
        {
            await SendRequestOnlyAsync(id, op, args);
            return await ReadReplyAsync();
        }

        public async Task<ReplyEnvelope> ReadReplyAsync()
        {
            using var timeoutCts = new CancellationTokenSource(TestTimeout);
            string? line = await _reader.ReadLineAsync(timeoutCts.Token);
            Assert.NotNull(line);
            using var doc = JsonDocument.Parse(line);
            return ReplyEnvelope.FromJson(doc.RootElement);
        }

        public async Task ExpectDisconnectAsync()
        {
            using var timeoutCts = new CancellationTokenSource(TestTimeout);
            try
            {
                string? line = await _reader.ReadLineAsync(timeoutCts.Token);
                Assert.True(line is null, $"Expected disconnect (EOF), but received: {line}");
            }
            catch (IOException)
            {
                // Expected on abrupt socket close/reset.
            }
            catch (SocketException)
            {
                // Expected on abrupt socket close/reset.
            }
        }

        public void Dispose()
        {
            _writer.Dispose();
            _reader.Dispose();
            _client.Dispose();
        }
    }

    private sealed record ReplyEnvelope(long Id, bool Ok, string? Error, Dictionary<string, JsonElement> Data)
    {
        public static ReplyEnvelope FromJson(JsonElement root)
        {
            long id = root.GetProperty("id").GetInt64();
            bool ok = root.GetProperty("ok").GetBoolean();
            string? error = root.TryGetProperty("error", out var errorEl) && errorEl.ValueKind == JsonValueKind.String
                ? errorEl.GetString()
                : null;
            var data = new Dictionary<string, JsonElement>();
            if (root.TryGetProperty("data", out var dataEl) && dataEl.ValueKind == JsonValueKind.Object)
            {
                foreach (var property in dataEl.EnumerateObject())
                {
                    data[property.Name] = property.Value.Clone();
                }
            }
            return new ReplyEnvelope(id, ok, error, data);
        }

        public string? GetDataString(string key) =>
            Data.TryGetValue(key, out var value) && value.ValueKind == JsonValueKind.String
                ? value.GetString()
                : null;

        public int GetDataInt(string key) =>
            Data.TryGetValue(key, out var value) ? value.GetInt32() : throw new KeyNotFoundException(key);

        public bool GetDataBool(string key) =>
            Data.TryGetValue(key, out var value) ? value.GetBoolean() : throw new KeyNotFoundException(key);
    }
}
