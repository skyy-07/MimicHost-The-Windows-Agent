using System.Diagnostics;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using MimicHost.Agent.Input;
using MimicHost.Agent.Protocol;
using MimicHost.Agent.Win;

namespace MimicHost.Agent;

/// <summary>
/// Loopback TCP server implementing the JSON-lines protocol.
///
/// One client at a time: a simulation host drives one desktop.  If a second
/// client connects, the previous one is dropped rather than interleaving two
/// agents' inputs on the same machine.
/// </summary>
public sealed class AgentServer : IDisposable
{
    private const int SmXVirtualScreen = 76;
    private const int SmYVirtualScreen = 77;
    private const int SmCxVirtualScreen = 78;
    private const int SmCyVirtualScreen = 79;

    internal const int MaxRequestLineLength = 65_536;
    internal const int MaxFailedAuthAttempts = 5;
    internal const int AuthFailureBaseDelayMs = 200;
    internal const int MaxAuthFailureDelayMs = 5_000;

    private readonly TcpListener _listener;
    private readonly AgentPolicy _policy;
    private readonly IInputBackend _input;
    private readonly Version _version;
    private readonly TimeProvider _timeProvider;
    private readonly DateTime _started;
    private readonly TaskCompletionSource<IPEndPoint> _listening =
        new(TaskCreationOptions.RunContinuationsAsynchronously);
    private readonly object _clientLock = new();
    private readonly object _dispatchLock = new();
    private ClientSession? _activeSession;
    private Task? _activeTask;
    private long _activeGeneration;
    private int _globalFailedAuthAttempts;
    private volatile bool _abort;

    public AgentServer(string bind, int port, AgentPolicy policy, IInputBackend input, Version version)
        : this(bind, port, policy, input, version, TimeProvider.System)
    {
    }

    internal AgentServer(
        string bind,
        int port,
        AgentPolicy policy,
        IInputBackend input,
        Version version,
        TimeProvider timeProvider)
    {
        var address = IPAddress.Parse(bind);
        _listener = new TcpListener(address, port);
        _policy = policy;
        _input = input;
        _version = version;
        _timeProvider = timeProvider;
        _started = _timeProvider.GetUtcNow().UtcDateTime;
    }

    internal Action<long>? OnClientSessionDisposed { get; init; }

    internal Task<IPEndPoint> WaitForListeningAsync(CancellationToken cancellationToken = default) =>
        _listening.Task.WaitAsync(cancellationToken);

    internal bool TryAcquireDispatchLockForTest()
    {
        if (!Monitor.TryEnter(_dispatchLock)) return false;
        Monitor.Exit(_dispatchLock);
        return true;
    }

    public void Run(CancellationToken cancellation)
    {
        try
        {
            _listener.Start();
            _listening.TrySetResult((IPEndPoint)_listener.LocalEndpoint);
        }
        catch (Exception ex)
        {
            _listening.TrySetException(ex);
            throw;
        }
        Log($"listening on {_listener.LocalEndpoint} backend={_input.Name}");

        using var cancellationRegistration = cancellation.Register(() =>
        {
            _abort = true;
            try { _listener.Stop(); } catch (SocketException) { } catch (ObjectDisposedException) { }
            CancelActiveClient();
        });

        try
        {
            while (!cancellation.IsCancellationRequested && !_abort)
            {
                TcpClient client;
                try
                {
                    client = _listener.AcceptTcpClient();
                }
                catch (SocketException) when (_abort || cancellation.IsCancellationRequested)
                {
                    break;
                }
                catch (ObjectDisposedException)
                {
                    break;
                }

                client.NoDelay = true;
                long generation;
                ClientSession? previous;
                lock (_clientLock)
                {
                    generation = ++_activeGeneration;
                    previous = _activeSession;
                    var session = new ClientSession(generation);
                    _activeSession = session;
                    _activeTask = Task.Run(async () =>
                    {
                        try
                        {
                            using (client)
                            {
                                try
                                {
                                    await HandleClientAsync(client, session);
                                }
                                finally
                                {
                                    session.DisposeCancellation();
                                }
                            }
                        }
                        finally
                        {
                            OnClientSessionDisposed?.Invoke(generation);
                        }
                    });
                }

                if (previous is not null)
                {
                    Log("replacing active client with new connection");
                    previous.Cancel();
                }
            }
        }
        finally
        {
            Task? lastTask;
            lock (_clientLock)
            {
                lastTask = _activeTask;
            }
            CancelActiveClient();
            if (lastTask is not null)
            {
                try { lastTask.Wait(TimeSpan.FromSeconds(2)); } catch (AggregateException) { }
            }
        }

        Log("stopped");
    }

    private bool IsCurrentClient(long generation)
    {
        lock (_clientLock)
        {
            return _activeGeneration == generation;
        }
    }

    private void CancelActiveClient()
    {
        ClientSession? current;
        lock (_clientLock)
        {
            current = _activeSession;
            _activeSession = null;
        }
        current?.Cancel();
    }

    private async Task HandleClientAsync(TcpClient client, ClientSession session)
    {
        long generation = session.Generation;
        var clientToken = session.Cancellation.Token;
        try
        {
            if (_abort || !IsCurrentClient(generation) || clientToken.IsCancellationRequested)
            {
                return;
            }

            Log($"client connected from {client.Client.RemoteEndPoint}");
            using var stream = client.GetStream();
            using var reader = new StreamReader(stream, new UTF8Encoding(false));
            using var writer = new StreamWriter(stream, new UTF8Encoding(false)) { AutoFlush = true };
            var lineReader = new BoundedLineReader(reader, MaxRequestLineLength);
            bool authenticated = string.IsNullOrEmpty(_policy.Token);
            int failedAuthAttempts = 0;

            while (!_abort && IsCurrentClient(generation) && !clientToken.IsCancellationRequested)
            {
                var readResult = await lineReader.ReadLineAsync(clientToken);
                if (readResult.TooLong)
                {
                    if (IsCurrentClient(generation) && !clientToken.IsCancellationRequested)
                    {
                        writer.WriteLine(Json.Serialize(AgentReply.Failure(
                            0, $"request line exceeds maximum length of {MaxRequestLineLength} characters")));
                    }
                    break;
                }
                string? line = readResult.Line;
                if (line is null) break;
                if (line.Length == 0) continue;

                AgentRequest? request;
                try
                {
                    request = Json.Deserialize<AgentRequest>(line);
                }
                catch (JsonException ex)
                {
                    writer.WriteLine(Json.Serialize(AgentReply.Failure(0, $"malformed json: {ex.Message}")));
                    continue;
                }

                if (request is null)
                {
                    writer.WriteLine(Json.Serialize(AgentReply.Failure(0, "empty request")));
                    continue;
                }

                AgentReply? reply = null;
                bool disconnectAfterReply = false;
                try
                {
                    if (request.Op == "hello")
                    {
                        string? tokenError = _policy.ValidateToken(ArgString(request, "token"));
                        if (tokenError is not null)
                        {
                            failedAuthAttempts++;
                            int globalFailures = Interlocked.Increment(ref _globalFailedAuthAttempts);
                            int exponent = Math.Clamp(Math.Max(failedAuthAttempts, globalFailures) - 1, 0, 10);
                            long delayMs = Math.Min(MaxAuthFailureDelayMs, AuthFailureBaseDelayMs * (1L << exponent));
                            await Task.Delay(TimeSpan.FromMilliseconds(delayMs), _timeProvider, clientToken);
                            reply = AgentReply.Failure(request.Id, tokenError);
                            if (failedAuthAttempts >= MaxFailedAuthAttempts)
                            {
                                disconnectAfterReply = true;
                            }
                        }
                        else
                        {
                            failedAuthAttempts = 0;
                            Interlocked.Exchange(ref _globalFailedAuthAttempts, 0);
                            authenticated = true;
                            reply = AgentReply.Success(request.Id, Info());
                        }
                    }
                    else if (!authenticated)
                    {
                        reply = AgentReply.Failure(request.Id, "handshake required");
                    }
                    else if (request.Op == "sleep")
                    {
                        reply = CheckSessionLimit(request.Id);
                        if (reply is null)
                        {
                            int ms = Math.Clamp(ArgInt(request, "ms"), 0, 60_000);
                            await Task.Delay(TimeSpan.FromMilliseconds(ms), _timeProvider, clientToken);
                            reply = AgentReply.Success(request.Id);
                        }
                    }
                    else
                    {
                        lock (_dispatchLock)
                        {
                            if (!IsCurrentClient(generation) || _abort || clientToken.IsCancellationRequested) break;
                            reply = Dispatch(request);
                        }
                    }
                }
                catch (OperationCanceledException) when (clientToken.IsCancellationRequested || _abort)
                {
                    break;
                }
                catch (Exception ex)
                {
                    Log($"error on '{request.Op}': {ex.Message}");
                    reply = AgentReply.Failure(request.Id, ex.Message);
                }

                if (reply is null || !IsCurrentClient(generation) || clientToken.IsCancellationRequested) break;
                writer.WriteLine(Json.Serialize(reply));

                if (disconnectAfterReply)
                {
                    break;
                }

                if ((reply.Ok && request.Op == "abort") ||
                    (!reply.Ok && (reply.Error?.Contains("stopping") ?? false)))
                {
                    try { _listener.Stop(); } catch (SocketException) { } catch (ObjectDisposedException) { }
                    break;
                }
            }
        }
        catch (OperationCanceledException) when (clientToken.IsCancellationRequested || _abort)
        {
            // Client was replaced or server is shutting down.
        }
        catch (Exception ex) when (ex is IOException or SocketException or ObjectDisposedException)
        {
            if (IsCurrentClient(generation) && !clientToken.IsCancellationRequested && !_abort)
            {
                Log($"client stream closed: {ex.Message}");
            }
        }
        finally
        {
            lock (_clientLock)
            {
                if (_activeSession == session)
                {
                    _activeSession = null;
                }
            }
            Log("client disconnected");
        }
    }

    private AgentReply? CheckSessionLimit(long requestId)
    {
        if (_timeProvider.GetUtcNow().UtcDateTime - _started > _policy.MaxSession)
        {
            _abort = true;
            return AgentReply.Failure(requestId, "session limit reached; stopping");
        }

        return null;
    }

    private AgentReply Dispatch(AgentRequest request)
    {
        var limitError = CheckSessionLimit(request.Id);
        if (limitError is not null)
        {
            return limitError;
        }

        var args = request.Args;
        switch (request.Op)
        {
            case "ping":
                return AgentReply.Success(request.Id, new() { ["pong"] = _timeProvider.GetUtcNow().UtcDateTime.ToString("O") });

            case "capabilities":
                return AgentReply.Success(request.Id, Info());

            case "move":
            {
                var (x, y) = NormalisedPoint(args);
                _input.Move(x, y);
                return AgentReply.Success(request.Id);
            }

            case "button":
            {
                string button = ArgString(request, "button") ?? "left";
                bool down = ArgBool(request, "down");
                if (args.ContainsKey("x") && args.ContainsKey("y"))
                {
                    var (x, y) = NormalisedPoint(args);
                    _input.Move(x, y);
                }
                _input.Button(button, down);
                return AgentReply.Success(request.Id);
            }

            case "wheel":
                _input.Wheel(ArgInt(request, "delta"));
                return AgentReply.Success(request.Id);

            case "key":
            {
                string key = ArgString(request, "key") ?? throw new ArgumentException("key is required");
                _input.Key(key, ArgBool(request, "down"));
                return AgentReply.Success(request.Id);
            }

            case "text":
                _input.Text(ArgString(request, "text") ?? "");
                return AgentReply.Success(request.Id);

            case "launch":
                return Launch(request);

            case "focus":
            {
                string match = ArgString(request, "match") ?? "";
                bool ok = WindowManager.Focus(match);
                return ok
                    ? AgentReply.Success(request.Id, new() { ["focused"] = match })
                    : AgentReply.Failure(request.Id, $"no visible window matching '{match}'");
            }

            case "windows":
                return AgentReply.Success(request.Id, new() { ["windows"] = WindowManager.ListWindows() });

            case "active_window":
                return AgentReply.Success(request.Id, new() { ["window"] = WindowManager.GetActiveWindow() });

            case "screenshot":
            {
                var cap = ScreenCapture.Capture(
                    ArgNullableInt(request, "x"),
                    ArgNullableInt(request, "y"),
                    ArgNullableInt(request, "width"),
                    ArgNullableInt(request, "height"));
                return AgentReply.Success(request.Id, new()
                {
                    ["png_base64"] = cap.PngBase64,
                    ["left"] = cap.Left,
                    ["top"] = cap.Top,
                    ["width"] = cap.Width,
                    ["height"] = cap.Height,
                });
            }

            case "ui_tree":
            {
                long? hwnd = ArgNullableLong(request, "hwnd");
                int maxDepth = ArgNullableInt(request, "max_depth") ?? 4;
                int maxNodes = ArgNullableInt(request, "max_nodes") ?? 200;
                int timeoutMs = ArgNullableInt(request, "timeout_ms") ?? UiAutomationManager.DefaultListTreeTimeoutMs;
                return AgentReply.Success(request.Id, new()
                {
                    ["elements"] = UiAutomationManager.ListTree(hwnd, maxDepth, maxNodes, timeoutMs),
                });
            }

            case "ui_find":
            {
                var elements = UiAutomationManager.FindElements(
                    name: ArgString(request, "name"),
                    automationId: ArgString(request, "automation_id"),
                    controlType: ArgString(request, "control_type"),
                    hwnd: ArgNullableLong(request, "hwnd"),
                    maxDepth: ArgNullableInt(request, "max_depth") ?? 6,
                    maxResults: ArgNullableInt(request, "max_results") ?? 20,
                    maxNodes: ArgNullableInt(request, "max_nodes") ?? UiAutomationManager.DefaultFindMaxNodes,
                    timeoutMs: ArgNullableInt(request, "timeout_ms") ?? UiAutomationManager.DefaultFindTimeoutMs,
                    exactName: ArgBool(request, "exact_name"));
                return AgentReply.Success(request.Id, new() { ["elements"] = elements });
            }

            case "ui_invoke":
            {
                var result = UiAutomationManager.InvokeElement(
                    name: ArgString(request, "name"),
                    automationId: ArgString(request, "automation_id"),
                    controlType: ArgString(request, "control_type"),
                    hwnd: ArgNullableLong(request, "hwnd"),
                    exactName: ArgBool(request, "exact_name"));
                if (result is null)
                {
                    return AgentReply.Failure(request.Id, "no matching enabled UI element found");
                }
                return AgentReply.Success(request.Id, new()
                {
                    ["invoked"] = result.Invoked,
                    ["method"] = result.Method,
                    ["element"] = result.Element,
                });
            }

            case "ui_set_text":
            {
                string text = ArgString(request, "text")
                    ?? ArgString(request, "value")
                    ?? throw new ArgumentException("text is required");
                var element = UiAutomationManager.SetElementText(
                    value: text,
                    name: ArgString(request, "name"),
                    automationId: ArgString(request, "automation_id"),
                    controlType: ArgString(request, "control_type"),
                    hwnd: ArgNullableLong(request, "hwnd"),
                    exactName: ArgBool(request, "exact_name"));
                if (element is null)
                {
                    return AgentReply.Failure(request.Id, "no matching enabled UI element found");
                }
                return AgentReply.Success(request.Id, new()
                {
                    ["set"] = true,
                    ["element"] = element,
                });
            }

            // "sleep" is handled in HandleClientAsync outside _dispatchLock.

            case "abort":
                _abort = true;
                return AgentReply.Success(request.Id, new() { ["stopping"] = true });

            default:
                return AgentReply.Failure(request.Id, $"unknown op '{request.Op}'");
        }
    }

    private AgentReply Launch(AgentRequest request)
    {
        string executable = ArgString(request, "executable")
            ?? throw new ArgumentException("executable is required");
        string arguments = ArgString(request, "arguments") ?? "";
        if (arguments.IndexOfAny(new[] { '\r', '\n', '\0' }) >= 0)
        {
            return AgentReply.Failure(request.Id, "arguments must not contain control characters");
        }

        if (!_policy.AllowLaunch)
        {
            return AgentReply.Failure(request.Id, "process launching is disabled (start the agent with --allow-launch)");
        }

        if (AgentPolicy.IsUncOrDevicePath(executable))
        {
            return AgentReply.Failure(request.Id, $"UNC or device path '{executable}' is not allowed");
        }

        string? resolved = ProcessLauncher.ResolveExecutable(executable);
        if (resolved is null)
        {
            return AgentReply.Failure(request.Id, $"executable not found or disallowed: '{executable}'");
        }

        string? policyError = _policy.ValidateLaunch(resolved);
        if (policyError is not null)
        {
            return AgentReply.Failure(request.Id, policyError);
        }

        int? pid = null;
        if (_policy.SpoofParent)
        {
            int? explorer = WindowManager.FindExplorerProcessId();
            if (explorer is int parent)
            {
                pid = ProcessLauncher.LaunchWithParent(resolved, arguments, parent);
            }
            if (pid is null)
            {
                Log($"parent-spoofed launch failed for '{resolved}'; falling back to shell");
            }
        }

        if (pid is null && ShellLauncher.Launch(resolved, arguments))
        {
            return AgentReply.Success(request.Id, new() { ["method"] = "shell", ["executable"] = resolved });
        }

        if (pid is null)
        {
            var info = new ProcessStartInfo
            {
                FileName = resolved,
                Arguments = arguments,
                UseShellExecute = true,
            };
            using var process = Process.Start(info);
            if (process is null)
            {
                return AgentReply.Failure(request.Id, "launch failed");
            }
            pid = process.Id;
        }

        return AgentReply.Success(request.Id, new() { ["pid"] = pid, ["method"] = "createprocess", ["executable"] = resolved });
    }

    private Dictionary<string, object?> Info() => new()
    {
        ["agent"] = "MimicHost.Agent",
        ["version"] = _version.ToString(),
        ["protocol"] = 1,
        ["backend"] = _input.Name,
        ["hardware_level"] = _input.SupportsHardwareLevel,
        ["host"] = Environment.MachineName,
        ["os"] = Environment.OSVersion.VersionString,
        ["screen"] = new Dictionary<string, int>
        {
            ["left"] = GetSystemMetrics(SmXVirtualScreen),
            ["top"] = GetSystemMetrics(SmYVirtualScreen),
            ["width"] = GetSystemMetrics(SmCxVirtualScreen),
            ["height"] = GetSystemMetrics(SmCyVirtualScreen),
        },
        ["capabilities"] = new[]
        {
            "move", "button", "wheel", "key", "text", "launch", "focus",
            "windows", "active_window", "screenshot",
            "ui_tree", "ui_find", "ui_invoke", "ui_set_text",
            "sleep", "abort",
        },
        ["launch_enabled"] = _policy.AllowLaunch,
        ["uptime_s"] = (_timeProvider.GetUtcNow().UtcDateTime - _started).TotalSeconds,
    };

    internal static (int X, int Y) ScaleNormalisedPoint(
        double nx,
        double ny,
        int left,
        int top,
        int width,
        int height)
    {
        if (!double.IsFinite(nx) || !double.IsFinite(ny))
        {
            throw new ArgumentException("coordinates must be finite numbers");
        }
        nx = Math.Clamp(nx, 0.0, 1.0);
        ny = Math.Clamp(ny, 0.0, 1.0);

        int safeWidth = Math.Max(1, width);
        int safeHeight = Math.Max(1, height);
        return (left + (int)(nx * (safeWidth - 1)), top + (int)(ny * (safeHeight - 1)));
    }

    private static (int X, int Y) NormalisedPoint(Dictionary<string, JsonElement> args)
    {
        double nx = 0.5;
        if (args.TryGetValue("x", out var xv))
        {
            if (xv.ValueKind != JsonValueKind.Number || !xv.TryGetDouble(out nx) || !double.IsFinite(nx))
            {
                throw new ArgumentException("coordinates must be finite numbers");
            }
        }
        double ny = 0.5;
        if (args.TryGetValue("y", out var yv))
        {
            if (yv.ValueKind != JsonValueKind.Number || !yv.TryGetDouble(out ny) || !double.IsFinite(ny))
            {
                throw new ArgumentException("coordinates must be finite numbers");
            }
        }

        int left = GetSystemMetrics(SmXVirtualScreen);
        int top = GetSystemMetrics(SmYVirtualScreen);
        int width = GetSystemMetrics(SmCxVirtualScreen);
        int height = GetSystemMetrics(SmCyVirtualScreen);
        return ScaleNormalisedPoint(nx, ny, left, top, width, height);
    }

    private static string? ArgString(AgentRequest request, string name) =>
        request.Args.TryGetValue(name, out var value) && value.ValueKind == JsonValueKind.String
            ? value.GetString()
            : null;

    private static bool ArgBool(AgentRequest request, string name) =>
        request.Args.TryGetValue(name, out var value) &&
        (value.ValueKind == JsonValueKind.True ||
         (value.ValueKind == JsonValueKind.String && bool.TryParse(value.GetString(), out bool b) && b));

    private static int ArgInt(AgentRequest request, string name) =>
        request.Args.TryGetValue(name, out var value) && value.TryGetInt32(out int i) ? i : 0;

    private static int? ArgNullableInt(AgentRequest request, string name) =>
        request.Args.TryGetValue(name, out var value) && value.TryGetInt32(out int i) ? i : null;

    private static long? ArgNullableLong(AgentRequest request, string name) =>
        request.Args.TryGetValue(name, out var value) && value.TryGetInt64(out long l) ? l : null;

    private static void Log(string message) =>
        Console.WriteLine($"[{DateTime.Now:HH:mm:ss.fff}] {message}");

    public void Dispose()
    {
        _abort = true;
        try { _listener.Stop(); } catch (SocketException) { } catch (ObjectDisposedException) { }
        CancelActiveClient();
        Task? lastTask;
        lock (_clientLock)
        {
            lastTask = _activeTask;
        }
        if (lastTask is not null)
        {
            try { lastTask.Wait(TimeSpan.FromSeconds(2)); } catch (AggregateException) { }
        }
        _input.Dispose();
    }

    internal readonly record struct BoundedLineResult(string? Line, bool TooLong);

    internal sealed class BoundedLineReader
    {
        private readonly TextReader _reader;
        private readonly int _maxChars;
        private readonly char[] _buffer = new char[4096];
        private int _pos;
        private int _len;
        private bool _skipNextLf;

        public BoundedLineReader(TextReader reader, int maxChars)
        {
            _reader = reader;
            _maxChars = maxChars;
        }

        public async ValueTask<BoundedLineResult> ReadLineAsync(CancellationToken cancellationToken)
        {
            var sb = new StringBuilder();
            while (true)
            {
                if (_pos >= _len)
                {
                    _pos = 0;
                    _len = await _reader.ReadAsync(_buffer.AsMemory(), cancellationToken);
                    if (_len == 0)
                    {
                        return sb.Length == 0
                            ? new BoundedLineResult(null, false)
                            : new BoundedLineResult(sb.ToString(), false);
                    }
                }

                while (_pos < _len)
                {
                    char ch = _buffer[_pos++];
                    if (_skipNextLf)
                    {
                        _skipNextLf = false;
                        if (ch == '\n') continue;
                    }

                    if (ch == '\r')
                    {
                        _skipNextLf = true;
                        return new BoundedLineResult(sb.ToString(), false);
                    }

                    if (ch == '\n')
                    {
                        return new BoundedLineResult(sb.ToString(), false);
                    }

                    if (sb.Length >= _maxChars)
                    {
                        return new BoundedLineResult(null, true);
                    }

                    sb.Append(ch);
                }
            }
        }
    }

    private sealed class ClientSession
    {
        private readonly object _cancelLock = new();
        private bool _disposed;

        public ClientSession(long generation)
        {
            Generation = generation;
            Cancellation = new CancellationTokenSource();
        }

        public long Generation { get; }
        public CancellationTokenSource Cancellation { get; }

        public void Cancel()
        {
            lock (_cancelLock)
            {
                if (!_disposed)
                {
                    Cancellation.Cancel();
                }
            }
        }

        public void DisposeCancellation()
        {
            lock (_cancelLock)
            {
                if (_disposed) return;
                _disposed = true;
                Cancellation.Dispose();
            }
        }
    }

    [DllImport("user32.dll")]
    private static extern int GetSystemMetrics(int index);
}
