using System.Net;
using MimicHost.Agent;
using MimicHost.Agent.Input;
using MimicHost.Agent.Win;

DpiAwareness.Enable();
Options options;
try
{
    options = Options.Parse(args);
}
catch (ArgumentException ex)
{
    Console.Error.WriteLine(ex.Message);
    return 2;
}

if (options.ShowHelp)
{
    Console.WriteLine(Options.HelpText);
    return 0;
}

if (options.ShowVersion)
{
    Console.WriteLine($"MimicHost.Agent {Options.Version}");
    return 0;
}

IPAddress bindAddress;
try
{
    bindAddress = IPAddress.Parse(options.Bind);
}
catch (FormatException)
{
    Console.Error.WriteLine($"invalid --bind address '{options.Bind}'");
    return 2;
}

if (!IPAddress.IsLoopback(bindAddress) && !options.AllowRemote)
{
    Console.Error.WriteLine(
        "refusing to bind a non-loopback address without --allow-remote.\n" +
        "This agent synthesises real mouse and keyboard input; exposing it to a network " +
        "turns it into a remote-control service.");
    return 2;
}

IInputBackend input;
if (string.Equals(options.Backend, "interception", StringComparison.OrdinalIgnoreCase))
{
    try
    {
        input = new InterceptionBackend();
        Console.WriteLine("[agent] using Interception kernel-level input");
    }
    catch (Exception ex) when (ex is DllNotFoundException or EntryPointNotFoundException or InvalidOperationException)
    {
        Console.Error.WriteLine($"[agent] Interception unavailable ({ex.Message}); falling back to SendInput");
        input = new SendInputBackend();
    }
}
else
{
    input = new SendInputBackend();
}

var policy = new AgentPolicy
{
    AllowLaunch = options.AllowLaunch,
    Allowed = new HashSet<string>(options.Allowed, StringComparer.OrdinalIgnoreCase),
    SpoofParent = options.SpoofParent,
    Token = options.Token,
    AllowRemoteBind = options.AllowRemote,
    MaxSession = TimeSpan.FromHours(options.MaxHours),
};

Console.WriteLine("┌──────────────────────────────────────────────────────────┐");
Console.WriteLine("│  MimicHost.Agent — desktop actuation service             │");
Console.WriteLine("│  Authorised cyber-range use only.                        │");
Console.WriteLine("└──────────────────────────────────────────────────────────┘");
Console.WriteLine($"  backend      : {input.Name}");
Console.WriteLine($"  bind         : {bindAddress}:{options.Port}");
Console.WriteLine($"  launch       : {(policy.AllowLaunch ? "enabled (" + string.Join(", ", policy.Allowed) + ")" : "disabled")}");
Console.WriteLine($"  parent spoof : {(policy.SpoofParent ? "on" : "off")}");
Console.WriteLine($"  token        : {(string.IsNullOrEmpty(policy.Token) ? "none (any local process may connect)" : "required")}");
Console.WriteLine();

using var server = new AgentServer(bindAddress.ToString(), options.Port, policy, input,
    new Version(Options.Version));

using var cancellation = new CancellationTokenSource();
Console.CancelKeyPress += (_, eventArgs) =>
{
    eventArgs.Cancel = true;
    Console.WriteLine("\n[agent] shutting down");
    cancellation.Cancel();
};

try
{
    server.Run(cancellation.Token);
}
catch (OperationCanceledException)
{
    // normal shutdown
}

return 0;

internal sealed class Options
{
    public const string Version = "0.1.0";

    public string Bind { get; private set; } = "127.0.0.1";
    public int Port { get; private set; } = 8787;
    public string Backend { get; private set; } = "sendinput";
    public bool AllowLaunch { get; private set; }
    public bool SpoofParent { get; private set; }
    public bool AllowRemote { get; private set; }
    public string? Token { get; private set; }
    public double MaxHours { get; private set; } = 10;
    public List<string> Allowed { get; } = new();
    public bool ShowHelp { get; private set; }
    public bool ShowVersion { get; private set; }

    public static Options Parse(string[] args)
    {
        var o = new Options();
        for (int i = 0; i < args.Length; i++)
        {
            string arg = args[i];
            string Next() => i + 1 < args.Length ? args[++i] : throw new ArgumentException($"missing value for {arg}");

            switch (arg)
            {
                case "-h":
                case "--help":
                    o.ShowHelp = true;
                    break;
                case "--version":
                    o.ShowVersion = true;
                    break;
                case "--bind":
                    o.Bind = Next();
                    break;
                case "--port":
                {
                    string raw = Next();
                    if (!int.TryParse(raw, out int port) || port is < 1 or > 65535)
                    {
                        throw new ArgumentException($"invalid --port '{raw}' (expected 1..65535)");
                    }
                    o.Port = port;
                    break;
                }
                case "--backend":
                    o.Backend = Next().ToLowerInvariant();
                    if (o.Backend is not ("sendinput" or "interception"))
                    {
                        throw new ArgumentException($"invalid --backend '{o.Backend}' (expected sendinput or interception)");
                    }
                    break;
                case "--allow":
                    o.Allowed.Add(Next());
                    o.AllowLaunch = true;
                    break;
                case "--allow-launch":
                    o.AllowLaunch = true;
                    break;
                case "--spoof-parent":
                    o.SpoofParent = true;
                    break;
                case "--allow-remote":
                    o.AllowRemote = true;
                    break;
                case "--token":
                    o.Token = Next();
                    break;
                case "--max-hours":
                {
                    string raw = Next();
                    if (!double.TryParse(raw, out double hours) || !double.IsFinite(hours) || hours <= 0 ||
                        hours > TimeSpan.MaxValue.TotalHours)
                    {
                        throw new ArgumentException($"invalid --max-hours '{raw}' (expected finite number > 0)");
                    }
                    o.MaxHours = hours;
                    break;
                }
                default:
                    throw new ArgumentException($"unknown option '{arg}' (try --help)");
            }
        }
        return o;
    }

    public const string HelpText = """
        MimicHost.Agent — desktop actuation service

        USAGE
          MimicHost.Agent [options]

        OPTIONS
          --bind <address>      interface to listen on (default 127.0.0.1)
          --port <n>            TCP port (default 8787)
          --backend <name>      sendinput (default) | interception
          --allow <exe>         allow launching this executable (repeatable;
                                also enables process launching)
          --allow-launch        enable launching without adding an allow-list
                                entry (not recommended)
          --spoof-parent        create processes with explorer.exe as parent
          --token <secret>      require this token in the hello handshake
          --max-hours <n>       hard session limit (default 10)
          --allow-remote        permit binding a non-loopback address
          -h, --help            show this help
          --version             print the version

        NOTES
          * Interception requires the signed driver and interception.dll.
          * The agent never needs elevation for SendInput.
          * Use only on hosts you own or are authorised to test.
        """;
}
