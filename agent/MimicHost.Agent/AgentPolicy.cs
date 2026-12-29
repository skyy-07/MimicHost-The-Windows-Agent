using System.Security.Cryptography;
using System.Text;

namespace MimicHost.Agent;

/// <summary>
/// Agent-side guard rails.  The Python side has its own policy; this one is
/// the last line of defence and assumes the Python side may be wrong.
/// </summary>
public sealed class AgentPolicy
{
    public bool AllowLaunch { get; init; }
    public HashSet<string> Allowed { get; init; } = new(StringComparer.OrdinalIgnoreCase);
    public bool SpoofParent { get; init; }
    public string? Token { get; init; }
    public bool AllowRemoteBind { get; init; }
    public TimeSpan MaxSession { get; init; } = TimeSpan.FromHours(10);

    public static AgentPolicy DenyAll { get; } = new();

    public string? ValidateLaunch(string executable)
    {
        if (!AllowLaunch)
        {
            return "process launching is disabled (start the agent with --allow-launch)";
        }

        string name = NormaliseName(executable);

        if (Allowed.Count == 0)
        {
            return "no executables are allow-listed";
        }

        if (!Allowed.Any(entry => string.Equals(NormaliseName(entry), name, StringComparison.OrdinalIgnoreCase)))
        {
            return $"'{name}' is not allow-listed";
        }

        return null;
    }

    private static string NormaliseName(string executable)
    {
        string name = executable.Replace('/', '\\');
        int slash = name.LastIndexOf('\\');
        return slash >= 0 ? name[(slash + 1)..] : name;
    }

    public string? ValidateToken(string? presented)
    {
        if (string.IsNullOrEmpty(Token)) return null;
        if (presented is null) return "invalid handshake token";

        byte[] expectedBytes = Encoding.UTF8.GetBytes(Token);
        byte[] presentedBytes = Encoding.UTF8.GetBytes(presented);
        return CryptographicOperations.FixedTimeEquals(expectedBytes, presentedBytes)
            ? null
            : "invalid handshake token";
    }
}
