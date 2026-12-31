using System.IO;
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

    public static bool IsUncOrDevicePath(string path)
    {
        string normalised = path.Trim().Replace('/', '\\');
        return normalised.StartsWith(@"\\", StringComparison.Ordinal);
    }

    public static bool TryCanonicalisePath(string executable, out string canonical)
    {
        canonical = "";
        if (string.IsNullOrWhiteSpace(executable))
        {
            return false;
        }

        string trimmed = executable.Trim();
        if (trimmed.IndexOfAny(new[] { '\r', '\n', '\0' }) >= 0)
        {
            return false;
        }

        if (IsUncOrDevicePath(trimmed))
        {
            return false;
        }

        if (!Path.IsPathFullyQualified(trimmed))
        {
            return false;
        }

        try
        {
            canonical = Path.GetFullPath(trimmed);
            return !IsUncOrDevicePath(canonical);
        }
        catch (Exception ex) when (ex is ArgumentException or NotSupportedException or PathTooLongException)
        {
            return false;
        }
    }

    public string? ValidateLaunch(string executable)
    {
        if (!AllowLaunch)
        {
            return "process launching is disabled (start the agent with --allow-launch)";
        }

        if (Allowed.Count == 0)
        {
            return "no executables are allow-listed";
        }

        if (IsUncOrDevicePath(executable))
        {
            return $"UNC or device path '{executable}' is not allowed";
        }

        if (!TryCanonicalisePath(executable, out string canonical))
        {
            return $"'{executable}' must be a canonical full path";
        }

        foreach (string entry in Allowed)
        {
            if (TryCanonicalisePath(entry, out string allowedCanonical) &&
                string.Equals(canonical, allowedCanonical, StringComparison.OrdinalIgnoreCase))
            {
                return null;
            }
        }

        return $"'{canonical}' is not allow-listed";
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
