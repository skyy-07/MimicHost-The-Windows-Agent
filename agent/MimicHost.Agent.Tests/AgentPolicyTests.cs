using Xunit;

namespace MimicHost.Agent.Tests;

public sealed class AgentPolicyTests
{
    [Fact]
    public void ValidateToken_WhenUnconfigured_AllowsAnyValue()
    {
        foreach (string? configured in new string?[] { null, "" })
        {
            var policy = new AgentPolicy { Token = configured };

            Assert.Null(policy.ValidateToken(null));
            Assert.Null(policy.ValidateToken(""));
            Assert.Null(policy.ValidateToken("anything"));
        }
    }

    [Fact]
    public void ValidateToken_WhenConfigured_RequiresExactMatch()
    {
        var policy = new AgentPolicy { Token = "expected-secret" };

        Assert.Equal("invalid handshake token", policy.ValidateToken(null));
        Assert.Equal("invalid handshake token", policy.ValidateToken(""));
        Assert.Equal("invalid handshake token", policy.ValidateToken("wrong-secret"));
        Assert.Equal("invalid handshake token", policy.ValidateToken("EXPECTED-SECRET"));
        Assert.Equal("invalid handshake token", policy.ValidateToken("expected"));
        Assert.Null(policy.ValidateToken("expected-secret"));
    }

    [Fact]
    public void ValidateLaunch_EnforcesFlagAndCanonicalAllowList()
    {
        Assert.Equal(
            "process launching is disabled (start the agent with --allow-launch)",
            AgentPolicy.DenyAll.ValidateLaunch(@"C:\Windows\System32\notepad.exe"));

        var emptyAllow = new AgentPolicy { AllowLaunch = true };
        Assert.Equal(
            "no executables are allow-listed",
            emptyAllow.ValidateLaunch(@"C:\Windows\System32\notepad.exe"));

        const string systemNotepad = @"C:\Windows\System32\notepad.exe";
        var policy = new AgentPolicy
        {
            AllowLaunch = true,
            Allowed = new HashSet<string>(StringComparer.OrdinalIgnoreCase) { systemNotepad },
        };

        Assert.Null(policy.ValidateLaunch(systemNotepad));
        Assert.Null(policy.ValidateLaunch(@"C:\Windows\System32\NOTEPAD.EXE"));
        Assert.Null(policy.ValidateLaunch("C:/Windows/System32/notepad.exe"));
        Assert.Null(policy.ValidateLaunch(@"C:\Windows\SysWOW64\..\System32\notepad.exe"));

        // Different directory with same basename must be rejected.
        Assert.NotNull(policy.ValidateLaunch(@"C:\Temp\notepad.exe"));
        Assert.NotNull(policy.ValidateLaunch(@"C:\Windows\System32\..\..\Temp\notepad.exe"));
        // UNC / device paths must be rejected.
        Assert.NotNull(policy.ValidateLaunch(@"\\evil\share\notepad.exe"));
        Assert.NotNull(policy.ValidateLaunch(@"\\?\C:\Windows\System32\notepad.exe"));
        // Bare name (not a canonical full path) must be rejected.
        Assert.NotNull(policy.ValidateLaunch("notepad.exe"));
        Assert.NotNull(policy.ValidateLaunch(@"C:\Windows\System32\cmd.exe"));
    }

    [Fact]
    public void ValidateLaunch_BareAllowListEntry_DoesNotPermitArbitraryPaths()
    {
        var policy = new AgentPolicy
        {
            AllowLaunch = true,
            Allowed = new HashSet<string>(StringComparer.OrdinalIgnoreCase) { "notepad.exe" },
        };

        Assert.NotNull(policy.ValidateLaunch(@"C:\Temp\notepad.exe"));
        Assert.NotNull(policy.ValidateLaunch(@"C:\Windows\System32\notepad.exe"));
        Assert.NotNull(policy.ValidateLaunch("notepad.exe"));
    }
}
