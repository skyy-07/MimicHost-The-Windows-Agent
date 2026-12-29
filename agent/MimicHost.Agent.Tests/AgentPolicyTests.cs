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
    public void ValidateLaunch_EnforcesFlagAndAllowList()
    {
        Assert.Equal(
            "process launching is disabled (start the agent with --allow-launch)",
            AgentPolicy.DenyAll.ValidateLaunch("notepad.exe"));

        var emptyAllow = new AgentPolicy { AllowLaunch = true };
        Assert.Equal("no executables are allow-listed", emptyAllow.ValidateLaunch("notepad.exe"));

        var policy = new AgentPolicy
        {
            AllowLaunch = true,
            Allowed = new HashSet<string>(StringComparer.OrdinalIgnoreCase) { "notepad.exe" },
        };

        Assert.Null(policy.ValidateLaunch("notepad.exe"));
        Assert.Null(policy.ValidateLaunch(@"C:\Windows\System32\NOTEPAD.EXE"));
        Assert.Null(policy.ValidateLaunch("C:/Windows/System32/notepad.exe"));
        Assert.Equal("'cmd.exe' is not allow-listed", policy.ValidateLaunch("cmd.exe"));
    }
}
