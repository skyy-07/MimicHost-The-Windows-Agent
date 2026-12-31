using System.Runtime.InteropServices;
using MimicHost.Agent.Input;
using MimicHost.Agent.Win;
using Xunit;

namespace MimicHost.Agent.Tests;

public sealed class InterceptionAndUiaTests
{
    [Fact]
    public void InterceptionKeyStroke_MatchesNativeAbi()
    {
        Assert.Equal(8, Marshal.SizeOf<InterceptionBackend.InterceptionKeyStroke>());
        Assert.Equal(0, (int)Marshal.OffsetOf<InterceptionBackend.InterceptionKeyStroke>(nameof(InterceptionBackend.InterceptionKeyStroke.code)));
        Assert.Equal(2, (int)Marshal.OffsetOf<InterceptionBackend.InterceptionKeyStroke>(nameof(InterceptionBackend.InterceptionKeyStroke.state)));
        Assert.Equal(4, (int)Marshal.OffsetOf<InterceptionBackend.InterceptionKeyStroke>(nameof(InterceptionBackend.InterceptionKeyStroke.information)));
    }

    [Fact]
    public void InterceptionMouseStroke_MatchesNativeAbi()
    {
        Assert.Equal(20, Marshal.SizeOf<InterceptionBackend.InterceptionMouseStroke>());
        Assert.Equal(0, (int)Marshal.OffsetOf<InterceptionBackend.InterceptionMouseStroke>(nameof(InterceptionBackend.InterceptionMouseStroke.state)));
        Assert.Equal(2, (int)Marshal.OffsetOf<InterceptionBackend.InterceptionMouseStroke>(nameof(InterceptionBackend.InterceptionMouseStroke.flags)));
        Assert.Equal(4, (int)Marshal.OffsetOf<InterceptionBackend.InterceptionMouseStroke>(nameof(InterceptionBackend.InterceptionMouseStroke.rolling)));
        Assert.Equal(8, (int)Marshal.OffsetOf<InterceptionBackend.InterceptionMouseStroke>(nameof(InterceptionBackend.InterceptionMouseStroke.x)));
        Assert.Equal(12, (int)Marshal.OffsetOf<InterceptionBackend.InterceptionMouseStroke>(nameof(InterceptionBackend.InterceptionMouseStroke.y)));
        Assert.Equal(16, (int)Marshal.OffsetOf<InterceptionBackend.InterceptionMouseStroke>(nameof(InterceptionBackend.InterceptionMouseStroke.information)));
    }

    [Theory]
    [InlineData(' ', "space", false)]
    [InlineData('\t', "tab", false)]
    [InlineData('\n', "enter", false)]
    [InlineData('\r', "enter", false)]
    [InlineData('a', "a", false)]
    [InlineData('Z', "z", true)]
    [InlineData('!', "1", true)]
    [InlineData('@', "2", true)]
    [InlineData('?', "/", true)]
    [InlineData(':', ";", true)]
    [InlineData('"', "'", true)]
    [InlineData('_', "-", true)]
    [InlineData('+', "=", true)]
    [InlineData('.', ".", false)]
    public void TryTranslateChar_MapsNamedCapitalsAndShiftedSymbols(
        char ch,
        string expectedKey,
        bool expectedShift)
    {
        Assert.True(InterceptionBackend.TryTranslateChar(ch, out string keyName, out bool shift));
        Assert.Equal(expectedKey, keyName);
        Assert.Equal(expectedShift, shift);
    }

    [Fact]
    public void WithinBudget_EnforcesNodeAndTimeLimits()
    {
        Assert.True(UiAutomationManager.WithinBudget(0, 500, 0, 2000));
        Assert.True(UiAutomationManager.WithinBudget(499, 500, 1999, 2000));
        Assert.False(UiAutomationManager.WithinBudget(500, 500, 100, 2000));
        Assert.False(UiAutomationManager.WithinBudget(10, 500, 2000, 2000));
    }

    [Fact]
    public void Matches_RespectsExactNameFlag()
    {
        var book = new UiAutomationManager.UiElementInfo(
            "Book", "", "Button", "", 0, 0, 10, 10, 5, 5, true, false, 1);
        var closeAccount = new UiAutomationManager.UiElementInfo(
            "Close Account", "", "Button", "", 0, 0, 10, 10, 5, 5, true, false, 1);
        var okPadded = new UiAutomationManager.UiElementInfo(
            " OK ", "", "Button", "", 0, 0, 10, 10, 5, 5, true, false, 1);

        Assert.True(UiAutomationManager.Matches(book, "OK", null, null, exactName: false));
        Assert.False(UiAutomationManager.Matches(book, "OK", null, null, exactName: true));

        Assert.True(UiAutomationManager.Matches(closeAccount, "Close", null, null, exactName: false));
        Assert.False(UiAutomationManager.Matches(closeAccount, "Close", null, null, exactName: true));

        Assert.True(UiAutomationManager.Matches(okPadded, "ok", null, null, exactName: true));
    }
}
