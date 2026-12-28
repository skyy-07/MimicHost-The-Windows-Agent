using System.Runtime.InteropServices;

namespace MimicHost.Agent.Win;

/// <summary>
/// Ensures the process uses physical pixels before capture or automation.
/// Called at startup so high-DPI and mixed-monitor desktops report and accept
/// physical-pixel coordinates for UIA, screenshots, and SendInput.
/// </summary>
public static class DpiAwareness
{
    private static readonly IntPtr PerMonitorAwareV2 = new(-4);

    public static void Enable()
    {
        try
        {
            if (!SetProcessDpiAwarenessContext(PerMonitorAwareV2))
            {
                // ERROR_ACCESS_DENIED means awareness was already set (usually
                // by the manifest), which is the success path we want.
                _ = SetThreadDpiAwarenessContext(PerMonitorAwareV2);
            }
        }
        catch (Exception ex) when (ex is DllNotFoundException or EntryPointNotFoundException)
        {
            // Older Windows builds lack the API; the manifest still applies.
        }
    }

    [DllImport("user32.dll")]
    private static extern bool SetProcessDpiAwarenessContext(IntPtr dpiContext);

    [DllImport("user32.dll")]
    private static extern IntPtr SetThreadDpiAwarenessContext(IntPtr dpiContext);
}
