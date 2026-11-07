using System.Diagnostics;
using System.Runtime.InteropServices;

namespace MimicHost.Agent.Win;

/// <summary>Window enumeration and foreground activation.</summary>
public static class WindowManager
{
    private const int SwRestore = 9;
    private const uint ProcessQueryLimitedInformation = 0x1000;

    public static int? FindProcessId(string match)
    {
        string target = Normalise(match);
        int? found = null;

        EnumWindows((hWnd, _) =>
        {
            if (!IsWindowVisible(hWnd)) return true;
            GetWindowThreadProcessId(hWnd, out uint pid);
            string? name = ProcessName(pid);
            if (name is not null && string.Equals(name, target, StringComparison.OrdinalIgnoreCase))
            {
                found = (int)pid;
                return false;
            }
            return true;
        }, IntPtr.Zero);

        return found;
    }

    public static bool Focus(string match)
    {
        string target = Normalise(match);
        IntPtr handle = IntPtr.Zero;
        uint targetPid = 0;

        EnumWindows((hWnd, _) =>
        {
            if (!IsWindowVisible(hWnd)) return true;
            GetWindowThreadProcessId(hWnd, out uint pid);
            string? name = ProcessName(pid);
            if (name is not null && string.Equals(name, target, StringComparison.OrdinalIgnoreCase))
            {
                handle = hWnd;
                targetPid = pid;
                return false;
            }
            return true;
        }, IntPtr.Zero);

        if (handle == IntPtr.Zero) return false;
        if (IsIconic(handle)) ShowWindow(handle, SwRestore);

        // Windows refuses SetForegroundWindow from a background process.  The
        // documented workaround is to attach to the foreground thread's input
        // queue for the duration of the call.
        IntPtr foreground = GetForegroundWindow();
        uint foregroundThread = GetWindowThreadProcessId(foreground, out _);
        uint currentThread = GetCurrentThreadId();
        bool attached = false;
        if (foregroundThread != 0 && foregroundThread != currentThread)
        {
            attached = AttachThreadInput(currentThread, foregroundThread, true);
        }

        bool ok = SetForegroundWindow(handle);
        if (attached)
        {
            AttachThreadInput(currentThread, foregroundThread, false);
        }

        BringWindowToTop(handle);
        return ok;
    }

    public static int? FindExplorerProcessId()
    {
        foreach (var process in Process.GetProcessesByName("explorer"))
        {
            try
            {
                if (!process.HasExited) return process.Id;
            }
            catch (InvalidOperationException) { /* raced */ }
        }
        return null;
    }

    private static string Normalise(string match)
    {
        string name = match.Replace('/', '\\');
        int slash = name.LastIndexOf('\\');
        if (slash >= 0) name = name[(slash + 1)..];
        return name.ToLowerInvariant();
    }

    private static string? ProcessName(uint pid)
    {
        try
        {
            using var process = Process.GetProcessById((int)pid);
            return (process.ProcessName + ".exe").ToLowerInvariant();
        }
        catch (ArgumentException)
        {
            return null;
        }
        catch (InvalidOperationException)
        {
            return null;
        }
    }

    private delegate bool EnumWindowsProc(IntPtr hWnd, IntPtr lParam);

    [DllImport("user32.dll")]
    private static extern bool EnumWindows(EnumWindowsProc callback, IntPtr lParam);

    [DllImport("user32.dll")]
    private static extern bool IsWindowVisible(IntPtr hWnd);

    [DllImport("user32.dll")]
    private static extern bool IsIconic(IntPtr hWnd);

    [DllImport("user32.dll")]
    private static extern bool ShowWindow(IntPtr hWnd, int command);

    [DllImport("user32.dll")]
    private static extern bool SetForegroundWindow(IntPtr hWnd);

    [DllImport("user32.dll")]
    private static extern bool BringWindowToTop(IntPtr hWnd);

    [DllImport("user32.dll")]
    private static extern IntPtr GetForegroundWindow();

    [DllImport("user32.dll")]
    private static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint processId);

    [DllImport("kernel32.dll")]
    private static extern uint GetCurrentThreadId();

    [DllImport("user32.dll")]
    private static extern bool AttachThreadInput(uint idAttach, uint idAttachTo, bool attach);
}
