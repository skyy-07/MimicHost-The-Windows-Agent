using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;

namespace MimicHost.Agent.Win;

/// <summary>Window enumeration, inspection, and foreground activation.</summary>
public static class WindowManager
{
    public sealed record WindowInfo(
        long Handle,
        int ProcessId,
        string Process,
        string Title,
        int Left,
        int Top,
        int Width,
        int Height,
        bool Focused);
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
        if (string.IsNullOrEmpty(target)) return false;

        IntPtr handle = IntPtr.Zero;
        IntPtr titleFallback = IntPtr.Zero;
        IntPtr emptyMatchFallback = IntPtr.Zero;

        EnumWindows((hWnd, _) =>
        {
            if (!IsWindowVisible(hWnd)) return true;
            var info = InspectWindow(hWnd, focused: false);
            bool hasSurface = info is not null && (!string.IsNullOrEmpty(info.Title) || (info.Width > 0 && info.Height > 0));
            bool processMatch = info is not null &&
                (string.Equals(info.Process, target, StringComparison.OrdinalIgnoreCase) ||
                 (!target.EndsWith(".exe", StringComparison.OrdinalIgnoreCase) &&
                  string.Equals(info.Process, target + ".exe", StringComparison.OrdinalIgnoreCase)));
            if (processMatch)
            {
                if (hasSurface)
                {
                    handle = hWnd;
                    return false;
                }
                if (emptyMatchFallback == IntPtr.Zero) emptyMatchFallback = hWnd;
                return true;
            }
            if (hasSurface && titleFallback == IntPtr.Zero && info is not null &&
                (info.Title.Contains(target, StringComparison.OrdinalIgnoreCase) ||
                 info.Process.Contains(target, StringComparison.OrdinalIgnoreCase)))
            {
                titleFallback = hWnd;
            }
            return true;
        }, IntPtr.Zero);

        if (handle == IntPtr.Zero)
        {
            handle = titleFallback != IntPtr.Zero ? titleFallback : emptyMatchFallback;
        }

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

    public static List<WindowInfo> ListWindows()
    {
        var result = new List<WindowInfo>();
        IntPtr foreground = GetForegroundWindow();
        // One process lookup per PID instead of one per top-level window.
        var processNames = new Dictionary<uint, string?>();

        EnumWindows((hWnd, _) =>
        {
            if (!IsWindowVisible(hWnd)) return true;
            var info = InspectWindow(hWnd, hWnd == foreground, processNames);
            if (info is not null && (!string.IsNullOrEmpty(info.Title) || (info.Width > 0 && info.Height > 0)))
            {
                result.Add(info);
            }
            return true;
        }, IntPtr.Zero);

        return result;
    }

    public static WindowInfo? GetActiveWindow()
    {
        IntPtr foreground = GetForegroundWindow();
        if (foreground == IntPtr.Zero) return null;
        return InspectWindow(foreground, focused: true);
    }

    private static WindowInfo? InspectWindow(
        IntPtr hWnd,
        bool focused,
        Dictionary<uint, string?>? processCache = null)
    {
        GetWindowThreadProcessId(hWnd, out uint pid);
        string? processName;
        if (processCache is null || !processCache.TryGetValue(pid, out processName))
        {
            processName = ProcessName(pid);
            processCache?.Add(pid, processName);
        }
        string process = processName ?? "";
        int len = GetWindowTextLength(hWnd);
        string title = "";
        if (len > 0)
        {
            var sb = new StringBuilder(len + 1);
            if (GetWindowText(hWnd, sb, sb.Capacity) > 0)
            {
                title = sb.ToString();
            }
        }
        GetWindowRect(hWnd, out RECT rect);
        return new WindowInfo(
            Handle: hWnd.ToInt64(),
            ProcessId: (int)pid,
            Process: process,
            Title: title,
            Left: rect.Left,
            Top: rect.Top,
            Width: Math.Max(0, rect.Right - rect.Left),
            Height: Math.Max(0, rect.Bottom - rect.Top),
            Focused: focused);
    }

    public static int? FindExplorerProcessId()
    {
        Process[] processes = Process.GetProcessesByName("explorer");
        try
        {
            foreach (var process in processes)
            {
                try
                {
                    if (!process.HasExited) return process.Id;
                }
                catch (Exception ex) when (ex is InvalidOperationException or System.ComponentModel.Win32Exception) { /* raced or access denied */ }
            }
            return null;
        }
        finally
        {
            foreach (var process in processes)
            {
                process.Dispose();
            }
        }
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

    [StructLayout(LayoutKind.Sequential)]
    private struct RECT
    {
        public int Left;
        public int Top;
        public int Right;
        public int Bottom;
    }

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    private static extern int GetWindowText(IntPtr hWnd, StringBuilder lpString, int nMaxCount);

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    private static extern int GetWindowTextLength(IntPtr hWnd);

    [DllImport("user32.dll")]
    private static extern bool GetWindowRect(IntPtr hWnd, out RECT lpRect);

    [DllImport("user32.dll")]
    private static extern bool AttachThreadInput(uint idAttach, uint idAttachTo, bool attach);
}
