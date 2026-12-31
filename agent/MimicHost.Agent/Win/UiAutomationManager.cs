using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Windows.Automation;

namespace MimicHost.Agent.Win;

/// <summary>
/// Windows UI Automation (UIA) inspection and control helpers.
///
/// Lets the Python planner discover real control bounding boxes (to move the
/// mouse there with human kinematics) and invoke or populate controls directly.
/// </summary>
public static class UiAutomationManager
{
    public sealed record UiElementInfo(
        string Name,
        string AutomationId,
        string ControlType,
        string ClassName,
        int Left,
        int Top,
        int Width,
        int Height,
        int CenterX,
        int CenterY,
        bool Enabled,
        bool Offscreen,
        int Depth);

    public sealed record InvokeResult(bool Invoked, string Method, UiElementInfo Element);

    internal const int DefaultFindMaxNodes = 500;
    internal const int MaxFindMaxNodes = 2000;
    internal const int DefaultFindTimeoutMs = 2000;
    internal const int MaxFindTimeoutMs = 10_000;
    internal const int DefaultListTreeTimeoutMs = 2000;

    internal static bool WithinBudget(
        int visited,
        int nodeLimit,
        long elapsedMs,
        long timeoutMs) =>
        visited < nodeLimit && elapsedMs < timeoutMs;

    public static List<UiElementInfo> ListTree(
        long? hwnd = null,
        int maxDepth = 4,
        int maxNodes = 200,
        int timeoutMs = DefaultListTreeTimeoutMs)
    {
        int depthLimit = Math.Clamp(maxDepth, 1, 10);
        int nodeLimit = Math.Clamp(maxNodes, 1, 1000);
        int timeoutLimit = Math.Clamp(timeoutMs, 50, MaxFindTimeoutMs);
        var root = ResolveRoot(hwnd);
        var results = new List<UiElementInfo>();
        if (root is null) return results;

        var sw = Stopwatch.StartNew();
        var queue = new Queue<(AutomationElement Element, int Depth)>();
        queue.Enqueue((root, 0));
        int visited = 0;

        while (queue.Count > 0 &&
               results.Count < nodeLimit &&
               WithinBudget(visited, nodeLimit * 2, sw.ElapsedMilliseconds, timeoutLimit))
        {
            var (current, depth) = queue.Dequeue();
            visited++;
            var info = TryInspect(current, depth);
            if (info is not null)
            {
                results.Add(info);
            }

            if (depth >= depthLimit || sw.ElapsedMilliseconds >= timeoutLimit) continue;

            AutomationElement? child = SafeFirstChild(current);
            while (child is not null &&
                   results.Count + queue.Count < nodeLimit * 2 &&
                   sw.ElapsedMilliseconds < timeoutLimit)
            {
                queue.Enqueue((child, depth + 1));
                child = SafeNextSibling(child);
            }
        }

        return results;
    }

    public static List<UiElementInfo> FindElements(
        string? name = null,
        string? automationId = null,
        string? controlType = null,
        long? hwnd = null,
        int maxDepth = 6,
        int maxResults = 20,
        int maxNodes = DefaultFindMaxNodes,
        int timeoutMs = DefaultFindTimeoutMs,
        bool exactName = false)
    {
        int depthLimit = Math.Clamp(maxDepth, 1, 12);
        int resultLimit = Math.Clamp(maxResults, 1, 200);
        int nodeLimit = Math.Clamp(maxNodes, 1, MaxFindMaxNodes);
        int timeoutLimit = Math.Clamp(timeoutMs, 50, MaxFindTimeoutMs);
        var root = ResolveRoot(hwnd);
        var results = new List<UiElementInfo>();
        if (root is null) return results;

        var sw = Stopwatch.StartNew();
        string? normType = NormaliseControlType(controlType);
        var queue = new Queue<(AutomationElement Element, int Depth)>();
        queue.Enqueue((root, 0));
        int visited = 0;

        while (queue.Count > 0 &&
               results.Count < resultLimit &&
               WithinBudget(visited, nodeLimit, sw.ElapsedMilliseconds, timeoutLimit))
        {
            var (current, depth) = queue.Dequeue();
            visited++;
            var info = TryInspect(current, depth);
            if (info is not null && Matches(info, name, automationId, normType, exactName))
            {
                results.Add(info);
            }

            if (depth >= depthLimit || sw.ElapsedMilliseconds >= timeoutLimit) continue;

            AutomationElement? child = SafeFirstChild(current);
            while (child is not null &&
                   visited + queue.Count < nodeLimit * 2 &&
                   sw.ElapsedMilliseconds < timeoutLimit)
            {
                queue.Enqueue((child, depth + 1));
                child = SafeNextSibling(child);
            }
        }

        return results;
    }

    public static InvokeResult? InvokeElement(
        string? name = null,
        string? automationId = null,
        string? controlType = null,
        long? hwnd = null,
        bool exactName = false)
    {
        var match = FindFirstRaw(name, automationId, controlType, hwnd, exactName: exactName);
        if (match is null) return null;

        var (element, info) = match.Value;
        if (element.TryGetCurrentPattern(InvokePattern.Pattern, out object? invokeObj) &&
            invokeObj is InvokePattern invoke)
        {
            invoke.Invoke();
            return new InvokeResult(true, "invoke", info);
        }

        if (element.TryGetCurrentPattern(TogglePattern.Pattern, out object? toggleObj) &&
            toggleObj is TogglePattern toggle)
        {
            toggle.Toggle();
            return new InvokeResult(true, "toggle", info);
        }

        if (element.TryGetCurrentPattern(SelectionItemPattern.Pattern, out object? selectObj) &&
            selectObj is SelectionItemPattern select)
        {
            select.Select();
            return new InvokeResult(true, "select", info);
        }

        return new InvokeResult(false, "none", info);
    }

    public static UiElementInfo? SetElementText(
        string value,
        string? name = null,
        string? automationId = null,
        string? controlType = null,
        long? hwnd = null,
        bool exactName = false)
    {
        var match = FindFirstRaw(name, automationId, controlType, hwnd, exactName: exactName);
        if (match is null) return null;

        var (element, info) = match.Value;
        if (element.TryGetCurrentPattern(ValuePattern.Pattern, out object? valObj) &&
            valObj is ValuePattern val)
        {
            if (val.Current.IsReadOnly)
            {
                throw new InvalidOperationException($"UI element '{info.Name}' is read-only");
            }
            val.SetValue(value);
            return info;
        }

        throw new InvalidOperationException($"UI element '{info.Name}' does not support ValuePattern");
    }

    private static (AutomationElement Element, UiElementInfo Info)? FindFirstRaw(
        string? name,
        string? automationId,
        string? controlType,
        long? hwnd,
        int maxNodes = DefaultFindMaxNodes,
        int timeoutMs = DefaultFindTimeoutMs,
        bool exactName = false)
    {
        int nodeLimit = Math.Clamp(maxNodes, 1, MaxFindMaxNodes);
        int timeoutLimit = Math.Clamp(timeoutMs, 50, MaxFindTimeoutMs);
        var root = ResolveRoot(hwnd);
        if (root is null) return null;

        var sw = Stopwatch.StartNew();
        string? normType = NormaliseControlType(controlType);
        var queue = new Queue<(AutomationElement Element, int Depth)>();
        queue.Enqueue((root, 0));
        int visited = 0;

        while (queue.Count > 0 &&
               WithinBudget(visited, nodeLimit, sw.ElapsedMilliseconds, timeoutLimit))
        {
            var (current, depth) = queue.Dequeue();
            visited++;
            var info = TryInspect(current, depth);
            if (info is not null && info.Enabled && Matches(info, name, automationId, normType, exactName))
            {
                return (current, info);
            }

            if (depth >= 8 || sw.ElapsedMilliseconds >= timeoutLimit) continue;

            AutomationElement? child = SafeFirstChild(current);
            while (child is not null &&
                   visited + queue.Count < nodeLimit * 2 &&
                   sw.ElapsedMilliseconds < timeoutLimit)
            {
                queue.Enqueue((child, depth + 1));
                child = SafeNextSibling(child);
            }
        }

        return null;
    }

    private static AutomationElement? ResolveRoot(long? hwnd)
    {
        try
        {
            if (hwnd is long handle && handle != 0)
            {
                return AutomationElement.FromHandle(new IntPtr(handle));
            }
            IntPtr foreground = GetForegroundWindow();
            if (foreground != IntPtr.Zero)
            {
                return AutomationElement.FromHandle(foreground);
            }
            return AutomationElement.RootElement;
        }
        catch (Exception ex) when (ex is ElementNotAvailableException or COMException or ArgumentException)
        {
            return null;
        }
    }

    private static UiElementInfo? TryInspect(AutomationElement element, int depth)
    {
        try
        {
            var c = element.Current;
            var rect = c.BoundingRectangle;
            int left = 0, top = 0, width = 0, height = 0;
            if (!rect.IsEmpty &&
                double.IsFinite(rect.Left) &&
                double.IsFinite(rect.Top) &&
                double.IsFinite(rect.Width) &&
                double.IsFinite(rect.Height))
            {
                left = (int)Math.Round(rect.Left);
                top = (int)Math.Round(rect.Top);
                width = Math.Max(0, (int)Math.Round(rect.Width));
                height = Math.Max(0, (int)Math.Round(rect.Height));
            }

            string rawType = c.ControlType?.ProgrammaticName ?? "";
            string shortType = rawType.StartsWith("ControlType.", StringComparison.Ordinal)
                ? rawType["ControlType.".Length..]
                : rawType;

            return new UiElementInfo(
                Name: c.Name ?? "",
                AutomationId: c.AutomationId ?? "",
                ControlType: shortType,
                ClassName: c.ClassName ?? "",
                Left: left,
                Top: top,
                Width: width,
                Height: height,
                CenterX: left + width / 2,
                CenterY: top + height / 2,
                Enabled: c.IsEnabled,
                Offscreen: c.IsOffscreen,
                Depth: depth);
        }
        catch (Exception ex) when (ex is ElementNotAvailableException or COMException or InvalidOperationException)
        {
            return null;
        }
    }

    private static AutomationElement? SafeFirstChild(AutomationElement element)
    {
        try
        {
            return TreeWalker.ControlViewWalker.GetFirstChild(element);
        }
        catch (Exception ex) when (ex is ElementNotAvailableException or COMException)
        {
            return null;
        }
    }

    private static AutomationElement? SafeNextSibling(AutomationElement element)
    {
        try
        {
            return TreeWalker.ControlViewWalker.GetNextSibling(element);
        }
        catch (Exception ex) when (ex is ElementNotAvailableException or COMException)
        {
            return null;
        }
    }

    private static string? NormaliseControlType(string? controlType)
    {
        if (string.IsNullOrWhiteSpace(controlType)) return null;
        string trimmed = controlType.Trim();
        return trimmed.StartsWith("ControlType.", StringComparison.OrdinalIgnoreCase)
            ? trimmed["ControlType.".Length..]
            : trimmed;
    }

    internal static bool Matches(
        UiElementInfo info,
        string? name,
        string? automationId,
        string? normType,
        bool exactName = false)
    {
        if (!string.IsNullOrWhiteSpace(name))
        {
            bool nameMatches = exactName
                ? string.Equals(info.Name.Trim(), name.Trim(), StringComparison.OrdinalIgnoreCase)
                : info.Name.Contains(name, StringComparison.OrdinalIgnoreCase);
            if (!nameMatches)
            {
                return false;
            }
        }
        if (!string.IsNullOrWhiteSpace(automationId) &&
            !string.Equals(info.AutomationId, automationId, StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }
        if (!string.IsNullOrWhiteSpace(normType) &&
            !string.Equals(info.ControlType, normType, StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }
        return true;
    }

    [DllImport("user32.dll")]
    private static extern IntPtr GetForegroundWindow();
}
