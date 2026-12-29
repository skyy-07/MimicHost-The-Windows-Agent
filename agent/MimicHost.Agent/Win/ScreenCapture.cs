using System.Drawing;
using System.Drawing.Imaging;
using System.IO;
using System.Runtime.InteropServices;

namespace MimicHost.Agent.Win;

/// <summary>
/// Captures the Windows virtual desktop (or a region of it) as a PNG image
/// encoded in base64 so the Python planner/runner can inspect screen state.
/// </summary>
public static class ScreenCapture
{
    private const int SmXVirtualScreen = 76;
    private const int SmYVirtualScreen = 77;
    private const int SmCxVirtualScreen = 78;
    private const int SmCyVirtualScreen = 79;

    public sealed record CaptureResult(
        string PngBase64,
        int Left,
        int Top,
        int Width,
        int Height);

    public static CaptureResult Capture(
        int? x = null,
        int? y = null,
        int? width = null,
        int? height = null)
    {
        int vLeft = GetSystemMetrics(SmXVirtualScreen);
        int vTop = GetSystemMetrics(SmYVirtualScreen);
        int vWidth = Math.Max(1, GetSystemMetrics(SmCxVirtualScreen));
        int vHeight = Math.Max(1, GetSystemMetrics(SmCyVirtualScreen));

        int left = x ?? vLeft;
        int top = y ?? vTop;
        int defaultWidth = vWidth - (left - vLeft);
        int defaultHeight = vHeight - (top - vTop);
        int w = Math.Clamp(width ?? defaultWidth, 1, 16384);
        int h = Math.Clamp(height ?? defaultHeight, 1, 16384);

        using var bitmap = new Bitmap(w, h, PixelFormat.Format32bppArgb);
        using (var graphics = Graphics.FromImage(bitmap))
        {
            graphics.CopyFromScreen(left, top, 0, 0, new Size(w, h), CopyPixelOperation.SourceCopy);
        }

        using var ms = new MemoryStream();
        bitmap.Save(ms, ImageFormat.Png);
        return new CaptureResult(Convert.ToBase64String(ms.ToArray()), left, top, w, h);
    }

    [DllImport("user32.dll")]
    private static extern int GetSystemMetrics(int index);
}
