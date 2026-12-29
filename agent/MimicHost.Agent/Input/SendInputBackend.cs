using System.Runtime.InteropServices;

namespace MimicHost.Agent.Input;

/// <summary>
/// Documented Win32 input injection.
///
/// This is the default backend: it needs no driver, works on any Windows
/// desktop, and is honest about what it is.  Note that Windows marks these
/// events as injected (<c>LLKHF_INJECTED</c> / <c>LLMHF_INJECTED</c>), which
/// is exactly why the Interception backend exists for environments that
/// inspect those flags.  See docs/ACTUATION.md for the trade-offs.
/// </summary>
public sealed class SendInputBackend : IInputBackend
{
    private const uint InputMouse = 0;
    private const uint InputKeyboard = 1;

    private const uint MouseMove = 0x0001;
    private const uint MouseLeftDown = 0x0002;
    private const uint MouseLeftUp = 0x0004;
    private const uint MouseRightDown = 0x0008;
    private const uint MouseRightUp = 0x0010;
    private const uint MouseMiddleDown = 0x0020;
    private const uint MouseMiddleUp = 0x0040;
    private const uint MouseWheel = 0x0800;
    private const uint MouseVirtualDesk = 0x4000;
    private const uint MouseAbsolute = 0x8000;

    private const uint KeyExtended = 0x0001;
    private const uint KeyUp = 0x0002;
    private const uint KeyUnicode = 0x0004;
    private const uint KeyScanCode = 0x0008;

    private const uint MapVkToVsc = 0;

    private const int SmXVirtualScreen = 76;
    private const int SmYVirtualScreen = 77;
    private const int SmCxVirtualScreen = 78;
    private const int SmCyVirtualScreen = 79;

    public SendInputBackend()
    {
    }

    public string Name => "sendinput";
    public bool SupportsHardwareLevel => false;

    public void Move(int x, int y)
    {
        int left = GetSystemMetrics(SmXVirtualScreen);
        int top = GetSystemMetrics(SmYVirtualScreen);
        int width = Math.Max(1, GetSystemMetrics(SmCxVirtualScreen));
        int height = Math.Max(1, GetSystemMetrics(SmCyVirtualScreen));
        long nx = ((long)x - left) * 65535L / Math.Max(1, width - 1);
        long ny = ((long)y - top) * 65535L / Math.Max(1, height - 1);
        var input = new INPUT
        {
            type = InputMouse,
            U = new InputUnion
            {
                mi = new MOUSEINPUT
                {
                    dx = (int)Math.Clamp(nx, 0, 65535),
                    dy = (int)Math.Clamp(ny, 0, 65535),
                    mouseData = 0,
                    dwFlags = MouseMove | MouseAbsolute | MouseVirtualDesk,
                    time = 0,
                    dwExtraInfo = IntPtr.Zero,
                },
            },
        };
        Send(input);
    }

    public void Button(string button, bool down)
    {
        uint flag = (button.ToLowerInvariant(), down) switch
        {
            ("left", true) => MouseLeftDown,
            ("left", false) => MouseLeftUp,
            ("right", true) => MouseRightDown,
            ("right", false) => MouseRightUp,
            ("middle", true) => MouseMiddleDown,
            ("middle", false) => MouseMiddleUp,
            _ => throw new ArgumentException($"unknown button '{button}'"),
        };
        Send(new INPUT
        {
            type = InputMouse,
            U = new InputUnion
            {
                mi = new MOUSEINPUT { dwFlags = flag, dwExtraInfo = IntPtr.Zero },
            },
        });
    }

    public void Wheel(int delta)
    {
        Send(new INPUT
        {
            type = InputMouse,
            U = new InputUnion
            {
                mi = new MOUSEINPUT
                {
                    mouseData = unchecked((uint)delta),
                    dwFlags = MouseWheel,
                    dwExtraInfo = IntPtr.Zero,
                },
            },
        });
    }

    public void Key(string key, bool down)
    {
        if (!KeyMap.TryResolve(key, out ushort vk, out bool extended))
        {
            if (key.Length == 1 && !char.IsControl(key[0]) && !char.IsSurrogate(key[0]))
            {
                SendUnicode(key[0], down);
                return;
            }
            if (key.Length == 2 && char.IsSurrogatePair(key, 0))
            {
                SendUnicode(key[0], down);
                SendUnicode(key[1], down);
                return;
            }
            throw new ArgumentException($"unmapped key '{key}'");
        }

        ushort scan = (ushort)MapVirtualKey(vk, MapVkToVsc);
        uint flags = KeyScanCode;
        if (extended) flags |= KeyExtended;
        if (!down) flags |= KeyUp;

        Send(new INPUT
        {
            type = InputKeyboard,
            U = new InputUnion
            {
                ki = new KEYBDINPUT
                {
                    wVk = 0,
                    wScan = scan,
                    dwFlags = flags,
                    time = 0,
                    dwExtraInfo = IntPtr.Zero,
                },
            },
        });
    }

    public void Text(string text)
    {
        for (int i = 0; i < text.Length; i++)
        {
            char ch = text[i];
            if (ch == '\n' && i > 0 && text[i - 1] == '\r')
            {
                continue;
            }
            string? keyName = ch switch
            {
                '\n' or '\r' => "enter",
                '\t' => "tab",
                '\b' => "backspace",
                _ => null,
            };
            if (keyName is not null)
            {
                Key(keyName, true);
                Key(keyName, false);
                continue;
            }
            SendUnicode(ch, true);
            SendUnicode(ch, false);
        }
    }

    private static void SendUnicode(char ch, bool down)
    {
        uint flags = KeyUnicode | (down ? 0u : KeyUp);
        Send(new INPUT
        {
            type = InputKeyboard,
            U = new InputUnion
            {
                ki = new KEYBDINPUT
                {
                    wVk = 0,
                    wScan = ch,
                    dwFlags = flags,
                    time = 0,
                    dwExtraInfo = IntPtr.Zero,
                },
            },
        });
    }

    private static void Send(INPUT input)
    {
        var buffer = new[] { input };
        uint sent = SendInput(1, buffer, Marshal.SizeOf<INPUT>());
        if (sent != 1)
        {
            throw new InvalidOperationException(
                $"SendInput failed (error {Marshal.GetLastWin32Error()})");
        }
    }

    public void Dispose() { }

    // ------------------------------------------------------------------ //
    // interop
    // ------------------------------------------------------------------ //

    [StructLayout(LayoutKind.Sequential)]
    private struct INPUT
    {
        public uint type;
        public InputUnion U;
    }

    [StructLayout(LayoutKind.Explicit)]
    private struct InputUnion
    {
        [FieldOffset(0)] public MOUSEINPUT mi;
        [FieldOffset(0)] public KEYBDINPUT ki;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MOUSEINPUT
    {
        public int dx;
        public int dy;
        public uint mouseData;
        public uint dwFlags;
        public uint time;
        public IntPtr dwExtraInfo;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct KEYBDINPUT
    {
        public ushort wVk;
        public ushort wScan;
        public uint dwFlags;
        public uint time;
        public IntPtr dwExtraInfo;
    }

    [DllImport("user32.dll", SetLastError = true)]
    private static extern uint SendInput(uint nInputs, INPUT[] pInputs, int cbSize);

    [DllImport("user32.dll")]
    private static extern int GetSystemMetrics(int index);

    [DllImport("user32.dll")]
    private static extern uint MapVirtualKey(uint uCode, uint uMapType);
}
