using System.Runtime.InteropServices;

namespace MimicHost.Agent.Input;

/// <summary>
/// Optional hardware-level backend built on the Interception driver
/// (github.com/oblitum/Interception).
///
/// Input is injected below the Win32 message layer, so applications and
/// filters see it as originating from a HID device rather than from
/// <c>SendInput</c>.  Use cases that legitimately need this include
/// applications that deliberately ignore synthetic input (some games, some
/// remote-console tools) and cyber-range agents whose realism depends on
/// indistinguishable HID provenance.
///
/// Requirements, all of which are the operator's responsibility:
///   * install the signed Interception driver,
///   * place interception.dll next to the agent binary,
///   * run with whatever privilege the driver demands on that host.
///
/// If any of that is missing the constructor fails and the caller falls back
/// to <see cref="SendInputBackend"/>.  Nothing here attempts to hide from, or
/// interfere with, endpoint security products.
/// </summary>
public sealed class InterceptionBackend : IInputBackend
{
    private const int InterceptionKeyboard = 1;
    private const int InterceptionMouse = 11;

    private const ushort KeyDown = 0x00;
    private const ushort KeyUpFlag = 0x01;
    private const ushort KeyE0 = 0x02;

    private const ushort MouseLeftDown = 0x001;
    private const ushort MouseLeftUp = 0x002;
    private const ushort MouseRightDown = 0x004;
    private const ushort MouseRightUp = 0x008;
    private const ushort MouseMiddleDown = 0x010;
    private const ushort MouseMiddleUp = 0x020;
    private const ushort MouseWheelFlag = 0x400;
    private const ushort MouseMoveRelative = 0x000;
    private const ushort MouseMoveAbsolute = 0x001;
    private const ushort MouseVirtualDesktop = 0x002;

    private static readonly Dictionary<char, string> ShiftedChars = new()
    {
        ['!'] = "1", ['@'] = "2", ['#'] = "3", ['$'] = "4", ['%'] = "5",
        ['^'] = "6", ['&'] = "7", ['*'] = "8", ['('] = "9", [')'] = "0",
        ['_'] = "-", ['+'] = "=", ['{'] = "[", ['}'] = "]", ['|'] = "\\",
        [':'] = ";", ['"'] = "'", ['<'] = ",", ['>'] = ".", ['?'] = "/",
        ['~'] = "`",
    };

    private const int SmXVirtualScreen = 76;
    private const int SmYVirtualScreen = 77;
    private const int SmCxVirtualScreen = 78;
    private const int SmCyVirtualScreen = 79;

    private IntPtr _context;
    private int _lastX;
    private int _lastY;

    public InterceptionBackend()
    {
        _context = interception_create_context();
        if (_context == IntPtr.Zero)
        {
            throw new InvalidOperationException(
                "Interception driver context could not be created. " +
                "Is the driver installed and interception.dll present?");
        }
        // Sending does not require a receive filter.  Installing a filter is
        // only necessary when the agent also consumes real device events,
        // which it deliberately does not do.
    }

    public string Name => "interception";
    public bool SupportsHardwareLevel => true;

    public void Move(int x, int y)
    {
        // Map virtual desktop coordinates into 0..65535 to match AgentServer.NormalisedPoint.
        int left = GetSystemMetrics(SmXVirtualScreen);
        int top = GetSystemMetrics(SmYVirtualScreen);
        int width = Math.Max(1, GetSystemMetrics(SmCxVirtualScreen));
        int height = Math.Max(1, GetSystemMetrics(SmCyVirtualScreen));
        int nx = (int)Math.Clamp(((long)x - left) * 65535L / Math.Max(1, width - 1), 0, 65535);
        int ny = (int)Math.Clamp(((long)y - top) * 65535L / Math.Max(1, height - 1), 0, 65535);

        var stroke = new InterceptionMouseStroke
        {
            state = 0,
            flags = MouseMoveAbsolute | MouseVirtualDesktop,
            rolling = 0,
            x = nx,
            y = ny,
            information = 0,
        };
        SendMouse(ref stroke);
        _lastX = x;
        _lastY = y;
    }

    public void Button(string button, bool down)
    {
        ushort state = (button.ToLowerInvariant(), down) switch
        {
            ("left", true) => MouseLeftDown,
            ("left", false) => MouseLeftUp,
            ("right", true) => MouseRightDown,
            ("right", false) => MouseRightUp,
            ("middle", true) => MouseMiddleDown,
            ("middle", false) => MouseMiddleUp,
            _ => throw new ArgumentException($"unknown button '{button}'"),
        };
        var stroke = new InterceptionMouseStroke
        {
            state = state,
            flags = MouseMoveRelative,
        };
        SendMouse(ref stroke);
    }

    public void Wheel(int delta)
    {
        short rolling = (short)Math.Clamp(delta, short.MinValue, short.MaxValue);
        var stroke = new InterceptionMouseStroke
        {
            state = MouseWheelFlag,
            flags = MouseMoveRelative,
            rolling = rolling,
        };
        SendMouse(ref stroke);
    }

    public void Key(string key, bool down)
    {
        if (!KeyMap.TryResolve(key, out ushort vk, out bool extended))
        {
            throw new ArgumentException($"unmapped key '{key}'");
        }

        ushort scan = (ushort)MapVirtualKey(vk, 0);
        var stroke = new InterceptionKeyStroke
        {
            code = scan,
            state = (ushort)((down ? KeyDown : KeyUpFlag) | (extended ? KeyE0 : 0)),
            information = 0,
        };
        SendKey(ref stroke);
    }

    public void Text(string text)
    {
        // Driver-level Unicode is not exposed; translate characters into
        // physical key events with explicit Shift down/up for capitals and
        // shifted symbols.
        for (int i = 0; i < text.Length; i++)
        {
            char ch = text[i];
            if (ch == '\r' && i + 1 < text.Length && text[i + 1] == '\n')
            {
                i++;
                ch = '\n';
            }

            if (!TryTranslateChar(ch, out string keyName, out bool shift))
            {
                continue;
            }

            if (shift) Key("shift", true);
            Key(keyName, true);
            Key(keyName, false);
            if (shift) Key("shift", false);
        }
    }

    internal static bool TryTranslateChar(char ch, out string keyName, out bool shift)
    {
        shift = false;
        switch (ch)
        {
            case ' ':
                keyName = "space";
                return true;
            case '\t':
                keyName = "tab";
                return true;
            case '\n':
            case '\r':
                keyName = "enter";
                return true;
        }

        if (ch is >= 'A' and <= 'Z')
        {
            keyName = char.ToLowerInvariant(ch).ToString();
            shift = true;
            return true;
        }

        if (ShiftedChars.TryGetValue(ch, out string? baseKey))
        {
            keyName = baseKey;
            shift = true;
            return true;
        }

        string candidate = ch.ToString();
        if (KeyMap.TryResolve(candidate, out _, out _))
        {
            keyName = candidate;
            return true;
        }

        keyName = "";
        return false;
    }

    private void SendKey(ref InterceptionKeyStroke stroke)
    {
        // interception_send signature:
        //   int interception_send(context, device, const stroke *, nstroke)
        // INTERCEPTION_KEYBOARD(0) == 1.
        uint sent = interception_send(_context, InterceptionKeyboard, ref stroke, 1);
        if (sent != 1)
        {
            throw new InvalidOperationException("interception_send rejected the keyboard stroke");
        }
    }

    private void SendMouse(ref InterceptionMouseStroke stroke)
    {
        // INTERCEPTION_MOUSE(0) == 11.
        uint sent = interception_send(_context, InterceptionMouse, ref stroke, 1);
        if (sent != 1)
        {
            throw new InvalidOperationException("interception_send rejected the mouse stroke");
        }
    }

    public void Dispose()
    {
        if (_context != IntPtr.Zero)
        {
            interception_destroy_context(_context);
            _context = IntPtr.Zero;
        }
    }

    /// <summary>Matches native <c>InterceptionKeyStroke</c> in interception.h (8 bytes).</summary>
    [StructLayout(LayoutKind.Sequential)]
    internal struct InterceptionKeyStroke
    {
        public ushort code;
        public ushort state;
        public uint information;
    }

    /// <summary>Matches native <c>InterceptionMouseStroke</c> in interception.h (20 bytes).</summary>
    [StructLayout(LayoutKind.Sequential)]
    internal struct InterceptionMouseStroke
    {
        public ushort state;
        public ushort flags;
        public short rolling;
        public int x;
        public int y;
        public uint information;
    }

    [DllImport("interception.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern IntPtr interception_create_context();

    [DllImport("interception.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern void interception_destroy_context(IntPtr context);

    [DllImport("interception.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern uint interception_send(IntPtr context, int device, ref InterceptionKeyStroke stroke, uint n);

    [DllImport("interception.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern uint interception_send(IntPtr context, int device, ref InterceptionMouseStroke stroke, uint n);

    [DllImport("user32.dll")]
    private static extern int GetSystemMetrics(int index);

    [DllImport("user32.dll")]
    private static extern uint MapVirtualKey(uint uCode, uint uMapType);
}
