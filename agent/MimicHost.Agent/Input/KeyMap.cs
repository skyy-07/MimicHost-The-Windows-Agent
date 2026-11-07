namespace MimicHost.Agent.Input;

/// <summary>
/// Logical key names to Windows virtual-key codes.
///
/// The Python core emits *logical* keys, never virtual-key numbers, so this
/// table is the single place where the two worlds meet.  Shifted characters
/// are not handled here: the typing model emits an explicit shift down/up
/// around the base key, exactly like a physical keyboard.
/// </summary>
public static class KeyMap
{
    private static readonly Dictionary<string, ushort> Named = new(StringComparer.OrdinalIgnoreCase)
    {
        ["backspace"] = 0x08, ["tab"] = 0x09, ["enter"] = 0x0D, ["return"] = 0x0D,
        ["shift"] = 0x10, ["ctrl"] = 0x11, ["control"] = 0x11, ["alt"] = 0x12,
        ["pause"] = 0x13, ["capslock"] = 0x14, ["esc"] = 0x1B, ["escape"] = 0x1B,
        ["space"] = 0x20, ["pageup"] = 0x21, ["pagedown"] = 0x22, ["end"] = 0x23,
        ["home"] = 0x24, ["left"] = 0x25, ["up"] = 0x26, ["right"] = 0x27, ["down"] = 0x28,
        ["printscreen"] = 0x2C, ["insert"] = 0x2D, ["delete"] = 0x2E, ["del"] = 0x2E,
        ["win"] = 0x5B, ["lwin"] = 0x5B, ["rwin"] = 0x5C, ["menu"] = 0x5D,
        ["numlock"] = 0x90, ["scrolllock"] = 0x91,
        [";"] = 0xBA, ["="] = 0xBB, [","] = 0xBC, ["-"] = 0xBD, ["."] = 0xBE,
        ["/"] = 0xBF, ["`"] = 0xC0, ["["] = 0xDB, ["\\"] = 0xDC, ["]"] = 0xDD,
        ["'"] = 0xDE,
    };

    private static readonly HashSet<ushort> Extended = new()
    {
        0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E,
        0x5B, 0x5C, 0x5D, 0x90, 0xA3, 0xA5,
    };

    public static bool TryResolve(string name, out ushort vk, out bool extended)
    {
        extended = false;
        if (string.IsNullOrEmpty(name))
        {
            vk = 0;
            return false;
        }

        if (name.Length == 1)
        {
            char c = char.ToUpperInvariant(name[0]);
            if (c is >= 'A' and <= 'Z') { vk = c; return true; }
            if (c is >= '0' and <= '9') { vk = c; return true; }
        }

        if (name.Length >= 2 && (name[0] is 'f' or 'F') &&
            int.TryParse(name.AsSpan(1), out int fn) && fn is >= 1 and <= 24)
        {
            vk = (ushort)(0x70 + fn - 1);
            return true;
        }

        if (Named.TryGetValue(name, out vk))
        {
            extended = Extended.Contains(vk);
            return true;
        }

        return false;
    }

    public static ushort ToVirtualKey(string name) =>
        TryResolve(name, out ushort vk, out _) ? vk : (ushort)0;
}
