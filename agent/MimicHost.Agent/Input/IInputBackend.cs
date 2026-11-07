namespace MimicHost.Agent.Input;

/// <summary>
/// The narrow surface the agent exposes to the protocol layer.  Two
/// implementations exist: the documented Win32 <c>SendInput</c> path and the
/// optional Interception kernel driver path.
/// </summary>
public interface IInputBackend : IDisposable
{
    string Name { get; }

    /// <summary>Move the cursor.  Coordinates are in virtual-desktop pixels.</summary>
    void Move(int x, int y);

    void Button(string button, bool down);

    void Wheel(int delta);

    /// <summary>Press or release a logical key name ("a", "enter", "shift").</summary>
    void Key(string key, bool down);

    /// <summary>Type a string as Unicode input (convenience path).</summary>
    void Text(string text);

    bool SupportsHardwareLevel { get; }
}
