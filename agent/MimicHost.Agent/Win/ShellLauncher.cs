using System.Runtime.InteropServices;

namespace MimicHost.Agent.Win;

/// <summary>
/// Launch a process through the interactive shell.
///
/// <c>Shell.Application.ShellExecute</c> asks explorer.exe to start the
/// target, which produces the process lineage a user-initiated launch
/// actually has: the new process's parent is explorer.exe, it inherits the
/// interactive desktop, and it appears in the shell's MRU/JumpList
/// bookkeeping because it really was launched by the shell.
///
/// This is the preferred launch path.  <see cref="ProcessLauncher"/> exists
/// for the cases where an explicit parent must be chosen.
/// </summary>
public static class ShellLauncher
{
    public static bool Launch(string file, string arguments = "", string? workingDirectory = null)
    {
        object? shell = null;
        try
        {
            Type? progId = Type.GetTypeFromProgID("Shell.Application");
            if (progId is null) return false;
            shell = Activator.CreateInstance(progId);
            if (shell is null) return false;

            dynamic dispatch = shell;
            dispatch.ShellExecute(
                file,
                arguments ?? string.Empty,
                workingDirectory ?? string.Empty,
                "open",
                1);
            return true;
        }
        catch (COMException)
        {
            return false;
        }
        finally
        {
            if (shell is not null && Marshal.IsComObject(shell))
            {
                Marshal.FinalReleaseComObject(shell);
            }
        }
    }
}
