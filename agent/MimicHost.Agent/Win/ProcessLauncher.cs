using System.IO;
using System.Runtime.InteropServices;
using System.Text;

namespace MimicHost.Agent.Win;

/// <summary>
/// Launch a process with an explicit parent.
///
/// <c>PROC_THREAD_ATTRIBUTE_PARENT_PROCESS</c> lets the caller choose the
/// parent recorded for the new process.  A simulation agent uses it to make
/// an application's lineage match how a user would have started it, instead
/// of exposing the automation host as the parent in Sysmon Event ID 1.
///
/// Prefer <see cref="ShellLauncher"/> when the shell can do the job: this API
/// is only needed when the parent must be something other than explorer.exe.
/// </summary>
public static class ProcessLauncher
{
    private const uint CreateUnicodeEnvironment = 0x00000400;
    private const uint ExtendedStartupInfoPresent = 0x00080000;
    private const uint ProcessCreateProcess = 0x0080;
    private const int ProcThreadAttributeParentProcess = 0x00020000;

    public static int? LaunchWithParent(
        string executable,
        string arguments,
        int parentProcessId,
        string? workingDirectory = null)
    {
        IntPtr parent = OpenProcess(ProcessCreateProcess, false, parentProcessId);
        if (parent == IntPtr.Zero) return null;

        IntPtr attributeList = IntPtr.Zero;
        bool attributeListInitialized = false;
        IntPtr parentValue = IntPtr.Zero;
        try
        {
            nuint size = 0;
            InitializeProcThreadAttributeList(IntPtr.Zero, 1, 0, ref size);
            if (size == 0)
            {
                return null;
            }
            attributeList = Marshal.AllocHGlobal((int)size);
            if (!InitializeProcThreadAttributeList(attributeList, 1, 0, ref size))
            {
                return null;
            }
            attributeListInitialized = true;

            // UpdateProcThreadAttribute expects a pointer to the attribute
            // value, not the handle itself.
            parentValue = Marshal.AllocHGlobal(IntPtr.Size);
            Marshal.WriteIntPtr(parentValue, parent);

            if (!UpdateProcThreadAttribute(
                    attributeList,
                    0,
                    (IntPtr)ProcThreadAttributeParentProcess,
                    parentValue,
                    (nuint)IntPtr.Size,
                    IntPtr.Zero,
                    IntPtr.Zero))
            {
                return null;
            }

            var startup = new STARTUPINFOEX
            {
                StartupInfo = new STARTUPINFO
                {
                    cb = Marshal.SizeOf<STARTUPINFOEX>(),
                    lpDesktop = "winsta0\\default",
                },
                lpAttributeList = attributeList,
            };

            string? applicationName = ResolveExecutable(executable);
            string quotedExe = $"\"{(applicationName ?? executable).Replace("\"", "")}\"";
            var commandLine = new StringBuilder(
                string.IsNullOrEmpty(arguments) ? quotedExe : $"{quotedExe} {arguments}");
            bool created = CreateProcess(
                applicationName,
                commandLine,
                IntPtr.Zero,
                IntPtr.Zero,
                false,
                ExtendedStartupInfoPresent | CreateUnicodeEnvironment,
                IntPtr.Zero,
                workingDirectory,
                ref startup,
                out PROCESS_INFORMATION info);

            if (!created) return null;

            CloseHandle(info.hThread);
            CloseHandle(info.hProcess);
            return info.dwProcessId;
        }
        finally
        {
            if (parentValue != IntPtr.Zero)
            {
                Marshal.FreeHGlobal(parentValue);
            }
            if (attributeList != IntPtr.Zero)
            {
                if (attributeListInitialized)
                {
                    DeleteProcThreadAttributeList(attributeList);
                }
                Marshal.FreeHGlobal(attributeList);
            }
            CloseHandle(parent);
        }
    }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct STARTUPINFO
    {
        public int cb;
        public string? lpReserved;
        public string? lpDesktop;
        public string? lpTitle;
        public int dwX;
        public int dwY;
        public int dwXSize;
        public int dwYSize;
        public int dwXCountChars;
        public int dwYCountChars;
        public int dwFillAttribute;
        public int dwFlags;
        public short wShowWindow;
        public short cbReserved2;
        public IntPtr lpReserved2;
        public IntPtr hStdInput;
        public IntPtr hStdOutput;
        public IntPtr hStdError;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct STARTUPINFOEX
    {
        public STARTUPINFO StartupInfo;
        public IntPtr lpAttributeList;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct PROCESS_INFORMATION
    {
        public IntPtr hProcess;
        public IntPtr hThread;
        public int dwProcessId;
        public int dwThreadId;
    }

    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    private static extern bool CreateProcess(
        string? applicationName,
        StringBuilder commandLine,
        IntPtr processAttributes,
        IntPtr threadAttributes,
        bool inheritHandles,
        uint creationFlags,
        IntPtr environment,
        string? currentDirectory,
        ref STARTUPINFOEX startupInfo,
        out PROCESS_INFORMATION processInformation);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool InitializeProcThreadAttributeList(
        IntPtr attributeList, int attributeCount, int flags, ref nuint size);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool UpdateProcThreadAttribute(
        IntPtr attributeList,
        uint flags,
        IntPtr attribute,
        IntPtr value,
        nuint size,
        IntPtr previousValue,
        IntPtr returnSize);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern void DeleteProcThreadAttributeList(IntPtr attributeList);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern IntPtr OpenProcess(uint access, bool inheritHandle, int processId);

    private static string? ResolveExecutable(string executable)
    {
        if (Path.IsPathFullyQualified(executable))
        {
            return executable;
        }

        if (File.Exists(executable) &&
            (Path.IsPathRooted(executable) ||
             Path.HasExtension(executable) ||
             executable.Contains(Path.DirectorySeparatorChar) ||
             executable.Contains(Path.AltDirectorySeparatorChar)))
        {
            return Path.GetFullPath(executable);
        }

        var buffer = new StringBuilder(32768);
        uint len = SearchPath(null, executable, ".exe", (uint)buffer.Capacity, buffer, out _);
        if (len > 0 && len < buffer.Capacity)
        {
            return buffer.ToString();
        }

        return null;
    }

    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    private static extern uint SearchPath(
        string? path,
        string fileName,
        string? extension,
        uint bufferLength,
        StringBuilder buffer,
        out IntPtr filePart);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool CloseHandle(IntPtr handle);
}
