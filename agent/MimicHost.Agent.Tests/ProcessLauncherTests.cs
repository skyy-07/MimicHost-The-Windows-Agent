using MimicHost.Agent.Win;
using Xunit;

namespace MimicHost.Agent.Tests;

[CollectionDefinition("ProcessState", DisableParallelization = true)]
public sealed class ProcessStateCollection
{
}

[Collection("ProcessState")]
public sealed class ProcessLauncherTests : IDisposable
{
    private readonly string _originalCwd;
    private readonly string? _originalPath;
    private readonly string _tempDir;
    private readonly string _pathDir;

    public ProcessLauncherTests()
    {
        _originalCwd = Environment.CurrentDirectory;
        _originalPath = Environment.GetEnvironmentVariable("PATH");
        _tempDir = Path.Combine(Path.GetTempPath(), $"mimichost-tests-{Guid.NewGuid():N}");
        _pathDir = Path.Combine(_tempDir, "pathbin");
        Directory.CreateDirectory(_tempDir);
        Directory.CreateDirectory(_pathDir);
        Environment.CurrentDirectory = _tempDir;
    }

    [Fact]
    public void ResolveExecutable_AbsolutePath_ChecksExistenceAndCanonicalises()
    {
        string existing = CreateFile(Path.Combine(_tempDir, "abs-tool.exe"));
        string missing = Path.Combine(_tempDir, "does-not-exist.exe");

        Assert.Equal(existing, ProcessLauncher.ResolveExecutable(existing));
        Assert.Null(ProcessLauncher.ResolveExecutable(missing));
        Assert.Null(ProcessLauncher.ResolveExecutable(@"\\evil\share\abs-tool.exe"));
        Assert.Null(ProcessLauncher.ResolveExecutable(@"\\?\C:\Windows\System32\notepad.exe"));
    }

    [Fact]
    public void ResolveExecutable_RelativePathWithDirectorySeparator_ResolvesToFullPath()
    {
        string subDir = Path.Combine(_tempDir, "sub");
        Directory.CreateDirectory(subDir);
        string expected = CreateFile(Path.Combine(subDir, "tool.exe"));

        Assert.Equal(expected, ProcessLauncher.ResolveExecutable(@"sub\tool.exe"));
        Assert.Equal(expected, ProcessLauncher.ResolveExecutable("sub/tool.exe"));
    }

    [Fact]
    public void ResolveExecutable_RelativeFileWithExtensionInCwd_ResolvesToFullPath()
    {
        string expected = CreateFile(Path.Combine(_tempDir, "cwd-tool.exe"));

        Assert.Equal(expected, ProcessLauncher.ResolveExecutable("cwd-tool.exe"));
        Assert.Equal(expected, ProcessLauncher.ResolveExecutable(@".\cwd-tool.exe"));
    }

    [Fact]
    public void ResolveExecutable_NonexistentRelativePath_ReturnsNull()
    {
        Assert.Null(ProcessLauncher.ResolveExecutable(@"missing\no-such-tool.exe"));
    }

    [Fact]
    public void ResolveExecutable_BareName_ResolvesViaPathWithExeExtension()
    {
        string uniqueName = $"mimichostpathtool{Guid.NewGuid():N}";
        string expected = CreateFile(Path.Combine(_pathDir, $"{uniqueName}.exe"));
        Environment.SetEnvironmentVariable("PATH", _pathDir);

        string? resolved = ProcessLauncher.ResolveExecutable(uniqueName);

        Assert.Equal(expected, resolved, ignoreCase: true);
    }

    [Fact]
    public void ResolveExecutable_BareNameWithExeExtension_ResolvesViaControlledPath()
    {
        string uniqueFile = $"mimichostexe{Guid.NewGuid():N}.exe";
        string expected = CreateFile(Path.Combine(_pathDir, uniqueFile));
        Environment.SetEnvironmentVariable("PATH", _pathDir);

        string? resolved = ProcessLauncher.ResolveExecutable(uniqueFile);

        Assert.Equal(expected, resolved, ignoreCase: true);
    }

    [Fact]
    public void ResolveExecutable_BareName_PrefersEarlierPathDirectory()
    {
        string secondDir = Path.Combine(_tempDir, "pathbin2");
        Directory.CreateDirectory(secondDir);
        string uniqueName = $"mimichostorder{Guid.NewGuid():N}";
        string first = CreateFile(Path.Combine(_pathDir, $"{uniqueName}.exe"));
        CreateFile(Path.Combine(secondDir, $"{uniqueName}.exe"));
        Environment.SetEnvironmentVariable("PATH", $"{_pathDir}{Path.PathSeparator}{secondDir}");

        string? resolved = ProcessLauncher.ResolveExecutable(uniqueName);

        Assert.Equal(first, resolved, ignoreCase: true);
    }

    [Fact]
    public void ResolveExecutable_BareExtensionlessNameInCwd_DoesNotMatchCwdFile()
    {
        string uniqueName = $"mimichostbare{Guid.NewGuid():N}";
        CreateFile(Path.Combine(_tempDir, uniqueName));
        Environment.SetEnvironmentVariable("PATH", _pathDir);

        Assert.Null(ProcessLauncher.ResolveExecutable(uniqueName));

        string expected = CreateFile(Path.Combine(_pathDir, $"{uniqueName}.exe"));

        string? resolved = ProcessLauncher.ResolveExecutable(uniqueName);
        Assert.Equal(expected, resolved, ignoreCase: true);
    }

    [Fact]
    public void ResolveExecutable_UnknownBareName_ReturnsNull()
    {
        Environment.SetEnvironmentVariable("PATH", _pathDir);
        Assert.Null(ProcessLauncher.ResolveExecutable($"mimichost-missing-{Guid.NewGuid():N}"));
    }

    private static string CreateFile(string path)
    {
        File.WriteAllText(path, string.Empty);
        return path;
    }

    public void Dispose()
    {
        Environment.CurrentDirectory = _originalCwd;
        Environment.SetEnvironmentVariable("PATH", _originalPath);
        try
        {
            if (Directory.Exists(_tempDir))
            {
                Directory.Delete(_tempDir, recursive: true);
            }
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }
    }
}
