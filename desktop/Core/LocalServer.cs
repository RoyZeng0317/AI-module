using System.Diagnostics;
using System.Text;

namespace Sinco.Core;

/// <summary>在這台電腦上啟動專案的 web/backend/app.py。只會關掉自己啟動的那一個。</summary>
public sealed class LocalServer
{
    readonly Queue<string> _log = new();
    Process? _process;

    public bool Running => _process is { HasExited: false };
    public string Log { get { lock (_log) return string.Join('\n', _log); } }

    public static bool IsProject(string dir) => dir.Length > 0 && File.Exists(Path.Combine(dir, "web", "backend", "app.py"));

    /// <summary>從 <paramref name="start"/> 往上找 AI-module 專案資料夾。</summary>
    public static string? FindProject(string start)
    {
        for (var dir = new DirectoryInfo(start); dir is not null; dir = dir.Parent)
            if (IsProject(dir.FullName)) return dir.FullName;
        return null;
    }

    /// <summary>優先用專案的 .venv，沒有才用系統的 Python。</summary>
    public static string Python(string projectDir)
    {
        var venv = OperatingSystem.IsWindows()
            ? Path.Combine(projectDir, ".venv", "Scripts", "python.exe")
            : Path.Combine(projectDir, ".venv", "bin", "python");
        return File.Exists(venv) ? venv : OperatingSystem.IsWindows() ? "python" : "python3";
    }

    public static ProcessStartInfo PythonProcess(string projectDir, string workingDir, params string[] args)
    {
        var info = new ProcessStartInfo(Python(projectDir), args)
        {
            WorkingDirectory = workingDir,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = new UTF8Encoding(false),
            StandardErrorEncoding = new UTF8Encoding(false),
        };
        info.Environment["PYTHONUTF8"] = "1";
        info.Environment["PYTHONUNBUFFERED"] = "1";
        return info;
    }

    /// <summary>啟動並等到 /api/health 有回應。載入模型可能要一兩分鐘。</summary>
    public async Task Start(string projectDir, SincoApi api)
    {
        if (!IsProject(projectDir)) throw new ApiException("找不到 AI-module 專案資料夾，請先到「設定」選擇");
        if (!api.BaseUri.IsLoopback) throw new ApiException("目前設定的是另一台電腦的網址，沒辦法從這裡啟動");
        if (!Running)
        {
            lock (_log) _log.Clear();
            var backend = Path.Combine(projectDir, "web", "backend");
            var info = PythonProcess(projectDir, backend, "app.py");
            info.Environment["PORT"] = api.BaseUri.Port.ToString();
            _process = new Process { StartInfo = info };
            _process.OutputDataReceived += (_, e) => Append(e.Data);
            _process.ErrorDataReceived += (_, e) => Append(e.Data);
            try
            {
                _process.Start();
            }
            catch (Exception e) when (e is System.ComponentModel.Win32Exception or InvalidOperationException)
            {
                _process = null;
                throw new ApiException("找不到 Python，請先在專案資料夾建立 .venv 或安裝 Python");
            }
            _process.BeginOutputReadLine();
            _process.BeginErrorReadLine();
        }
        for (var wait = Stopwatch.StartNew(); wait.Elapsed < TimeSpan.FromMinutes(3);)
        {
            if (!Running) throw new ApiException("Sinco 啟動後就停止了：\n" + LastLine());
            try
            {
                await api.CheckHealth();
                return;
            }
            catch (ApiException)
            {
                await Task.Delay(700);
            }
        }
        throw new ApiException("等了三分鐘 Sinco 還沒準備好，可以到「設定」看啟動紀錄");
    }

    public void Stop()
    {
        try
        {
            if (Running) _process!.Kill(entireProcessTree: true);
        }
        catch (Exception e) when (e is InvalidOperationException or System.ComponentModel.Win32Exception)
        {
            // 剛好在這時自己結束了
        }
        _process = null;
    }

    void Append(string? line)
    {
        if (line is null) return;
        lock (_log)
        {
            _log.Enqueue(line);
            if (_log.Count > 300) _log.Dequeue();
        }
    }

    string LastLine()
    {
        lock (_log) return _log.LastOrDefault(l => l.Trim().Length > 0) ?? "沒有留下任何訊息";
    }
}
