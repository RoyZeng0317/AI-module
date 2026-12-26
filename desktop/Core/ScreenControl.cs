using System.Diagnostics;
using System.Text;
using System.Text.Json;

namespace Sinco.Core;

public sealed record ControlEvent(string Event, string Text, int Id = 0, int Index = 0, string State = "", string[]? Steps = null, bool Ok = false, bool Allowed = false);

/// <summary>
/// 執行專案的 lib.screen_control（即時畫面電腦操作）。安全規則都在 Python 那一側；
/// 這裡只轉達事件，並把使用者的同意、拒絕、停止送回去。
/// </summary>
public sealed class ScreenControl
{
    Process? _process;
    readonly Lock _gate = new();

    public bool Running { get; private set; }

    public static bool Available(string projectDir) =>
        LocalServer.IsProject(projectDir)
        && (File.Exists(Path.Combine(projectDir, "lib", "screen_control.py"))
            || File.Exists(Path.Combine(projectDir, "lib", "screen_control", "__main__.py")));

    public async Task Run(string projectDir, string task, bool preview, Action<ControlEvent> onEvent)
    {
        if (Running) throw new ApiException("上一個操作還在進行");
        string[] args = ["-m", "lib.screen_control", "--json", .. preview ? ["--preview"] : Array.Empty<string>(), "--", task];
        var info = LocalServer.PythonProcess(projectDir, projectDir, args);
        info.RedirectStandardInput = true;
        info.StandardInputEncoding = new UTF8Encoding(false);
        using var process = new Process { StartInfo = info };
        Running = true;
        try
        {
            try
            {
                process.Start();
            }
            catch (System.ComponentModel.Win32Exception)
            {
                throw new ApiException("找不到 Python，請先在專案資料夾建立 .venv 或安裝 Python");
            }
            lock (_gate) _process = process;
            var errors = process.StandardError.ReadToEndAsync();
            var finished = false;
            while (await process.StandardOutput.ReadLineAsync() is { } line)
            {
                if (Parse(line) is not { } e) continue;
                finished |= e.Event is "done" or "error";
                onEvent(e);
            }
            await process.WaitForExitAsync();
            if (!finished)
            {
                var last = (await errors).Split('\n').LastOrDefault(l => l.Trim().Length > 0)?.Trim();
                onEvent(new ControlEvent("error", "操作程式中途停止了" + (last is null ? "" : $"：{last}")));
            }
        }
        finally
        {
            lock (_gate) _process = null;
            Running = false;
        }
    }

    public void Answer(int id, bool allow) => Write(new { type = "confirm", id, allow });

    /// <summary>請對方停止；五秒內沒有停下來，就直接結束它。</summary>
    public async void Stop()
    {
        Process? target;
        lock (_gate) target = _process;
        Write(new { type = "stop" });
        await Task.Delay(StopGrace);
        lock (_gate)
        {
            if (target is null || target != _process) return;
            try
            {
                target.Kill(entireProcessTree: true);
            }
            catch (Exception e) when (e is InvalidOperationException or System.ComponentModel.Win32Exception)
            {
                // 剛好在這時自己結束了
            }
        }
    }

    internal TimeSpan StopGrace { get; init; } = TimeSpan.FromSeconds(5);

    /// <summary>關閉 App 時用：關掉輸入，對方會自己安全停止。</summary>
    public void Abandon()
    {
        lock (_gate)
        {
            try { _process?.StandardInput.Close(); } catch (Exception e) when (e is IOException or InvalidOperationException) { }
        }
    }

    void Write(object message)
    {
        lock (_gate)
        {
            try
            {
                _process?.StandardInput.WriteLine(JsonSerializer.Serialize(message));
                _process?.StandardInput.Flush();
            }
            catch (Exception e) when (e is IOException or InvalidOperationException)
            {
                // 對方剛好結束，結果會從輸出那邊收到
            }
        }
    }

    internal static ControlEvent? Parse(string line)
    {
        try
        {
            using var doc = JsonDocument.Parse(line);
            var root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object) return null;
            string Text(string name) => root.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString()! : "";
            int Number(string name) => root.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number && v.TryGetInt32(out var n) ? n : 0;
            bool Flag(string name) => root.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.True;
            var kind = Text("event");
            if (kind.Length == 0) return null;
            var text = kind == "step" ? string.Join("　", new[] { Text("text"), Text("note") }.Where(s => s.Length > 0)) : Text("message");
            var steps = root.TryGetProperty("steps", out var s) && s.ValueKind == JsonValueKind.Array
                ? s.EnumerateArray().Select(x => x.ToString()).ToArray() : null;
            return new ControlEvent(kind, text, Number("id"), Number("index"), Text("state"), steps, Flag("ok"), Flag("allowed"));
        }
        catch (Exception e) when (e is JsonException or InvalidOperationException)
        {
            return null; // 函式庫偶爾會印出不是 JSON 的字
        }
    }
}
