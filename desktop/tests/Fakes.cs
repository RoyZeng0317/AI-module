using System.Net;
using System.Text;
using Avalonia;
using Avalonia.Headless;
using Sinco.Core;

[assembly: AvaloniaTestApplication(typeof(Sinco.Tests.TestApp))]
[assembly: CollectionBehavior(DisableTestParallelization = true)]

namespace Sinco.Tests;

public static class TestApp
{
    public static AppBuilder BuildAvaloniaApp() =>
        AppBuilder.Configure<App>().UseSkia().UseHeadless(new AvaloniaHeadlessPlatformOptions { UseHeadlessDrawing = false });
}

/// <summary>假的後端；Chat 決定 /api/chat 怎麼回。</summary>
sealed class FakeServer : HttpMessageHandler
{
    public Func<string, CancellationToken, Task<HttpResponseMessage>> Chat = (_, _) => Task.FromResult(Json("""{"reply":"收到","trace":"測試"}"""));
    public string? Routes = """["/api/chat","/api/detect"]""";
    public string Detections = """{"detections":[{"label":"cat","confidence":0.9,"box":[1,1,30,30]},{"label":"cup","confidence":0.2,"box":[5,5,9,9]}],"width":64,"height":48}""";
    public string? Heard = "今天天氣如何"; // null 就是模型還沒準備好
    public byte[] Voice = new Sound(new short[2400], 24000).ToWav();
    public List<byte[]> Uploads = [];
    public List<string> Spoken = [];
    public string Title = "舊對話";
    public bool Down;
    /// <summary>要登入的伺服器：帳號 roy、密碼 admin-pass；Token 是目前有效的憑證。</summary>
    public bool NeedsLogin;
    public string? Token;
    public string Role = "admin", Name = "roy";
    public int ChatCalls;
    public int Cleared, ClearStatus = 200;
    public TaskCompletionSource? Hold; // 讓讀取舊對話停在半路

    public static HttpResponseMessage Json(string body, int status = 200) =>
        new((HttpStatusCode)status) { Content = new StringContent(body, Encoding.UTF8, "application/json") };

    protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken stop)
    {
        if (Down) throw new HttpRequestException("down");
        var body = request.Content is null ? "" : await request.Content.ReadAsStringAsync(stop);
        if (NeedsLogin)
        {
            var path = request.RequestUri!.AbsolutePath;
            if (path == "/api/account/login")
            {
                if (!body.Contains("admin-pass")) return Json("""{"detail":"帳號或密碼不對"}""", 401);
                Token = "t1";
                var ok = Json($$"""{"role":"{{Role}}","name":"{{Name}}"}""");
                ok.Headers.TryAddWithoutValidation("Set-Cookie", "sinco_admin=t1; HttpOnly; Path=/; SameSite=strict");
                ok.Headers.TryAddWithoutValidation("Set-Cookie", "sinco_user=\"\"; Max-Age=0");
                return ok;
            }
            var signedIn = Token is not null && request.Headers.TryGetValues("Cookie", out var sent) && sent.Single() == $"sinco_admin={Token}";
            if (path == "/api/account/session") return Json(signedIn ? $$"""{"role":"{{Role}}","name":"{{Name}}"}""" : """{"role":null,"name":null}""");
            if (path == "/api/account/logout") Token = null;
            if (path == "/api/account/logout") return Json("""{"role":null,"name":null}""");
            if (Role != "admin" && path is ("/api/gpu_info" or "/api/notifications/mark_all_read")) return Json("""{"detail":"需要管理員登入"}""", 401);
            if (!signedIn && path != "/api/health") return Json("""{"detail":"請先登入"}""", 401);
        }
        const string now = "2026-12-25T00:00:00+00:00";
        switch (request.RequestUri!.AbsolutePath)
        {
            case "/api/health": return Json("""{"status":"ok"}""");
            case "/api/features": return Routes is null ? Json("""{"detail":"Not Found"}""", 404) : Json($$"""{"api_version":1,"routes":{{Routes}}}""");
            case "/api/commands":
                return Json("""{"commands":["clear","help","memory","model"],"arg_suggestions":{"model":["auto","code"],"memory":["list","add"],"character":["周柯宇"]},"model_modes":["auto","code"],"model_labels":{"auto":"自動","code":"程式碼"}}""");
            case "/api/usage": return Json("""{"chars_used":5000,"char_limit":20000,"window_hours":24}""");
            case "/api/gpu_info": return Json("""{"available":true,"name":"RTX 4060","cuda_version":"12","total_memory_mb":8188,"used_memory_mb":2048,"temperature_c":51}""");
            case "/api/notifications": return Json($$"""[{"id":"1","message":"訓練完成","created_at":"{{now}}","read":false}]""");
            case "/api/conversations" when request.Method == HttpMethod.Post: return Json($$"""{"id":"c1","title":"新對話","updated_at":"{{now}}"}""");
            case "/api/conversations": return Json($$"""[{"id":"old","title":"{{Title}}","updated_at":"{{now}}"}]""");
            case "/api/conversations/old":
                if (Hold is not null) await Hold.Task;
                return Json("""{"title":"舊對話","messages":[{"role":"user","content":"舊問題"},{"role":"assistant","content":"舊答案"}]}""");
            case "/api/conversations/c1/clear":
                if (Hold is not null) await Hold.Task;
                if (ClearStatus == 200) Cleared++;
                return Json(ClearStatus == 200 ? "{}" : "{\"detail\":\"壞了\"}", ClearStatus);
            case "/api/detect": return Json(Detections);
            case "/api/voice/transcribe":
                Uploads.Add(await request.Content!.ReadAsByteArrayAsync(stop));
                if (Hold is not null) await Hold.Task.WaitAsync(stop);
                return Heard is null ? Json("""{"detail":"語音辨識模型尚未訓練"}""", 503) : Json(System.Text.Json.JsonSerializer.Serialize(new { text = Heard }));
            case "/api/voice/speak":
                Spoken.Add(System.Text.Json.JsonDocument.Parse(body).RootElement.GetProperty("text").GetString()!);
                return new(HttpStatusCode.OK) { Content = new ByteArrayContent(Voice) };
            case "/api/chat":
                ChatCalls++;
                return await Chat(body, stop);
        }
        return Json("""{"detail":"Not Found"}""", 404);
    }
}

/// <summary>假的麥克風和喇叭；Playing 讓播放停在半路。</summary>
sealed class FakeAudio : IAudio
{
    public Sound Voice = new([.. Enumerable.Range(0, 16000).Select(i => (short)(8000 * Math.Sin(i * .1)))], 16000);
    public string? Broken;
    public bool Recording;
    public int Played;
    public TaskCompletionSource? Opening, Playing;
    public double Level => Recording ? .6 : .4;

    public async Task Start()
    {
        if (Opening is not null) await Opening.Task;
        if (Broken is not null) throw new ApiException(Broken);
        Recording = true;
    }

    public Task<Sound> Stop()
    {
        Recording = false;
        return Task.FromResult(Voice);
    }

    public async Task Play(Sound sound, CancellationToken stop)
    {
        Played++;
        if (Playing is null) return;
        try { await Playing.Task.WaitAsync(stop); } catch (OperationCanceledException) { }
    }
}

sealed class Temp : IDisposable
{
    public string Dir { get; } = Directory.CreateTempSubdirectory("sinco").FullName;
    public string File(string name) => Path.Combine(Dir, name);
    public void Dispose() => Directory.Delete(Dir, true);

    public AppState State(FakeServer server) => new(File("settings.json"), uri => new SincoApi(uri, server));
}
