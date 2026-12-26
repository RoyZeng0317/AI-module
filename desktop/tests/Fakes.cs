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
    public string Title = "舊對話";
    public bool Down;
    public int ChatCalls;
    public int Cleared, ClearStatus = 200;
    public TaskCompletionSource? Hold; // 讓讀取舊對話停在半路

    public static HttpResponseMessage Json(string body, int status = 200) =>
        new((HttpStatusCode)status) { Content = new StringContent(body, Encoding.UTF8, "application/json") };

    protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken stop)
    {
        if (Down) throw new HttpRequestException("down");
        var body = request.Content is null ? "" : await request.Content.ReadAsStringAsync(stop);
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
            case "/api/chat":
                ChatCalls++;
                return await Chat(body, stop);
        }
        return Json("""{"detail":"Not Found"}""", 404);
    }
}

sealed class Temp : IDisposable
{
    public string Dir { get; } = Directory.CreateTempSubdirectory("sinco").FullName;
    public string File(string name) => Path.Combine(Dir, name);
    public void Dispose() => Directory.Delete(Dir, true);

    public AppState State(FakeServer server) => new(File("settings.json"), uri => new SincoApi(uri, server));
}
