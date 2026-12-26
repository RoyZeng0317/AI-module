using Sinco.Core;

namespace Sinco.Tests;

public class CoreTests
{
    [Theory]
    [InlineData("localhost:8080", "http://localhost:8080/")]
    [InlineData(" pi.tail.ts.net/AI-Module/ ", "https://pi.tail.ts.net/AI-Module")]
    [InlineData("http://pi:1?a=b#c", "http://pi:1/")]
    [InlineData("", null)]
    [InlineData("a b", null)]
    [InlineData("ftp://x", null)]
    [InlineData("http://", null)]
    [InlineData("http://x:99999", null)]
    [InlineData("javascript:alert(1)", null)]
    public void 伺服器網址整理(string input, string? expected) => Assert.Equal(expected, SincoApi.ParseServer(input)?.AbsoluteUri);

    [Fact]
    public void 子路徑會保留() =>
        Assert.Equal("https://pi/AI-Module/api/chat", new SincoApi(new("https://pi/AI-Module")).Url("/api/chat").AbsoluteUri);

    [Theory]
    [InlineData("<html>", 200, "不是 Sinco")]
    [InlineData("oops", 502, "502")]
    [InlineData("""{"detail":"請求過於頻繁"}""", 429, "請求過於頻繁")]
    [InlineData("""{"detail":[{"msg":"x"}]}""", 422, "422")]
    [InlineData("""{"detail":"UnpicklingError: long"}""", 500, "執行時出錯")]
    [InlineData("""{"wrong":1}""", 200, "格式")]
    [InlineData("""{"reply":null}""", 200, "格式")]
    [InlineData("[1]", 200, "格式")]
    [InlineData("null", 200, "格式")]
    public async Task 壞掉的回應都變成看得懂的錯誤(string body, int status, string expected)
    {
        var api = new SincoApi(new("http://x"), new FakeServer { Chat = (_, _) => Task.FromResult(FakeServer.Json(body, status)) });
        var e = await Assert.ThrowsAsync<ApiException>(() => api.Chat("hi", null, "auto", "sinco", default));
        Assert.Contains(expected, e.Message);
    }

    [Fact]
    public void 指令候選()
    {
        var c = new CommandCatalog(["clear", "memory", "model"], new() { ["model"] = ["auto", "code"], ["memory"] = ["list"] }, ["auto"], []);
        Assert.Equal(["/memory ", "/model "], ChatSession.Suggest(c, "/m"));
        Assert.Equal(["/model auto", "/model code"], ChatSession.Suggest(c, "/model "));
        Assert.Empty(ChatSession.Suggest(c, "/model auto"));
        Assert.Empty(ChatSession.Suggest(c, "你好 /m"));
        Assert.Empty(ChatSession.Suggest(c, "/沒有 "));
    }

    [Fact]
    public void 程式碼區塊()
    {
        Assert.False(Assert.Single(ReplyText.Split("你好")).IsCode);
        Assert.True(Assert.Single(ReplyText.Split("def f():\n  pass")).IsCode);
        Assert.Equal([false, true, false], ReplyText.Split("先看：\n```python\nx = 1\n```\n完成").Select(p => p.IsCode));
        Assert.Equal("沒關", Assert.Single(ReplyText.Split("```py\n沒關")).Text);
        Assert.Equal("", Assert.Single(ReplyText.Split("")).Text);
    }

    [Fact]
    public async Task 解鎖依伺服器路由()
    {
        using var temp = new Temp();
        var server = new FakeServer { Routes = null };
        var app = temp.State(server);
        await app.Refresh();
        Assert.Equal(LinkState.Online, app.Link);
        Assert.True(app.HasRoute("/api/chat"));
        Assert.False(app.HasRoute("/api/voice/transcribe"));
        server.Down = true;
        await app.Refresh();
        Assert.Equal(LinkState.Offline, app.Link);
        Assert.False(app.HasRoute("/api/chat"));
    }

    [Fact]
    public async Task 連線失敗不會蓋掉原本的伺服器()
    {
        using var temp = new Temp();
        var app = new AppState(temp.File("settings.json"), uri => new SincoApi(uri, new FakeServer { Down = uri.Host == "bad" }));
        await Assert.ThrowsAsync<ApiException>(() => app.Connect("bad:1"));
        Assert.Equal("localhost", app.Api.BaseUri.Host);
        await app.Connect("pc:9");
        Assert.Equal("http://pc:9", temp.State(new FakeServer()).Settings.Server);
    }

    [Theory]
    [InlineData("{壞掉")]
    [InlineData("null")]
    [InlineData("[]")]
    [InlineData("""{"Server":null,"Accent":null,"ProjectDir":null,"Mode":null,"Persona":null}""")]
    [InlineData("""{"Server":"!!!","Accent":"沒有這個"}""")]
    public void 設定檔壞掉也能啟動(string content)
    {
        using var temp = new Temp();
        File.WriteAllText(temp.File("settings.json"), content);
        var app = temp.State(new FakeServer());
        Assert.NotNull(app.Settings.Mode);
        Assert.NotNull(app.Settings.Persona);
        Assert.NotNull(Accent.Get(app.Settings.Accent));
    }

    [Fact]
    public async Task 晚到的回覆不會跑進別的對話()
    {
        using var temp = new Temp();
        var gate = new TaskCompletionSource<HttpResponseMessage>();
        var app = temp.State(new FakeServer { Chat = (_, _) => gate.Task });
        var chat = new ChatSession(app);
        var sending = chat.Send("慢問題");
        Assert.True(chat.Thinking);
        await chat.Open(new Conversation("old", "舊對話", null));
        gate.SetResult(FakeServer.Json("""{"reply":"晚到"}"""));
        await sending;
        Assert.Equal(["舊問題", "舊答案"], chat.Messages.Select(m => m.Text));
        Assert.False(chat.Thinking);
    }

    [Fact]
    public async Task 停止與重試()
    {
        using var temp = new Temp();
        var server = new FakeServer { Chat = async (_, stop) => { await Task.Delay(-1, stop); return null!; } };
        var chat = new ChatSession(temp.State(server));
        var sending = chat.Send("嗨");
        while (server.ChatCalls == 0) await Task.Delay(5);
        await chat.Send("思考中送出的會被忽略");
        chat.Stop();
        await sending;
        Assert.Equal(["嗨", "已停止等待，不過伺服器可能還是會把這題算完"], chat.Messages.Select(m => m.Text));
        server.Chat = (_, _) => Task.FromResult(FakeServer.Json("""{"reply":"ok"}"""));
        await chat.Retry(chat.Messages[^1]);
        Assert.Equal(["嗨", "ok"], chat.Messages.Select(m => m.Text));
        Assert.Contains("**你：** 嗨", chat.Markdown);
    }

    [Fact]
    public async Task 讀取舊對話時先送出訊息就不會被蓋掉()
    {
        using var temp = new Temp();
        var server = new FakeServer();
        var chat = new ChatSession(temp.State(server));
        server.Hold = new();
        var opening = chat.Open(new Conversation("old", "舊對話"));
        await chat.Send("新問題");
        server.Hold.SetResult();
        await opening;
        Assert.Equal(["新問題", "收到"], chat.Messages.Select(m => m.Text));
        // 讀到一半又點回目前的對話：留在目前的對話
        server.Hold = new();
        opening = chat.Open(new Conversation("old", "舊對話"));
        await chat.Open(new Conversation("c1", "新問題"));
        server.Hold.SetResult();
        await opening;
        Assert.Equal("c1", chat.ConversationId);
    }

    [Fact]
    public async Task 重試較早的問題時會再列出問題()
    {
        using var temp = new Temp();
        var server = new FakeServer { Chat = (_, _) => Task.FromResult(FakeServer.Json("{}", 500)) };
        var chat = new ChatSession(temp.State(server));
        await chat.Send("甲");
        var failed = chat.Messages[^1];
        server.Chat = (_, _) => Task.FromResult(FakeServer.Json("""{"reply":"ok"}"""));
        await chat.Send("乙");
        await chat.Retry(failed);
        Assert.Equal(["甲", "乙", "ok", "甲", "ok"], chat.Messages.Select(m => m.Text));
    }

    [Fact]
    public async Task 清除對話會連伺服器一起清()
    {
        using var temp = new Temp();
        var server = new FakeServer { ClearStatus = 500 };
        var chat = new ChatSession(temp.State(server));
        await chat.Send("嗨");
        await chat.Send("/clear");
        Assert.Equal(3, chat.Messages.Count); // 失敗就保留內容並說明
        Assert.Contains("沒有清除成功", chat.Messages[^1].Text);
        server.ClearStatus = 200;
        await chat.Send("/clear");
        Assert.Equal(1, server.Cleared);
        Assert.Empty(chat.Messages);
        Assert.Equal("c1", chat.ConversationId); // 仍是同一段對話
        server.Hold = new();
        var clearing = chat.Send("/clear");
        await chat.Send("清到一半送出"); // 清完之前不接受新訊息
        server.Hold.SetResult();
        await clearing;
        Assert.Equal(1, server.ChatCalls);
        Assert.False(chat.Thinking);
        server.ClearStatus = 404;
        await chat.Send("/clear");
        Assert.Null(chat.ConversationId); // 已在別處刪除，下一句會另開對話
    }

    [Fact]
    public async Task 停止指令沒反應時會結束操作程式()
    {
        using var temp = new Temp();
        Project(temp, "import time; time.sleep(60)");
        var control = new ScreenControl { StopGrace = TimeSpan.FromMilliseconds(200) };
        var run = control.Run(temp.Dir, "x", false, _ => { });
        await Task.Delay(300);
        control.Stop();
        await run.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.False(control.Running);
    }

    [Fact]
    public async Task 辨識結果裡的壞資料會略過()
    {
        var server = new FakeServer { Detections = """{"detections":[null,{"label":"x","confidence":1,"box":[1]},{"label":"cat","confidence":1,"box":[1,2,3,4]}],"width":9,"height":9}""" };
        Assert.Equal("cat", Assert.Single((await new SincoApi(new("http://x"), server).Detect([1])).Detections).Label);
    }

    [Theory]
    [InlineData("""{"event":"step","index":2,"text":"點擊","state":"done","note":"好"}""", "step")]
    [InlineData("""{"event":"confirm","id":1,"message":"要嗎？"}""", "confirm")]
    [InlineData("""{"event":5}""", null)]
    [InlineData("[]", null)]
    [InlineData("Loading model…", null)]
    [InlineData("", null)]
    [InlineData("""{"event":"plan","steps":"不是陣列"}""", "plan")]
    [InlineData("""{"event":"step","index":"x"}""", "step")]
    public void 電腦操作事件(string line, string? kind) => Assert.Equal(kind, ScreenControl.Parse(line)?.Event);

    [Fact]
    public async Task 電腦操作會等同意並轉達結果()
    {
        using var temp = new Temp();
        Project(temp, """
            import json, sys
            say = lambda **k: print(json.dumps(k, ensure_ascii=False), flush=True)
            print("雜訊")
            say(event="plan", steps=[sys.argv[-1]])
            say(event="confirm", id=1, message="要刪除嗎？")
            allow = json.loads(sys.stdin.readline())["allow"]
            say(event="confirm_result", id=1, allowed=allow)
            say(event="done", ok=allow, message="報告")
            """);
        Assert.True(ScreenControl.Available(temp.Dir));
        var control = new ScreenControl();
        var events = new List<ControlEvent>();
        await control.Run(temp.Dir, "-- 打開 \"記事本\"", true, e =>
        {
            events.Add(e);
            if (e.Event == "confirm") control.Answer(e.Id, false);
        });
        Assert.Equal(["plan", "confirm", "confirm_result", "done"], events.Select(e => e.Event));
        Assert.Equal(["-- 打開 \"記事本\""], events[0].Steps!);
        Assert.False(events[^1].Ok);
        Assert.False(control.Running);
    }

    [Fact]
    public async Task 電腦操作中途當掉會說明原因()
    {
        using var temp = new Temp();
        Project(temp, "raise SystemExit('缺少 mss 套件')");
        var events = new List<ControlEvent>();
        await new ScreenControl().Run(temp.Dir, "x", false, events.Add);
        Assert.Contains("缺少 mss 套件", Assert.Single(events).Text);
    }

    [Fact]
    public async Task 後端啟動失敗會說明原因()
    {
        using var temp = new Temp();
        Project(temp, "");
        File.WriteAllText(temp.File("web/backend/app.py"), "raise RuntimeError('缺少 fastapi')");
        var e = await Assert.ThrowsAsync<ApiException>(() => new LocalServer().Start(temp.Dir, new SincoApi(new("http://localhost:1"))));
        Assert.Contains("缺少 fastapi", e.Message);
        await Assert.ThrowsAsync<ApiException>(() => new LocalServer().Start(temp.Dir, new SincoApi(new("http://pi:1"))));
        await Assert.ThrowsAsync<ApiException>(() => new LocalServer().Start("", new SincoApi(new("http://localhost:1"))));
    }

    [Fact]
    public async Task 啟動後端並且只關掉自己開的()
    {
        using var temp = new Temp();
        Project(temp, "");
        File.WriteAllText(temp.File("web/backend/app.py"), """
            import os, http.server
            class H(http.server.BaseHTTPRequestHandler):
                def do_GET(self):
                    self.send_response(200); self.end_headers(); self.wfile.write(b'{"status":"ok"}')
                def log_message(self, *a): pass
            http.server.HTTPServer(("localhost", int(os.environ["PORT"])), H).serve_forever()
            """);
        var api = new SincoApi(new("http://localhost:18765"));
        var server = new LocalServer();
        await server.Start(temp.Dir, api);
        Assert.True(server.Running);
        server.Stop();
        Assert.False(server.Running);
        await Task.Delay(300);
        await Assert.ThrowsAsync<ApiException>(api.CheckHealth);
    }

    static void Project(Temp temp, string control)
    {
        Directory.CreateDirectory(temp.File("web/backend"));
        Directory.CreateDirectory(temp.File("lib"));
        File.WriteAllText(temp.File("web/backend/app.py"), "");
        File.WriteAllText(temp.File("lib/screen_control.py"), control);
    }
}
