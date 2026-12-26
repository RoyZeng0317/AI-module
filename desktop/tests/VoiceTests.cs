using Avalonia;
using Avalonia.Controls;
using Avalonia.Headless.XUnit;
using Sinco.Core;
using Sinco.Views;

namespace Sinco.Tests;

public class VoiceTests
{
    const string All = """["/api/chat","/api/voice/transcribe","/api/voice/speak"]""";

    static async Task<(VoiceSession Voice, ChatSession Chat, AppState App, List<string> Heard)> Make(Temp temp, FakeServer server, FakeAudio audio, TimeSpan? max = null)
    {
        server.Routes = All;
        var app = temp.State(server);
        await app.Refresh();
        var chat = new ChatSession(app);
        var voice = new VoiceSession(app, chat, audio) { MaxLength = max ?? TimeSpan.FromMinutes(1) };
        var heard = new List<string>();
        voice.Heard += heard.Add;
        return (voice, chat, app, heard);
    }

    static async Task Until(Func<bool> ready)
    {
        for (var i = 0; i < 200 && !ready(); i++) await Task.Delay(10);
        Assert.True(ready());
    }

    [Fact]
    public void WAV存了再讀回來一樣()
    {
        var sound = new Sound([1, -2, 32767, -32768], 24000);
        var back = Sound.FromWav(sound.ToWav());
        Assert.Equal(sound.Samples, back.Samples);
        Assert.Equal(24000, back.Rate);
        var wav = sound.ToWav();
        foreach (var length in new[] { 0, 11, 12, 30, 43 })
            Assert.True(length == 43 || Throws(wav[..length]), $"{length}");
        wav[20] = 3; // 浮點格式
        Assert.True(Throws(wav));
        static bool Throws(byte[] data)
        {
            try { Sound.FromWav(data); return false; } catch (ApiException) { return true; }
        }
    }

    [Fact]
    public async Task 說話_確認_回答_唸出來()
    {
        using var temp = new Temp();
        var (server, audio) = (new FakeServer(), new FakeAudio { Playing = new() });
        var (voice, chat, _, heard) = await Make(temp, server, audio);
        _ = voice.Toggle();
        await Until(() => voice.Stage == VoiceStage.Recording);
        await voice.Toggle();
        Assert.Equal(["今天天氣如何"], heard);
        Assert.Contains("RIFF", System.Text.Encoding.Latin1.GetString(server.Uploads[0]));
        var answer = voice.Send("改過的字");
        await Until(() => voice.Stage == VoiceStage.Speaking);
        Assert.Equal(["改過的字", "收到"], chat.Messages.Select(m => m.Text));
        Assert.Equal(["收到"], server.Spoken);
        _ = voice.Toggle(); // 打斷，直接換我說
        await answer;
        await Until(() => voice.Stage == VoiceStage.Recording);
        voice.Leave();
        Assert.False(audio.Recording);
    }

    [Fact]
    public async Task 出錯都有說明而且能再來一次()
    {
        using var temp = new Temp();
        var (server, audio) = (new FakeServer(), new FakeAudio());
        var (voice, chat, app, heard) = await Make(temp, server, audio);
        async Task<string> Say()
        {
            var listening = voice.Toggle();
            await Until(() => voice.Stage is VoiceStage.Recording || listening.IsCompleted);
            if (voice.Stage == VoiceStage.Recording) await voice.Toggle();
            Assert.Equal(VoiceStage.Idle, voice.Stage);
            return voice.Error;
        }
        audio.Broken = "找不到麥克風";
        Assert.Equal("找不到麥克風", await Say());
        audio.Broken = null;
        var good = audio.Voice;
        audio.Voice = new(new short[1600], 16000);
        Assert.Contains("太短", await Say());
        audio.Voice = new(new short[16000], 16000);
        Assert.Contains("沒有收到聲音", await Say());
        audio.Voice = good;
        server.Heard = "";
        Assert.Contains("沒聽清楚", await Say());
        server.Heard = null;
        Assert.Equal("語音辨識模型尚未訓練", await Say());
        Assert.Empty(heard);
        server.Voice = [1, 2, 3];
        await voice.Send("嗨");
        Assert.Contains("聲音檔", voice.Error);
        Assert.Equal("收到", chat.Messages[^1].Text); // 唸不出來，文字回答還在
        server.Heard = "好";
        Assert.Equal("", await Say());
        app.Settings.VoiceSpeak = false;
        await voice.Send("不要唸");
        Assert.Single(server.Spoken);
    }

    [Fact]
    public async Task 途中取消_時間到_都不會卡住()
    {
        using var temp = new Temp();
        var (server, audio) = (new FakeServer(), new FakeAudio { Opening = new() });
        var (voice, _, _, heard) = await Make(temp, server, audio, TimeSpan.FromMilliseconds(80));
        var opening = voice.Toggle();
        await voice.Toggle(); // 麥克風還沒打開就取消
        audio.Opening.SetResult();
        await opening;
        Assert.False(audio.Recording);
        Assert.Equal(VoiceStage.Idle, voice.Stage);

        server.Hold = new();
        var talk = voice.Toggle(); // 沒按「說完了」，時間到自動結束
        await Until(() => voice.Stage == VoiceStage.Transcribing);
        await voice.Toggle();
        server.Hold.SetResult();
        await talk;
        Assert.Empty(heard);
        Assert.Equal((VoiceStage.Idle, ""), (voice.Stage, voice.Error));

        await voice.Speak(new string('字', 1999) + "😀尾");
        Assert.Equal(1999, server.Spoken[^1].Length); // 不會把表情符號切一半
    }

    [AvaloniaFact]
    public async Task 語音頁面()
    {
        using var temp = new Temp();
        var (server, audio) = (new FakeServer { Routes = All }, new FakeAudio { Playing = new() });
        var w = await ViewTests.Open(temp, server, audio: audio);
        w.Go("Voice");
        await ViewTests.Settle();
        var mic = ViewTests.Find<Button>(w, "Mic");
        Assert.True(mic.IsFocused);
        void Space()
        {
            Avalonia.Headless.HeadlessWindowExtensions.KeyPress(w, Avalonia.Input.Key.Space, default, Avalonia.Input.PhysicalKey.Space, " ");
            Avalonia.Headless.HeadlessWindowExtensions.KeyRelease(w, Avalonia.Input.Key.Space, default, Avalonia.Input.PhysicalKey.Space, " ");
        }
        await ViewTests.Settle(500);
        Space();
        await ViewTests.Settle(500);
        Assert.Contains("我在聽", ViewTests.Texts(w));
        Space();
        await ViewTests.Settle();
        Space(); // 連點的第二下不會變成取消或重錄
        Assert.Equal(VoiceStage.Idle, w.Voice.Stage);
        var draft = ViewTests.Find<TextBox>(w, "Draft");
        Assert.Equal("今天天氣如何", draft.Text);
        async Task Again()
        {
            _ = w.Voice.Toggle();
            await Until(() => w.Voice.Stage == VoiceStage.Recording);
            await w.Voice.Toggle();
            await ViewTests.Settle();
        }
        Assert.Equal("重說一次", mic.Tag);
        await Again(); // 沒改過就重說：換掉
        Assert.Equal("今天天氣如何", draft.Text);
        draft.Text = "改過";
        await Again(); // 改過的不蓋掉
        Assert.Equal("改過\n今天天氣如何", draft.Text);
        draft.Text = "今天天氣如何";
        Avalonia.Headless.HeadlessWindowExtensions.KeyPress(w, Avalonia.Input.Key.Enter, default, Avalonia.Input.PhysicalKey.Enter, null);
        await ViewTests.Settle();
        Assert.Contains("正在說", ViewTests.Texts(w));
        Assert.Contains("你：今天天氣如何", ViewTests.Texts(w));
        w.Go("Chat"); // 離開就安靜，內容留在對話裡
        await ViewTests.Settle();
        Assert.Equal(VoiceStage.Idle, w.Voice.Stage);
        Assert.Contains("收到", ViewTests.Texts(w));
        w.Close();
    }

    [AvaloniaFact]
    public async Task 最小視窗也看得到輸入框()
    {
        using var temp = new Temp();
        var server = new FakeServer { Routes = All, Chat = (_, _) => Task.FromResult(FakeServer.Json("{\"reply\":\"" + new string('長', 1500) + "\"}")), Voice = [1, 2, 3] };
        var w = await ViewTests.Open(temp, server, audio: new FakeAudio());
        (w.Width, w.Height) = (760, 560);
        w.Go("Voice");
        await w.Voice.Send("嗨");
        await ViewTests.Settle();
        ViewTests.Find<TextBox>(w, "Draft").Text = string.Join("\n", Enumerable.Repeat("一行", 8));
        await ViewTests.Settle();
        Assert.Contains("聲音檔", ViewTests.Texts(w));
        foreach (var name in new[] { "Draft", "SendButton", "SpeakSwitch" })
        {
            var c = ViewTests.Find<Control>(w, name);
            Assert.InRange(c.TranslatePoint(new(0, c.Bounds.Height), w)!.Value.Y, 100, 560);
        }
        Assert.True(ViewTests.Find<Control>(w, "Face").Bounds.Height >= 60);
        w.Close();
    }

    [AvaloniaFact]
    public async Task 舊伺服器沒有語音時還能打字()
    {
        using var temp = new Temp();
        var w = await ViewTests.Open(temp, new FakeServer());
        w.Go("Voice");
        await ViewTests.Settle();
        Assert.False(ViewTests.Find<Button>(w, "Mic").IsEnabled);
        Assert.Contains("還是可以打字問", ViewTests.Texts(w));
        await w.Voice.Send("嗨");
        await ViewTests.Settle();
        Assert.Contains("收到", ViewTests.Texts(w));
        w.Close();
    }
}
