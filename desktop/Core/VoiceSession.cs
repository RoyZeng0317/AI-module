namespace Sinco.Core;

public enum VoiceStage { Idle, Starting, Recording, Transcribing, Thinking, Preparing, Speaking }

/// <summary>
/// 一輪語音對話：錄音 → 轉成文字 → （使用者確認）→ 問 Sinco → 唸出回答。
/// 對話本身就是 <see cref="ChatSession"/>，所以「對話」頁看得到同樣的內容。
/// </summary>
public sealed class VoiceSession(AppState app, ChatSession chat, IAudio audio)
{
    public const string ListenRoute = "/api/voice/transcribe", SpeakRoute = "/api/voice/speak";
    const int SpeakLimit = 2000; // 後端一次最多唸這麼多字

    int _turn; // 每次開始、取消就加一；晚到的結果若屬於上一輪就丟棄
    CancellationTokenSource _stop = new();

    public VoiceStage Stage { get; private set; }
    public string Error { get; private set; } = "";
    public DateTime Since { get; private set; }
    /// <summary>回答太長，只唸前面一段。</summary>
    public bool Shortened { get; private set; }
    public double Level => audio.Level;
    internal TimeSpan MaxLength { get; init; } = TimeSpan.FromMinutes(1);

    public event Action? Changed;
    /// <summary>聽到的文字，交給使用者確認。</summary>
    public event Action<string>? Heard;

    /// <summary>大按鈕：開始說、說完了、取消、打斷，都是同一顆。</summary>
    public Task Toggle()
    {
        switch (Stage)
        {
            case VoiceStage.Recording: return Finish(_turn);
            case VoiceStage.Thinking: chat.Stop(); return Task.CompletedTask; // 停止的說明會出現在回答的位置
            case VoiceStage.Starting or VoiceStage.Transcribing: Leave(); return Task.CompletedTask;
            default: return Listen();
        }
    }

    static string Explain(Exception e) => e is ApiException ? e.Message : $"音效裝置出了問題，請再試一次（{e.Message}）";

    int Begin(VoiceStage stage)
    {
        _stop.Cancel();
        _stop = new();
        Set(stage);
        return ++_turn;
    }

    void Set(VoiceStage stage, string error = "")
    {
        (Stage, Error, Since) = (stage, error, DateTime.UtcNow);
        Changed?.Invoke();
    }

    /// <summary>放下手上的事：不再聽、不再唸。已經送出的問題會繼續，回答留在對話裡。</summary>
    public void Leave()
    {
        var recording = Stage is VoiceStage.Recording;
        Begin(VoiceStage.Idle);
        if (recording) _ = audio.Stop();
    }

    async Task Listen()
    {
        var turn = Begin(VoiceStage.Starting);
        try
        {
            await audio.Start();
        }
        catch (Exception e)
        {
            if (turn == _turn) Set(VoiceStage.Idle, Explain(e));
            return;
        }
        if (turn != _turn)
        {
            if (Stage is not (VoiceStage.Starting or VoiceStage.Recording)) await audio.Stop(); // 打開麥克風的途中就取消了
            return;
        }
        Set(VoiceStage.Recording);
        try
        {
            await Task.Delay(MaxLength, _stop.Token);
        }
        catch (OperationCanceledException)
        {
            return;
        }
        if (turn == _turn && Stage == VoiceStage.Recording) await Finish(turn);
    }

    async Task Finish(int turn)
    {
        Set(VoiceStage.Transcribing);
        var stop = _stop.Token;
        try
        {
            var sound = await audio.Stop();
            if (turn != _turn) return;
            if (sound.Length < TimeSpan.FromSeconds(.4)) throw new ApiException("太短了。按一下開始，說完再按一下");
            if (sound.Peak < .004) throw new ApiException("沒有收到聲音，請檢查麥克風有沒有靜音，或在系統設定裡選對麥克風");
            var text = await app.Api.Transcribe(sound.ToWav(), stop);
            if (turn != _turn) return;
            if (text.Length == 0) throw new ApiException("沒聽清楚，請靠近一點再說一次，或直接打字");
            Set(VoiceStage.Idle);
            Heard?.Invoke(text);
        }
        catch (Exception e)
        {
            if (turn == _turn) Set(VoiceStage.Idle, Explain(e));
        }
    }

    /// <summary>送出問題，並唸出回答。</summary>
    public Task Send(string text) => Answer(() => chat.Send(text));

    public Task Retry(ChatMessage failed) => Answer(() => chat.Retry(failed));

    async Task Answer(Func<Task<ChatMessage?>> ask)
    {
        if (chat.Thinking) return;
        if (Stage is VoiceStage.Recording) _ = audio.Stop();
        var turn = Begin(VoiceStage.Thinking);
        var reply = await ask();
        if (turn != _turn) return;
        Set(VoiceStage.Idle);
        if (reply is { Sender: Sender.Sinco } && app.Settings.VoiceSpeak && app.HasRoute(SpeakRoute)) await Speak(reply.Text);
    }

    public async Task Speak(string text)
    {
        text = ReplyText.Spoken(text);
        if (text.Length == 0) return;
        var turn = Begin(VoiceStage.Preparing);
        var stop = _stop.Token;
        Shortened = text.Length > SpeakLimit;
        if (Shortened) text = text[..(char.IsHighSurrogate(text[SpeakLimit - 1]) ? SpeakLimit - 1 : SpeakLimit)];
        try
        {
            var sound = Sound.FromWav(await app.Api.Speak(text, stop));
            if (turn != _turn) return;
            Set(VoiceStage.Speaking);
            await audio.Play(sound, stop);
            if (turn == _turn) Set(VoiceStage.Idle);
        }
        catch (Exception e)
        {
            if (turn == _turn) Set(VoiceStage.Idle, Explain(e));
        }
    }
}
