using Avalonia.Automation;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Interactivity;
using Avalonia.Threading;
using Sinco.Controls;
using Sinco.Core;

namespace Sinco.Views;

public partial class VoiceView : UserControl
{
    readonly MainWindow _main;
    readonly VoiceSession _voice;
    readonly DispatcherTimer _tick = new() { Interval = TimeSpan.FromMilliseconds(33) };

    public VoiceView() : this(new MainWindow()) { }

    public VoiceView(MainWindow main)
    {
        _main = main;
        _voice = main.Voice;
        InitializeComponent();
        SpeakSwitch.IsChecked = main.State.Settings.VoiceSpeak;
        AutoSwitch.IsChecked = main.State.Settings.VoiceAutoSend;
        SpeakSwitch.IsCheckedChanged += (_, _) =>
        {
            main.State.Update(s => s.VoiceSpeak = SpeakSwitch.IsChecked == true);
            if (SpeakSwitch.IsChecked != true && _voice.Stage is VoiceStage.Preparing or VoiceStage.Speaking) _voice.Leave();
        };
        AutoSwitch.IsCheckedChanged += (_, _) => main.State.Update(s => s.VoiceAutoSend = AutoSwitch.IsChecked == true);
        Draft.TextChanged += (_, _) => Show();
        // Enter 要在 TextBox 換行之前攔下來
        Draft.AddHandler(KeyDownEvent, (_, e) =>
        {
            if (e.Key != Key.Enter || e.KeyModifiers.HasFlag(KeyModifiers.Shift)) return;
            e.Handled = true;
            Submit();
        }, RoutingStrategies.Tunnel);
        SizeChanged += (_, e) => ReplyScroll.MaxHeight = Math.Clamp((e.NewSize.Height - 420) * .35, 56, 150); // 小視窗要留位置給按鈕
        _voice.Heard += OnHeard;
        _voice.Changed += Show;
        main.Chat.Changed += Show;
        main.Chat.Messages.CollectionChanged += (_, _) => Show();
        main.State.Changed += Show;
        _tick.Tick += (_, _) => Tick();
        AttachedToVisualTree += (_, _) =>
        {
            Show();
            Dispatcher.UIThread.Post(() => Mic.Focus()); // 空白鍵或 Enter 就能開始說
        };
        DetachedFromVisualTree += (_, _) => _voice.Leave(); // 離開這一頁就不再聽、不再唸
        Show();
    }

    ChatMessage? _last;
    string _heard = "";

    /// 聽到的字還沒被改過：再說一次就是要重來，不是接下去。
    bool Untouched => _heard.Length > 0 && Draft.Text == _heard;

    void Show()
    {
        var messages = _main.Chat.Messages;
        var asked = messages.LastOrDefault(m => m.Sender == Sender.User);
        _last = messages.LastOrDefault() is { Sender: not Sender.User } m ? m : null;
        var ready = _main.State.HasRoute(VoiceSession.ListenRoute);
        var stage = _main.Chat.Thinking && _voice.Stage == VoiceStage.Idle ? VoiceStage.Thinking : _voice.Stage;

        Face.Mood = _main.State.Link == LinkState.Offline ? OrbMood.Asleep : stage switch
        {
            VoiceStage.Recording => OrbMood.Listening,
            VoiceStage.Speaking => OrbMood.Speaking,
            VoiceStage.Idle => OrbMood.Idle,
            _ => OrbMood.Thinking,
        };
        // 錄音秒數每秒都在變，螢幕報讀不用跟著唸（麥克風也會收到）
        AutomationProperties.SetLiveSetting(Status, stage is VoiceStage.Recording ? AutomationLiveSetting.Off : AutomationLiveSetting.Polite);
        ShowStatus(stage, ready);
        var error = !ready ? Feature.All.First(f => f.Page == "Voice").LockReason(_main.State) + "。還是可以打字問。" : _voice.Error;
        Problem.Text = error;
        Problem.IsVisible = error.Length > 0;

        Answer.IsVisible = _last is not null && stage is VoiceStage.Idle or VoiceStage.Preparing or VoiceStage.Speaking;
        Question.Text = asked is null ? "" : "你：" + asked.Text;
        Question.IsVisible = asked is not null && _last is { Sender: Sender.Sinco or Sender.Error };
        Reply.Message = _last?.Text ?? "";
        Again.Content = _last?.Retry is null ? "再唸一次" : "再試一次";
        Again.IsVisible = _last is { Retry: not null } || _last is { Sender: Sender.Sinco } && _main.State.HasRoute(VoiceSession.SpeakRoute);

        var (text, icon) = stage switch
        {
            VoiceStage.Recording => ("說完了", "IconCheck"),
            VoiceStage.Idle => (Untouched ? "重說一次" : "開始說話", "IconMic"),
            VoiceStage.Preparing or VoiceStage.Speaking => ("打斷，換我說", "IconMic"),
            _ => ("取消", "IconClose"),
        };
        if ((string?)Mic.Tag != text)
        {
            Mic.Tag = text;
            Mic.Content = Ui.Label(text, icon);
            AutomationProperties.SetName(Mic, text);
        }
        Mic.IsEnabled = ready || stage is not VoiceStage.Idle;
        SendButton.IsEnabled = !Busy && stage is not VoiceStage.Thinking && !string.IsNullOrWhiteSpace(Draft.Text);
        _tick.IsEnabled = stage is VoiceStage.Recording or VoiceStage.Speaking;
        if (!_tick.IsEnabled) Face.Level = 0;
    }

    void ShowStatus(VoiceStage stage, bool ready) => Status.Text = stage switch
    {
        VoiceStage.Starting => "正在打開麥克風…",
        VoiceStage.Recording => $"我在聽　{DateTime.UtcNow - _voice.Since:m\\:ss}",
        VoiceStage.Transcribing => "正在聽懂你說的話…",
        VoiceStage.Thinking => "想一想…",
        VoiceStage.Preparing => "準備開口…",
        VoiceStage.Speaking => _voice.Shortened ? "正在說（太長了，只唸前面一段）" : "正在說",
        _ when _voice.Error.Length == 0 && Untouched => "這樣對嗎？可以改完再送出",
        _ when !string.IsNullOrWhiteSpace(Draft.Text) => "寫好就送出",
        _ => ready ? "想聊什麼？" : "現在還不能用說的",
    };

    void Tick()
    {
        Face.Level = _voice.Level;
        ShowStatus(_voice.Stage, true);
    }

    void OnHeard(string text)
    {
        // 自己打的或改過的字不蓋掉，接在後面
        var before = Untouched ? "" : Draft.Text?.TrimEnd() ?? "";
        _heard = before.Length == 0 ? text : "";
        Draft.Text = before.Length == 0 ? text : before + "\n" + text;
        if (_main.State.Settings.VoiceAutoSend)
        {
            Submit();
            return;
        }
        Draft.CaretIndex = Draft.Text.Length;
        Draft.Focus();
    }

    void OnMic(object? sender, RoutedEventArgs e)
    {
        if (DateTime.UtcNow - _voice.Since < TimeSpan.FromSeconds(.4)) return; // 按鈕剛換成別的意思，連點的第二下不算
        if (_voice.Stage == VoiceStage.Idle && _main.Chat.Thinking) _main.Chat.Stop(); // 在「對話」頁問的還沒答完
        else _ = _voice.Toggle();
    }

    void OnSend(object? sender, RoutedEventArgs e) => Submit();

    /// 正在聽的時候先不送，不然剛說的話會不見。
    bool Busy => _voice.Stage is VoiceStage.Starting or VoiceStage.Recording or VoiceStage.Transcribing;

    void Submit()
    {
        var text = Draft.Text ?? "";
        if (string.IsNullOrWhiteSpace(text) || _main.Chat.Thinking || Busy) return;
        Draft.Text = "";
        _ = _voice.Send(text);
        Mic.Focus();
    }

    void OnAgain(object? sender, RoutedEventArgs e)
    {
        if (_last is { Retry: not null } failed) _ = _voice.Retry(failed);
        else if (_last is not null) _ = _voice.Speak(_last.Text);
    }

    void OnChat(object? sender, RoutedEventArgs e) => _main.Go("Chat");
}
