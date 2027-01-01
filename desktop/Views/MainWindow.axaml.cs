using Avalonia;
using Avalonia.Animation;
using Avalonia.Animation.Easings;
using Avalonia.Automation;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Interactivity;
using Avalonia.Media;
using Avalonia.Media.Transformation;
using Avalonia.Threading;
using Sinco.Controls;
using Sinco.Core;

namespace Sinco.Views;

public partial class MainWindow : Window
{
    readonly (string Page, string Title, string Icon)[] _nav =
    [
        ("Home", "首頁", "IconHome"),
        ("Chat", "對話", "IconChat"),
        ("Voice", "語音對話", "IconVoice"),
        ("Vision", "影像辨識", "IconVision"),
        ("Control", "電腦操作", "IconControl"),
        ("Settings", "設定", "IconSettings"),
    ];
    readonly Dictionary<string, Control> _pages = [];
    readonly DispatcherTimer _refresh = new() { Interval = TimeSpan.FromSeconds(30) };
    readonly DispatcherTimer _toast = new() { Interval = TimeSpan.FromSeconds(4) };

    public MainWindow() : this(new AppState()) { } // 給 XAML 預覽器用

    public MainWindow(AppState state, IAudio? audio = null)
    {
        State = state;
        _server = state.Api;
        Chat = new ChatSession(state);
        Voice = new VoiceSession(state, Chat, audio ?? new OpenAlAudio());
        InitializeComponent();
        foreach (var (page, title, icon) in _nav)
        {
            var button = Ui.Button("nav", title, icon, () => Go(page));
            button.Tag = page;
            Nav.Children.Add(button);
        }
        State.Changed += OnState;
        Chat.Changed += OnState;
        _refresh.Tick += (_, _) => _ = State.Refresh();
        _toast.Tick += (_, _) => { Toast.IsVisible = false; _toast.Stop(); };
        SizeChanged += (_, e) => Compact(e.NewSize.Width < 980);
        Opened += async (_, _) =>
        {
            _refresh.Start();
            await State.Refresh();
        };
        Closing += (_, _) =>
        {
            Voice.Leave();
            Control.Abandon();
            State.Server.Stop();
        };
        Go("Home");
        OnState();
    }

    public AppState State { get; }
    public ChatSession Chat { get; }
    public VoiceSession Voice { get; }
    public ScreenControl Control { get; } = new();
    public string Page { get; private set; } = "";

    bool Calm => State.Settings.ReduceMotion;

    public Control Go(string page)
    {
        if (!_pages.TryGetValue(page, out var view))
            // 頁面只建立一次，輸入到一半的字和結果才會留著
            _pages[page] = view = page switch
            {
                "Chat" => new ChatView(this),
                "Voice" => new VoiceView(this),
                "Vision" => new VisionView(this),
                "Control" => new ControlView(this),
                "Settings" => new SettingsView(this),
                _ => new HomeView(this),
            };
        if (Page == page) return view;
        Page = page;
        var index = Array.FindIndex(_nav, n => n.Page == page);
        foreach (var button in Nav.Children.OfType<Button>()) button.On((string)button.Tag! == page);
        Marker.RenderTransform = TransformOperations.Parse($"translateY({index * 54}px)");
        Host.Content = view;
        return view;
    }

    void Compact(bool compact)
    {
        Rail.Width = compact ? 58 : 226;
        Brand.IsVisible = LinkText.IsVisible = !compact;
        foreach (var button in Nav.Children.OfType<Button>())
        {
            ((StackPanel)button.Content!).Children[1].IsVisible = !compact;
            ToolTip.SetTip(button, compact ? AutomationProperties.GetName(button) : null);
        }
    }

    SincoApi _server;
    string? _who;

    void OnState()
    {
        var who = State.Account?.Name ?? _who; // 登入過期時先留著，同一個人登入後可以接著聊
        var moved = _server != State.Api || _who is not null && who != _who;
        (_server, _who) = (State.Api, who); // 先記下來：Chat.New() 會再觸發這個函式
        if (moved) Chat.New(); // 對話屬於原本那台伺服器上的那個人
        Classes.Set("calm", Calm);
        Marker.Transitions = Calm ? null : [new TransformOperationsTransition { Property = RenderTransformProperty, Duration = TimeSpan.FromMilliseconds(420), Easing = new BackEaseOut() }];
        Host.PageTransition = Calm ? null : new CrossFade(TimeSpan.FromMilliseconds(170));
        var (text, brush) = State.Link switch
        {
            LinkState.Online => ("已連線", "Accent"),
            LinkState.Connecting => ("連線中", "AccentPartner"),
            LinkState.SignedOut => ("還沒登入", "AccentPartner"),
            _ => ("離線，點此重試", "Danger"),
        };
        LinkText.Text = text;
        AutomationProperties.SetName(LinkButton, "連線狀態：" + text);
        LinkDot[!Avalonia.Controls.Shapes.Shape.FillProperty] = new Avalonia.Markup.Xaml.MarkupExtensions.DynamicResourceExtension(brush);
        Logo.Mood = Chat.Thinking ? OrbMood.Thinking : State.Link == LinkState.Offline ? OrbMood.Asleep : OrbMood.Idle;
    }

    void OnLinkClick(object? sender, RoutedEventArgs e)
    {
        if (State.Link == LinkState.SignedOut) Go("Settings");
        else _ = State.Refresh();
    }

    public void Say(string text)
    {
        ToastText.Text = text;
        Toast.IsVisible = true;
        _toast.Stop();
        _toast.Start();
    }

    /// <summary>首頁的功能方塊：能用就開，不能用就說明原因。</summary>
    public void Open(Feature feature)
    {
        if (feature.Unlocked(State)) Go(feature.Page!);
        else Say(feature.LockReason(State));
    }

    protected override void OnKeyDown(KeyEventArgs e)
    {
        base.OnKeyDown(e);
        if (e.Handled || !(e.KeyModifiers.HasFlag(KeyModifiers.Control) || e.KeyModifiers.HasFlag(KeyModifiers.Meta))) return;
        if (e.Key is >= Key.D1 and <= Key.D6) Go(_nav[e.Key - Key.D1].Page);
        else if (e.Key == Key.N)
        {
            Go("Chat");
            Chat.New();
        }
        else if (e.Key == Key.V && _pages.GetValueOrDefault(Page) is VisionView vision) vision.Paste();
        else return;
        e.Handled = true;
    }
}
