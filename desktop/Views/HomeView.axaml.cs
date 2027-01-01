using Avalonia;
using Avalonia.Animation;
using Avalonia.Animation.Easings;
using Avalonia.Automation;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Interactivity;
using Avalonia.Layout;
using Avalonia.Media;
using Sinco.Controls;
using Sinco.Core;

namespace Sinco.Views;

public partial class HomeView : UserControl
{
    readonly MainWindow _main;
    readonly List<(Feature Feature, GlowTile Tile, PathIcon Icon, PathIcon Corner, TextBlock Title, TextBlock Note)> _tiles = [];
    readonly (StackPanel Row, TextBlock Label, TextBlock Value, ProgressBar Bar)[] _meters;
    bool _starting;

    public HomeView() : this(new MainWindow()) { }

    public HomeView(MainWindow main)
    {
        _main = main;
        InitializeComponent();
        foreach (var feature in Feature.All) AddTile(feature);
        _meters = [Meter(), Meter()];
        Ask.KeyDown += (_, e) =>
        {
            if (e.Key != Key.Enter) return;
            e.Handled = true;
            Submit();
        };
        SizeChanged += (_, e) =>
        {
            Tiles.Columns = e.NewSize.Width < 860 ? 2 : 4;
            Big.IsVisible = e.NewSize.Width > 780;
        };
        AttachedToVisualTree += (_, _) => { main.State.Changed += Show; Show(); };
        DetachedFromVisualTree += (_, _) => main.State.Changed -= Show;
    }

    void AddTile(Feature f)
    {
        var icon = Ui.Icon(f.Icon, 36);
        var corner = Ui.Icon("IconLock", 18);
        corner.HorizontalAlignment = HorizontalAlignment.Right;
        corner.VerticalAlignment = VerticalAlignment.Top;
        icon.HorizontalAlignment = HorizontalAlignment.Left;
        var title = Ui.Text(f.Title, "h3");
        var note = Ui.Text("", "dim");
        var body = new Grid { RowDefinitions = new("Auto,*,Auto"), Margin = new Thickness(20), MinHeight = 128 };
        var text = new StackPanel { Spacing = 3, Children = { title, note } };
        Grid.SetRow(text, 2);
        body.Children.AddRange([icon, corner, text]);
        var tile = new GlowTile { Content = body };
        tile.Click += (_, _) => _main.Open(f);
        Tiles.Children.Add(tile.Rise());
        _tiles.Add((f, tile, icon, corner, title, note));
    }

    (StackPanel, TextBlock, TextBlock, ProgressBar) Meter()
    {
        var label = Ui.Text("");
        var value = Ui.Text("", "dim");
        Grid.SetColumn(value, 1);
        var bar = new ProgressBar
        {
            Maximum = 1, Height = 10, MinHeight = 10, CornerRadius = new(5),
            [!ProgressBar.ForegroundProperty] = Resource("Accent"),
            [!ProgressBar.BackgroundProperty] = Resource("Raised"),
            Transitions = [new DoubleTransition { Property = ProgressBar.ValueProperty, Duration = TimeSpan.FromMilliseconds(800), Easing = new CubicEaseOut() }],
        };
        var row = new StackPanel { Spacing = 7, Children = { new Grid { ColumnDefinitions = new("*,Auto"), Children = { label, value } }, bar } };
        Meters.Children.Add(row);
        return (row, label, value, bar);
    }

    static Avalonia.Markup.Xaml.MarkupExtensions.DynamicResourceExtension Resource(string key) => new(key);

    void Show()
    {
        var app = _main.State;
        var online = app.Link == LinkState.Online;
        var hour = DateTime.Now.Hour;
        var hello = hour < 5 ? "還沒睡？" : hour < 11 ? "早安" : hour < 18 ? "午安" : "晚安";
        var canStart = LocalServer.IsProject(app.Settings.ProjectDir) && app.Api.BaseUri.IsLoopback;
        Greeting.Text = online ? $"{hello}，想做什麼？" : _starting ? "正在叫醒 Sinco…" : app.Link == LinkState.Connecting ? "正在連線…" : app.Link == LinkState.SignedOut ? "請先登入" : "Sinco 還在睡";
        Hint.Text = online ? "可以直接問，或從下面挑一個功能"
            : _starting ? "第一次載入模型可能要一兩分鐘"
            : app.Link == LinkState.Connecting ? app.Settings.Server
            : app.Link == LinkState.SignedOut ? "用管理員帳號登入，就能使用全部功能"
            : canStart ? "按一下，就會在這台電腦上啟動" : app.LinkError;
        AskBox.IsVisible = online;
        OfflineActions.IsVisible = app.Link == LinkState.Offline || _starting;
        SignIn.IsVisible = app.Link == LinkState.SignedOut && !_starting;
        StartButton.IsVisible = canStart;
        StartButton.IsEnabled = !_starting;
        Big.Mood = online ? OrbMood.Idle : _starting || app.Link == LinkState.Connecting ? OrbMood.Thinking : OrbMood.Asleep;

        foreach (var (f, tile, icon, corner, title, note) in _tiles)
        {
            var open = f.Unlocked(app);
            var color = open ? Color.Parse(f.Color) : Color.Parse("#9DB2A7");
            tile.Tint = open ? color : Color.Parse("#4B5C55");
            icon.Foreground = corner.Foreground = new SolidColorBrush(color);
            corner.Data = Ui.Icon(open ? "IconOpen" : "IconLock").Data;
            title.Opacity = open ? 1 : .75;
            note.Text = open || !online && !f.LocalOnly ? f.Subtitle : "尚未開放";
            AutomationProperties.SetName(tile, $"{f.Title}，{(open ? f.Subtitle : "鎖定中")}");
        }

        Status.IsVisible = online;
        var (usage, gpu) = (app.Usage, app.Gpu);
        Set(0, usage is not null, "對話額度", usage is null ? "" : app.Account?.Admin == true ? "管理員無上限" : $"還能聊 {Math.Max(0, usage.CharLimit - usage.CharsUsed):N0} 字（每 {usage.WindowHours} 小時）", usage?.Ratio ?? 0);
        if (gpu is { Available: true, UsedMemoryMb: { } used, TotalMemoryMb: > 0 and var total })
            Set(1, true, gpu.Name ?? "GPU", $"{used / 1024:0.0} / {total / 1024:0.0} GB{(gpu.TemperatureC is { } t ? $"　{t:0}°C" : "")}", used / total);
        else Set(1, gpu is not null, "運算裝置", "目前用 CPU", 0);
        _meters[1].Bar.IsVisible = gpu is { Available: true };

        Notices.Children.Clear();
        ReadAll.IsVisible = app.Account?.Admin == true && app.Notices.Any(n => !n.Read);
        if (app.Notices.Length == 0) Notices.Children.Add(Ui.Text("目前沒有通知", "dim"));
        foreach (var n in app.Notices.Take(4))
            Notices.Children.Add(new StackPanel { Children = { Ui.Text(n.Read ? n.Message : "● " + n.Message), Ui.Text(ReplyText.Ago(n.CreatedAt), "dim") } });
    }

    void Set(int i, bool visible, string label, string value, double ratio)
    {
        var m = _meters[i];
        m.Row.IsVisible = visible;
        (m.Label.Text, m.Value.Text, m.Bar.Value) = (label, value, ratio);
        AutomationProperties.SetName(m.Bar, $"{label}：{value}");
    }

    void OnAsk(object? sender, RoutedEventArgs e) => Submit();

    void Submit()
    {
        if (string.IsNullOrWhiteSpace(Ask.Text)) return;
        var text = Ask.Text;
        if (_main.Chat.Thinking)
        {
            _main.Say("Sinco 還在回答上一題，請先等一下");
            return;
        }
        Ask.Text = "";
        // 從首頁問的是新問題，不接在上一段對話後面
        if (!text.StartsWith('/')) _main.Chat.New();
        _main.Go("Chat");
        _ = _main.Chat.Send(text);
    }

    async void OnStart(object? sender, RoutedEventArgs e)
    {
        _starting = true;
        Show();
        try
        {
            await _main.State.Server.Start(_main.State.Settings.ProjectDir, _main.State.Api);
        }
        catch (ApiException ex)
        {
            _main.Say(ex.Message);
        }
        _starting = false;
        await _main.State.Refresh();
        Show();
    }

    void OnSettings(object? sender, RoutedEventArgs e) => _main.Go("Settings");
    void OnReadAll(object? sender, RoutedEventArgs e) => _ = _main.State.MarkNoticesRead();
}
