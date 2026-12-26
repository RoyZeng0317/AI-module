using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Interactivity;
using Avalonia.Layout;
using Avalonia.Markup.Xaml.MarkupExtensions;
using Avalonia.Media;
using Sinco.Core;

namespace Sinco.Views;

public partial class ControlView : UserControl
{
    readonly MainWindow _main;
    readonly Dictionary<int, (PathIcon Icon, TextBlock Text)> _steps = [];
    readonly Dictionary<int, StackPanel> _questions = [];

    public ControlView() : this(new MainWindow()) { }

    public ControlView(MainWindow main)
    {
        _main = main;
        InitializeComponent();
        Preview.IsChecked = main.State.Settings.ControlPreview;
        Preview.IsCheckedChanged += (_, _) => main.State.Update(s => s.ControlPreview = Preview.IsChecked == true);
        Task.KeyDown += (_, e) => { if (e.Key == Key.Enter) Run(); };
        AttachedToVisualTree += (_, _) => { main.State.Changed += Show; Show(); };
        DetachedFromVisualTree += (_, _) => main.State.Changed -= Show;
    }

    void Show()
    {
        var ready = ScreenControl.Available(_main.State.Settings.ProjectDir);
        Form.IsVisible = ready;
        Locked.IsVisible = !ready;
        LockedText.Text = LocalServer.IsProject(_main.State.Settings.ProjectDir)
            ? "專案資料夾裡還沒有電腦操作的程式。把 AI-module 更新到最新版之後，這裡就會自動解鎖。"
            : "請先選擇這台電腦上的 AI-module 專案資料夾。";
        var running = _main.Control.Running;
        Start.IsEnabled = Task.IsEnabled = Preview.IsEnabled = !running;
        StopButton.IsVisible = running;
    }

    void OnSettings(object? sender, RoutedEventArgs e) => _main.Go("Settings");
    void OnStop(object? sender, RoutedEventArgs e) => _main.Control.Stop();
    void OnStart(object? sender, RoutedEventArgs e) => Run();

    internal async void Run()
    {
        var task = Task.Text?.Trim() ?? "";
        if (task.Length == 0 || _main.Control.Running) return;
        Log.Children.Clear();
        _steps.Clear();
        _questions.Clear();
        // 不縮小的話，它會把這個視窗裡剛打的字當成畫面上的目標
        var before = _main.WindowState;
        _main.WindowState = WindowState.Minimized;
        try
        {
            var run = _main.Control.Run(_main.State.Settings.ProjectDir, task, Preview.IsChecked == true, OnEvent);
            Show();
            await run;
        }
        catch (ApiException e)
        {
            AddResult(e.Message, false);
        }
        finally
        {
            foreach (var actions in _questions.Values) actions.IsVisible = false;
            _main.WindowState = before;
            _main.Activate();
            Show();
        }
    }

    void OnEvent(ControlEvent e)
    {
        switch (e.Event)
        {
            case "plan":
                for (var i = 0; i < e.Steps?.Length; i++) Step(i + 1, e.Steps[i], "");
                break;
            case "step":
                Step(e.Index, e.Text, e.State);
                break;
            case "confirm":
                Ask(e);
                break;
            case "confirm_result" when _questions.Remove(e.Id, out var actions):
                actions.Children.Clear();
                actions.Children.Add(Ui.Text(e.Allowed ? "已允許" : "已拒絕", "dim"));
                // 也可能是在畫面上方的狀態列按了允許，一樣要讓開
                if (e.Allowed) _main.WindowState = WindowState.Minimized;
                break;
            case "warning":
                Log.Children.Add(Ui.Text(e.Text, "error").Rise());
                break;
            case "done" or "error":
                AddResult(e.Text, e.Event == "done" && e.Ok);
                break;
        }
    }

    void Step(int index, string text, string state)
    {
        if (!_steps.TryGetValue(index, out var row))
        {
            row = (Ui.Icon("IconChevron", 18), Ui.Text(text));
            _steps[index] = row;
            Log.Children.Add(new StackPanel { Orientation = Orientation.Horizontal, Spacing = 10, Children = { row.Icon, row.Text } }.Rise());
        }
        if (text.Length > 0) row.Text.Text = text;
        row.Icon.Data = Ui.Icon(state switch { "done" => "IconCheck", "start" => "IconPlay", _ => "IconChevron" }).Data;
        row.Icon[!ForegroundProperty] = new DynamicResourceExtension(state == "" ? "Dim" : "Accent");
    }

    void Ask(ControlEvent e)
    {
        var actions = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 10 };
        void Answer(bool allow)
        {
            actions.IsEnabled = false;
            // 繼續操作前先讓開，不然它看到的是這個視窗
            if (allow) _main.WindowState = WindowState.Minimized;
            _main.Control.Answer(e.Id, allow);
        }
        actions.Children.Add(Ui.Button("soft", "允許", "IconCheck", () => Answer(true)));
        actions.Children.Add(Ui.Button("soft", "拒絕", "IconClose", () => Answer(false)));
        _questions[e.Id] = actions;
        var card = new Border { Classes = { "panel" }, Child = new StackPanel { Spacing = 12, Children = { Ui.Text(e.Text, "h3"), actions } } };
        Log.Children.Add(card.Rise());
        // 需要你決定，把視窗叫回來
        if (_main.WindowState == WindowState.Minimized) _main.WindowState = WindowState.Normal;
        _main.Activate();
    }

    void AddResult(string text, bool ok)
    {
        var card = new Border
        {
            Classes = { "panel" },
            Child = new StackPanel { Spacing = 6, Children = { Ui.Text(ok ? "完成" : "沒有完成", "h3"), new SelectableTextBlock { Text = text, TextWrapping = TextWrapping.Wrap } } },
            [!Border.BorderBrushProperty] = new DynamicResourceExtension(ok ? "Accent" : "Danger"),
        };
        Log.Children.Add(card.Rise());
    }
}
