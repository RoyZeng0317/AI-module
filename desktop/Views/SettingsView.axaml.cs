using Avalonia;
using Avalonia.Automation;
using Avalonia.Controls;
using Avalonia.Controls.Shapes;
using Avalonia.Input;
using Avalonia.Interactivity;
using Avalonia.Layout;
using Avalonia.Media;
using Avalonia.Platform.Storage;
using Sinco.Core;

namespace Sinco.Views;

public partial class SettingsView : UserControl
{
    readonly MainWindow _main;
    AppState State => _main.State;

    public SettingsView() : this(new MainWindow()) { }

    public SettingsView(MainWindow main)
    {
        _main = main;
        InitializeComponent();
        Server.Text = State.Settings.Server;
        Server.KeyDown += (_, e) => { if (e.Key == Key.Enter) Connect(); };
        Password.KeyDown += (_, e) => { if (e.Key == Key.Enter) Login(); };
        Calm.IsChecked = State.Settings.ReduceMotion;
        Calm.IsCheckedChanged += (_, _) => State.Update(s => s.ReduceMotion = Calm.IsChecked == true);
        foreach (var accent in Accent.All)
        {
            var button = Ui.Button("soft", null, null, () =>
            {
                App.SetAccent(accent.Name);
                State.Update(s => s.Accent = accent.Name);
            });
            button.Tag = accent.Name;
            AutomationProperties.SetName(button, accent.Name);
            button.Content = new StackPanel
            {
                Orientation = Orientation.Horizontal, Spacing = 10,
                Children =
                {
                    new Ellipse { Width = 26, Height = 26, Fill = new LinearGradientBrush { StartPoint = RelativePoint.TopLeft, EndPoint = RelativePoint.BottomRight, GradientStops = { new(accent.Color, 0), new(accent.Partner, 1) } } },
                    new TextBlock { Text = accent.Name, VerticalAlignment = VerticalAlignment.Center },
                },
            };
            Accents.Children.Add(button);
        }
        AttachedToVisualTree += (_, _) => { State.Changed += Show; Show(); };
        DetachedFromVisualTree += (_, _) => State.Changed -= Show;
    }

    void Show()
    {
        var who = State.Account;
        AccountBox.IsVisible = who is not null || State.Link == LinkState.SignedOut;
        LoginBox.IsVisible = who is null;
        SignedInBox.IsVisible = who is not null;
        Who.Text = who is null ? "" : who.Admin ? $"{who.Name}（管理員）" : $"{who.Name}（一般使用者，只能用公開的功能）";
        Project.Text = LocalServer.IsProject(State.Settings.ProjectDir) ? State.Settings.ProjectDir : "尚未選擇";
        StopServer.IsVisible = State.Server.Running;
        LogText.Text = State.Server.Log;
        LogBox.IsVisible = LogText.Text.Length > 0;
        foreach (var button in Accents.Children.OfType<Button>()) button.On((string)button.Tag! == State.Settings.Accent);
        var names = State.Commands.ArgSuggestions.GetValueOrDefault("character", []).Prepend("sinco").ToArray();
        PersonaBox.IsVisible = names.Length > 1;
        if (!Personas.Children.OfType<Button>().Select(b => (string)b.Tag!).SequenceEqual(names))
        {
            Personas.Children.Clear();
            foreach (var name in names)
            {
                var button = Ui.Button("soft", name, null, () => State.Update(s => s.Persona = name));
                button.Tag = name;
                Personas.Children.Add(button);
            }
        }
        foreach (var button in Personas.Children.OfType<Button>()) button.On((string)button.Tag! == State.Settings.Persona);
    }

    void OnConnect(object? sender, RoutedEventArgs e) => Connect();

    async void Connect()
    {
        if (!ConnectButton.IsEnabled) return;
        ConnectButton.IsEnabled = ConnectError.IsVisible = false;
        try
        {
            await State.Connect(Server.Text ?? "");
            Server.Text = State.Settings.Server;
            _main.Say(State.Link == LinkState.SignedOut ? "連上了，請登入" : "連上了");
        }
        catch (ApiException e)
        {
            ConnectError.Text = e.Message;
            ConnectError.IsVisible = true;
        }
        ConnectButton.IsEnabled = true;
    }

    void OnLogin(object? sender, RoutedEventArgs e) => Login();

    async void Login()
    {
        if (!LoginButton.IsEnabled) return;
        LoginButton.IsEnabled = LoginError.IsVisible = false;
        try
        {
            await State.Login(User.Text ?? "", Password.Text ?? "");
            Password.Text = "";
            _main.Say("登入了");
        }
        catch (ApiException e)
        {
            LoginError.Text = e.Message;
            LoginError.IsVisible = true;
        }
        LoginButton.IsEnabled = true;
    }

    async void OnLogout(object? sender, RoutedEventArgs e) => await State.Logout();

    async void OnFolder(object? sender, RoutedEventArgs e)
    {
        var folders = await TopLevel.GetTopLevel(this)!.StorageProvider.OpenFolderPickerAsync(new FolderPickerOpenOptions { Title = "選擇 AI-module 資料夾" });
        if (folders.Count == 0) return;
        var path = folders[0].TryGetLocalPath() ?? "";
        if (LocalServer.IsProject(path)) State.Update(s => s.ProjectDir = path);
        else _main.Say("這個資料夾裡沒有 web/backend/app.py，不是 AI-module 專案");
    }

    async void OnStopServer(object? sender, RoutedEventArgs e)
    {
        State.Server.Stop();
        await State.Refresh();
    }
}
