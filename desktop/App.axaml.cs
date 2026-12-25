using Avalonia;
using Avalonia.Controls.ApplicationLifetimes;
using Avalonia.Markup.Xaml;
using Avalonia.Media;
using Sinco.Core;
using Sinco.Views;

namespace Sinco;

public sealed record Accent(string Name, Color Color, Color Partner)
{
    public static readonly Accent[] All =
    [
        new("薄荷", Color.Parse("#9FDDB4"), Color.Parse("#F3BE73")),
        new("琥珀", Color.Parse("#F3BE73"), Color.Parse("#F08A6B")),
        new("海藍", Color.Parse("#84C9F2"), Color.Parse("#9FDDB4")),
        new("珊瑚", Color.Parse("#F79A86"), Color.Parse("#F6CF7F")),
    ];

    public static Accent Get(string name) => All.FirstOrDefault(a => a.Name == name) ?? All[0];
}

public partial class App : Application
{
    public override void Initialize() => AvaloniaXamlLoader.Load(this);

    public override void OnFrameworkInitializationCompleted()
    {
        if (ApplicationLifetime is IClassicDesktopStyleApplicationLifetime desktop)
        {
            var state = new AppState();
            SetAccent(state.Settings.Accent);
            var window = new MainWindow(state);
            desktop.MainWindow = window;
            // 最後一道防線：沒預料到的錯誤寫進紀錄檔並告訴使用者，不讓整個視窗消失
            Avalonia.Threading.Dispatcher.UIThread.UnhandledException += (_, e) =>
            {
                e.Handled = true;
                state.LogError(e.Exception);
                window.Say("發生沒預料到的錯誤，已寫進 " + state.ErrorLogPath);
            };
        }
        base.OnFrameworkInitializationCompleted();
    }

    public static Color Mix(Color a, Color b, double t) => Color.FromRgb(
        (byte)(a.R + (b.R - a.R) * t), (byte)(a.G + (b.G - a.G) * t), (byte)(a.B + (b.B - a.B) * t));

    public static void SetAccent(string name)
    {
        var accent = Accent.Get(name);
        var r = Current!.Resources;
        r["Accent"] = new SolidColorBrush(accent.Color);
        r["AccentPartner"] = new SolidColorBrush(accent.Partner);
        r["AccentSoft"] = new SolidColorBrush(accent.Color, .17);
        r["AccentGlow"] = new BoxShadows(new BoxShadow { Blur = 26, OffsetY = 8, Color = new Color(80, accent.Color.R, accent.Color.G, accent.Color.B) });
        r["Gel"] = Gradient(Mix(accent.Color, Colors.White, .2), Mix(accent.Color, accent.Partner, .5));
        r["GelHover"] = Gradient(Mix(accent.Color, Colors.White, .4), Mix(accent.Color, accent.Partner, .35));
        // FluentTheme 的滑桿、開關、輸入框、選取色都跟著同一個顏色走
        foreach (var key in new[] { "SystemAccentColor", "SystemAccentColorLight1", "SystemAccentColorLight2", "SystemAccentColorLight3", "SystemAccentColorDark1", "SystemAccentColorDark2", "SystemAccentColorDark3" })
            r[key] = accent.Color;
    }

    static LinearGradientBrush Gradient(Color from, Color to) => new()
    {
        StartPoint = RelativePoint.TopLeft,
        EndPoint = RelativePoint.BottomRight,
        GradientStops = { new(from, 0), new(to, 1) },
    };
}
