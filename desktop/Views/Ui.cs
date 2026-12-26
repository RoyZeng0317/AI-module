using Avalonia;
using Avalonia.Automation;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Layout;
using Avalonia.Media;

namespace Sinco.Views;

/// <summary>在程式裡組畫面時共用的小工具。</summary>
static class Ui
{
    public static PathIcon Icon(string key, double size = 20) =>
        new() { Data = (Geometry)Application.Current!.FindResource(key)!, Width = size, Height = size };

    public static TextBlock Text(string text, string classes = "", TextWrapping wrap = TextWrapping.Wrap)
    {
        var block = new TextBlock { Text = text, TextWrapping = wrap };
        block.Classes.AddRange(classes.Split(' ', StringSplitOptions.RemoveEmptyEntries));
        return block;
    }

    public static StackPanel Label(string? text, string? icon)
    {
        var content = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 9 };
        if (icon is not null) content.Children.Add(Icon(icon, text is null ? 20 : 18));
        if (text is not null) content.Children.Add(new TextBlock { Text = text, VerticalAlignment = VerticalAlignment.Center });
        return content;
    }

    public static Button Button(string classes, string? text, string? icon, Action click, string? name = null)
    {
        var button = new Button { Content = Label(text, icon) };
        button.Classes.AddRange(classes.Split(' '));
        button.Click += (_, _) => click();
        if ((name ?? text) is { } label) AutomationProperties.SetName(button, label);
        if (name is not null) ToolTip.SetTip(button, name);
        return button;
    }

    public static void On(this Button button, bool on) => button.Classes.Set("on", on);

    public static T Rise<T>(this T control) where T : Control
    {
        control.Classes.Add("rise");
        return control;
    }

    public static async Task Copy(this Control control, string text)
    {
        if (TopLevel.GetTopLevel(control)?.Clipboard is { } clipboard)
            await Avalonia.Input.Platform.ClipboardExtensions.SetTextAsync(clipboard, text);
    }
}
