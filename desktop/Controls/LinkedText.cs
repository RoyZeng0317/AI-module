using Avalonia;
using Avalonia.Automation;
using Avalonia.Controls;
using Avalonia.Controls.Documents;
using Avalonia.Input;
using Avalonia.Media;
using Sinco.Core;
using Sinco.Views;

namespace Sinco.Controls;

/// <summary>可以選取的文字，裡面的連結點一下就用瀏覽器打開；右鍵（或選單鍵）可以複製網址。</summary>
public sealed class LinkedText : SelectableTextBlock
{
    protected override Type StyleKeyOverride => typeof(SelectableTextBlock);

    static readonly Cursor Hand = new(StandardCursorType.Hand);

    string _message = "";
    List<TextPiece> _pieces = [];
    Uri? _pressed;
    bool _complete;

    /// <summary>測試時換掉，才不會真的打開瀏覽器。</summary>
    internal static Func<Visual, Uri, Task<bool>> Open { get; set; } =
        (from, url) => TopLevel.GetTopLevel(from)?.Launcher.LaunchUriAsync(url) ?? Task.FromResult(false);

    public string Message
    {
        get => _message;
        set
        {
            if (_message == value) return;
            _message = value;
            _pieces = ReplyText.Links(value);
            AutomationProperties.SetName(this, string.Concat(_pieces.Select(p => p.Text)));
            ShowAll();
        }
    }

    /// <summary>逐字出現的途中，先當作普通文字。</summary>
    public void Preview(string text)
    {
        _complete = false;
        Inlines = null;
        Text = text;
    }

    public void ShowAll()
    {
        _complete = true;
        var links = _pieces.Where(p => p.Url is not null).DistinctBy(p => p.Url).ToArray();
        if (links.Length == 0)
        {
            Inlines = null;
            Text = _message;
            ClearValue(ContextFlyoutProperty); // 用原本的「複製」選單
            AutomationProperties.SetHelpText(this, "");
            return;
        }
        var inlines = new InlineCollection();
        foreach (var piece in _pieces)
        {
            var run = new Run(piece.Text);
            if (piece.Url is not null)
            {
                run.TextDecorations = Avalonia.Media.TextDecorations.Underline;
                run.Bind(TextElement.ForegroundProperty, this.GetResourceObservable("Accent"));
            }
            inlines.Add(run);
        }
        Inlines = inlines;
        var menu = new MenuFlyout();
        foreach (var link in links)
        {
            var name = link.Text.Length > 40 ? link.Text[..(char.IsHighSurrogate(link.Text[39]) ? 39 : 40)] + "…" : link.Text;
            var open = new MenuItem { Header = new TextBlock { Text = "打開 " + name } };
            open.Click += (_, _) => Follow(link.Url!);
            var copy = new MenuItem { Header = new TextBlock { Text = "複製網址 " + name } };
            copy.Click += (_, _) => CopyUrl(link.Url!, "已複製網址");
            menu.Items.Add(open);
            menu.Items.Add(copy);
        }
        var selection = new MenuItem { Header = "複製選取的文字" };
        selection.Click += (_, _) => Copy();
        menu.Items.Add(selection);
        menu.Opening += (_, _) => selection.IsVisible = SelectionStart != SelectionEnd;
        ContextFlyout = menu;
        AutomationProperties.SetHelpText(this, $"有 {links.Length} 個連結，按 Enter 打開");
    }

    Uri? LinkAt(Point point)
    {
        if (!_complete || _pieces.Count == 0) return null;
        var hit = TextLayout.HitTestPoint(point - new Point(Padding.Left, Padding.Top));
        if (!hit.IsInside) return null;
        var at = hit.CharacterHit.FirstCharacterIndex; // TextPosition 在字的右半邊會指到下一個字
        foreach (var piece in _pieces)
        {
            if (at < piece.Text.Length) return piece.Url;
            at -= piece.Text.Length;
        }
        return null;
    }

    protected override void OnPointerMoved(PointerEventArgs e)
    {
        base.OnPointerMoved(e);
        var url = LinkAt(e.GetPosition(this));
        if (url is null) ClearValue(CursorProperty);
        else Cursor = Hand;
        ToolTip.SetTip(this, url?.OriginalString);
    }

    protected override void OnPointerPressed(PointerPressedEventArgs e)
    {
        _pressed = e.GetCurrentPoint(this).Properties.IsLeftButtonPressed ? LinkAt(e.GetPosition(this)) : null;
        base.OnPointerPressed(e);
    }

    protected override void OnPointerReleased(PointerReleasedEventArgs e)
    {
        base.OnPointerReleased(e);
        // 拖曳是在選取文字，不是要打開
        if (_pressed is { } url && SelectionStart == SelectionEnd && LinkAt(e.GetPosition(this)) == url) Follow(url);
        _pressed = null;
    }

    protected override void OnKeyDown(KeyEventArgs e)
    {
        base.OnKeyDown(e);
        if (e.Handled || e.Key != Key.Enter || !_complete) return;
        var links = _pieces.Where(p => p.Url is not null).Select(p => p.Url!).Distinct().ToArray();
        if (links.Length == 0) return;
        e.Handled = true;
        if (links.Length == 1) Follow(links[0]);
        else ContextFlyout?.ShowAt(this);
    }

    async void Follow(Uri url)
    {
        try
        {
            if (await Open(this, url)) return;
        }
        catch (Exception)
        {
            // 下面改成複製網址
        }
        CopyUrl(url, "瀏覽器打不開，已改成複製網址");
    }

    async void CopyUrl(Uri url, string done)
    {
        var main = TopLevel.GetTopLevel(this) as MainWindow;
        try
        {
            await Ui.Copy(this, url.OriginalString);
            main?.Say(done);
        }
        catch (Exception)
        {
            main?.Say("剪貼簿正被其他程式使用，請再按一次");
        }
    }
}
