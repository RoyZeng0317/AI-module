using System.Collections.Specialized;
using System.Globalization;
using Avalonia;
using Avalonia.Automation;
using Avalonia.Controls;
using Avalonia.Controls.Primitives;
using Avalonia.Input;
using Avalonia.Interactivity;
using Avalonia.Layout;
using Avalonia.Media;
using Avalonia.Platform.Storage;
using Avalonia.Threading;
using Sinco.Controls;
using Sinco.Core;

namespace Sinco.Views;

public partial class ChatView : UserControl
{
    readonly MainWindow _main;
    readonly ChatSession _chat;
    readonly Control _thinking;
    Conversation[] _conversations = [];
    int _listRequest;

    public ChatView() : this(new MainWindow()) { }

    public ChatView(MainWindow main)
    {
        _main = main;
        _chat = main.Chat;
        InitializeComponent();
        _thinking = new StackPanel
        {
            Orientation = Orientation.Horizontal, Spacing = 6,
            Children = { new Orb { Width = 78, Height = 78, Mood = OrbMood.Thinking }, new TextBlock { Text = "正在想…", Classes = { "dim" }, VerticalAlignment = VerticalAlignment.Center } },
        }.Rise();
        foreach (var s in new[] { "你可以做什麼？", "用 Python 寫一個倒數計時器", "台北今天天氣如何？" })
            Starters.Children.Add(Ui.Button("soft", s, null, () => _ = _chat.Send(s)));

        // Enter 要在 TextBox 換行之前攔下來
        Input.AddHandler(KeyDownEvent, OnInputKey, RoutingStrategies.Tunnel);
        Input.TextChanged += (_, _) => ShowSuggestions();
        Suggest.Tapped += (_, _) => Accept();
        Model.Click += (_, _) => ShowModels();

        _chat.Messages.CollectionChanged += OnMessages;
        _chat.Changed += Show;
        _chat.ListChanged += () => _ = LoadList();
        _main.State.Changed += OnState;
        SizeChanged += (_, e) => Side.IsVisible = e.NewSize.Width > 600;
        AttachedToVisualTree += (_, _) =>
        {
            _ = LoadList();
            Dispatcher.UIThread.Post(() => Input.Focus());
        };
        foreach (var m in _chat.Messages) Messages.Children.Add(Bubble(m, false));
        Show();
    }

    LinkState _seen = LinkState.Connecting;
    SincoApi? _server;

    void OnState()
    {
        if (_server != _main.State.Api)
        {
            if (_server is not null)
            {
                _conversations = []; // 換了一台伺服器，舊清單不能再點
                ShowList();
            }
            (_server, _seen) = (_main.State.Api, LinkState.Connecting);
        }
        if (_main.State.Link == LinkState.Online && _seen != LinkState.Online) _ = LoadList();
        _seen = _main.State.Link;
        Show();
    }

    void Show()
    {
        TitleText.Text = _chat.Title;
        var persona = _main.State.Settings.Persona;
        PersonaText.Text = $"和 {(persona == "sinco" ? "Sinco" : persona)} 對話";
        Model.Content = _main.State.Settings.Mode;
        AutomationProperties.SetName(Model, "選擇模型，目前是 " + _main.State.Settings.Mode);
        Empty.IsVisible = _chat.Messages.Count == 0 && !_chat.Thinking;
        Export.IsVisible = _chat.Messages.Any(m => m.Sender is Sender.User or Sender.Sinco);
        if (_chat.Thinking && !Messages.Children.Contains(_thinking))
        {
            Messages.Children.Add(_thinking);
            ToEnd();
        }
        else if (!_chat.Thinking) Messages.Children.Remove(_thinking);
        SendButton.Content = Ui.Icon(_chat.Thinking ? "IconStop" : "IconSend");
        AutomationProperties.SetName(SendButton, _chat.Thinking ? "停止" : "送出");
        ShowActive();
    }

    void OnMessages(object? sender, NotifyCollectionChangedEventArgs e)
    {
        switch (e.Action)
        {
            case NotifyCollectionChangedAction.Add:
                Messages.Children.Remove(_thinking);
                Messages.Children.Insert(e.NewStartingIndex, Bubble((ChatMessage)e.NewItems![0]!, true));
                ToEnd();
                break;
            case NotifyCollectionChangedAction.Remove:
                Messages.Children.RemoveAt(e.OldStartingIndex);
                break;
            default:
                Messages.Children.Clear();
                break;
        }
        Show();
    }

    void ToEnd() => Dispatcher.UIThread.Post(Scroll.ScrollToEnd, DispatcherPriority.Background);

    Control Bubble(ChatMessage m, bool animate)
    {
        if (m.Sender == Sender.Notice)
        {
            var note = Ui.Text(m.Text, "dim");
            note.TextAlignment = TextAlignment.Center;
            return note.Rise();
        }
        var user = m.Sender == Sender.User;
        var content = new StackPanel { Spacing = 8 };
        foreach (var part in user ? [new ReplyPart(m.Text, false)] : ReplyText.Split(m.Text))
            content.Children.Add(part.IsCode ? Code(part.Text) : Prose(part.Text, animate && m.Sender == Sender.Sinco));
        if (m.Retry is not null)
        {
            var retry = Ui.Button("soft", "再試一次", "IconRefresh", () => _ = _chat.Retry(m));
            retry.HorizontalAlignment = HorizontalAlignment.Left;
            content.Children.Add(retry);
        }
        if (m.Trace.Length > 0)
        {
            var trace = Ui.Text(m.Trace, "dim");
            trace.IsVisible = false;
            Button? toggle = null;
            toggle = Ui.Button("link", "怎麼得到這個回答", "IconChevron", () =>
            {
                trace.IsVisible = !trace.IsVisible;
                ((StackPanel)toggle!.Content!).Children[0].RenderTransform = trace.IsVisible ? new RotateTransform(90) : null;
            });
            content.Children.AddRange([toggle, trace]);
        }
        var bubble = new Border
        {
            Child = content,
            Padding = new(18, 13),
            MaxWidth = 700,
            CornerRadius = user ? new(20, 20, 6, 20) : new(20, 20, 20, 6),
            HorizontalAlignment = user ? HorizontalAlignment.Right : HorizontalAlignment.Left,
            BorderThickness = new(user ? 0 : 1),
        };
        bubble.Bind(Border.BackgroundProperty, this.GetResourceObservable(user ? "Accent" : m.Sender == Sender.Error ? "DangerFill" : "Surface"));
        bubble.Bind(Border.BorderBrushProperty, this.GetResourceObservable(m.Sender == Sender.Error ? "Danger" : "Line"));
        if (user) bubble.Bind(TextBlock.ForegroundProperty, this.GetResourceObservable("OnAccent"));
        var copy = Ui.Button("round small", null, "IconCopy", () => Copy(user ? m.Text : ReplyText.Plain(m.Text), "已複製這則訊息"), "複製");
        copy.VerticalAlignment = VerticalAlignment.Bottom;
        copy.Opacity = 0;
        var row = new Grid
        {
            ColumnDefinitions = new(user ? "*,Auto,Auto" : "Auto,Auto,*"),
            ColumnSpacing = 6,
            Background = Brushes.Transparent,
            Children = { bubble, copy },
        };
        Grid.SetColumn(bubble, user ? 2 : 0);
        Grid.SetColumn(copy, 1);
        // 滑過或用鍵盤移到時才出現，畫面不會塞滿按鈕
        void Reveal() => copy.Opacity = row.IsPointerOver || copy.IsFocused ? 1 : 0;
        row.PointerEntered += (_, _) => Reveal();
        row.PointerExited += (_, _) => Reveal();
        copy.GotFocus += (_, _) => Reveal();
        copy.LostFocus += (_, _) => Reveal();
        return animate ? row.Rise() : row;
    }

    async void Copy(string text, string done)
    {
        try
        {
            await this.Copy(text);
            _main.Say(done);
        }
        catch (Exception)
        {
            _main.Say("剪貼簿正被其他程式使用，請再按一次");
        }
    }

    /// <summary>剛收到的回覆逐字出現；點一下就直接顯示全文。</summary>
    Control Prose(string text, bool type)
    {
        var block = new LinkedText { Message = text, TextWrapping = TextWrapping.Wrap, LineHeight = 24, FontSize = 15.5 };
        if (!type || _main.State.Settings.ReduceMotion) return block;
        text = string.Concat(ReplyText.Links(text).Select(p => p.Text));
        // 用字素切，表情符號才不會被切成亂碼
        var ends = StringInfo.ParseCombiningCharacters(text);
        var step = Math.Max(1, ends.Length / 110);
        var shown = 0;
        block.Preview("");
        var timer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(20) };
        void Finish()
        {
            if (!timer.IsEnabled) return;
            timer.Stop();
            block.ShowAll();
        }
        timer.Tick += (_, _) =>
        {
            shown += step;
            if (shown >= ends.Length) Finish();
            else block.Preview(text[..ends[shown]]);
            if (Scroll.Offset.Y > Scroll.Extent.Height - Scroll.Viewport.Height - 90) Scroll.ScrollToEnd();
        };
        block.Tapped += (_, _) => Finish();
        block.DetachedFromVisualTree += (_, _) => Finish(); // 切到別頁再回來時直接是全文
        timer.Start();
        return block;
    }

    Control Code(string code)
    {
        var text = new SelectableTextBlock { Text = code, Margin = new(16, 0, 16, 16), LineHeight = 21, FontSize = 13.5 };
        text.Bind(TextBlock.FontFamilyProperty, this.GetResourceObservable("Mono"));
        var copy = Ui.Button("round small", null, "IconCopy", () => Copy(code, "已複製程式碼"), "複製程式碼");
        Grid.SetColumn(copy, 1);
        var label = Ui.Text("程式碼", "dim");
        label.VerticalAlignment = VerticalAlignment.Center;
        var box = new Border
        {
            CornerRadius = new(14), BorderThickness = new(1), MinWidth = 320,
            Child = new StackPanel
            {
                Children =
                {
                    new Grid { ColumnDefinitions = new("*,Auto"), Margin = new(16, 6, 8, 6), Children = { label, copy } },
                    new ScrollViewer { HorizontalScrollBarVisibility = ScrollBarVisibility.Auto, VerticalScrollBarVisibility = ScrollBarVisibility.Disabled, Content = text },
                },
            },
        };
        box.Bind(Border.BackgroundProperty, this.GetResourceObservable("Bg"));
        box.Bind(Border.BorderBrushProperty, this.GetResourceObservable("Line"));
        return box;
    }

    // ── 輸入與指令候選 ────────────────────────────────────

    bool _picking; // 使用者用上下鍵選過候選

    void OnInputKey(object? sender, KeyEventArgs e)
    {
        if (SuggestBox.IsVisible)
        {
            switch (e.Key)
            {
                case Key.Down or Key.Up:
                    var n = Suggest.ItemCount;
                    Suggest.SelectedIndex = (Suggest.SelectedIndex + (e.Key == Key.Down ? 1 : n - 1)) % n;
                    Suggest.ScrollIntoView(Suggest.SelectedIndex);
                    _picking = true;
                    e.Handled = true;
                    return;
                case Key.Tab:
                // 指令打完、還沒選引數時，Enter 直接送出，不替使用者挑第一個
                case Key.Enter when Suggest.SelectedItem is string pick && pick.TrimEnd() != Input.Text
                    && (_picking || Input.Text?.EndsWith(' ') != true):
                    Accept();
                    e.Handled = true;
                    return;
                case Key.Escape:
                    SuggestBox.IsVisible = false;
                    e.Handled = true;
                    return;
            }
        }
        // 輸入法選字時的 Enter 會是 ImeProcessed，不會誤送出
        if (e.Key != Key.Enter || e.KeyModifiers.HasFlag(KeyModifiers.Shift)) return;
        e.Handled = true;
        if (!_chat.Thinking) Submit();
    }

    void ShowSuggestions()
    {
        var options = ChatSession.Suggest(_main.State.Commands, Input.Text ?? "");
        Suggest.ItemsSource = options;
        _picking = false;
        Suggest.SelectedIndex = options.Length > 0 ? 0 : -1;
        SuggestBox.IsVisible = options.Length > 0;
    }

    void Accept()
    {
        if (Suggest.SelectedItem is not string choice) return;
        Input.Text = choice;
        Input.CaretIndex = choice.Length;
        Input.Focus();
    }

    void OnSend(object? sender, RoutedEventArgs e)
    {
        if (_chat.Thinking) _chat.Stop();
        else Submit();
    }

    void Submit()
    {
        var text = Input.Text ?? "";
        if (string.IsNullOrWhiteSpace(text)) return;
        Input.Text = "";
        _ = _chat.Send(text);
    }

    void ShowModels()
    {
        var app = _main.State;
        var flyout = new MenuFlyout { Placement = PlacementMode.TopEdgeAlignedLeft };
        foreach (var mode in app.Commands.ModelModes)
        {
            var item = new MenuItem { Header = app.Commands.ModelLabels.GetValueOrDefault(mode, mode), Icon = mode == app.Settings.Mode ? Ui.Icon("IconCheck", 16) : null };
            item.Click += (_, _) => app.Update(s => s.Mode = mode);
            flyout.Items.Add(item);
        }
        flyout.ShowAt(Model);
    }

    // ── 對話清單 ──────────────────────────────────────────

    async Task LoadList()
    {
        var request = ++_listRequest;
        try
        {
            var items = await _main.State.Api.Conversations();
            if (request != _listRequest) return;
            _conversations = items;
            ShowList();
        }
        catch (ApiException)
        {
            // 左下角已經顯示離線狀態，這裡保留原本的清單
        }
    }

    void ShowList()
    {
        List.Children.Clear();
        if (_conversations.Length == 0) List.Children.Add(Ui.Text("聊過的對話會出現在這裡", "dim"));
        foreach (var c in _conversations)
        {
            var text = new StackPanel
            {
                VerticalAlignment = VerticalAlignment.Center,
                Children = { new TextBlock { Text = c.Title, TextTrimming = TextTrimming.CharacterEllipsis, MaxWidth = 180, HorizontalAlignment = HorizontalAlignment.Left }, new TextBlock { Text = ReplyText.Ago(c.UpdatedAt), FontSize = 12, FontWeight = FontWeight.Normal, Opacity = .8 } },
            };
            var button = new Button { Content = text, Tag = c.Id, Classes = { "nav" }, Height = 54 };
            AutomationProperties.SetName(button, c.Title);
            ToolTip.SetTip(button, c.Title);
            button.Click += async (_, _) => await Try(() => _chat.Open(c));
            var rename = new MenuItem { Header = "重新命名", Icon = Ui.Icon("IconRename", 16) };
            rename.Click += (_, _) => Rename(c, button);
            var delete = new MenuItem { Header = "刪除", Icon = Ui.Icon("IconDelete", 16) };
            delete.Click += (_, _) => ConfirmDelete(c, button);
            button.ContextMenu = new ContextMenu { Items = { rename, delete } };
            var more = Ui.Button("round small", "⋯", null, () => button.ContextMenu.Open(button), "更多");
            more.HorizontalAlignment = HorizontalAlignment.Right;
            more.Margin = new(0, 0, 6, 0);
            List.Children.Add(new Panel { Children = { button, more } });
        }
        ShowActive();
    }

    void ShowActive()
    {
        foreach (var panel in List.Children.OfType<Panel>())
        {
            var button = (Button)panel.Children[0];
            var active = (string?)button.Tag == _chat.ConversationId && _chat.ConversationId is not null;
            button.On(active);
            button.Background = active && this.TryFindResource("AccentSoft", out var soft) ? (IBrush)soft! : Brushes.Transparent;
        }
    }

    async Task Try(Func<Task> action)
    {
        try
        {
            await action();
        }
        catch (ApiException e)
        {
            _main.Say(e.Message);
        }
    }

    void Rename(Conversation c, Control at)
    {
        var box = new TextBox { Text = c.Title, Width = 260, MaxLength = 60 };
        AutomationProperties.SetName(box, "新的名稱");
        var flyout = new Flyout();
        async void Save()
        {
            var title = box.Text?.Trim() ?? "";
            if (title.Length == 0) return;
            flyout.Hide();
            await Try(async () =>
            {
                await _main.State.Api.Rename(c.Id, title);
                if (_chat.ConversationId == c.Id) _chat.SetTitle(title);
                await LoadList();
            });
        }
        box.KeyDown += (_, e) => { if (e.Key == Key.Enter) Save(); };
        flyout.Content = new StackPanel { Spacing = 10, Children = { Ui.Text("重新命名", "h3"), box, Ui.Button("soft", "儲存", null, Save) } };
        flyout.Opened += (_, _) => { box.Focus(); box.SelectAll(); };
        flyout.ShowAt(at);
    }

    void ConfirmDelete(Conversation c, Control at)
    {
        var flyout = new Flyout();
        flyout.Content = new StackPanel
        {
            Spacing = 12, MaxWidth = 280,
            Children =
            {
                Ui.Text("刪除這段對話？", "h3"), Ui.Text($"「{c.Title}」刪除後無法復原。", "dim"),
                new StackPanel
                {
                    Orientation = Orientation.Horizontal, Spacing = 8,
                    Children =
                    {
                        Ui.Button("soft", "保留", null, flyout.Hide),
                        Ui.Button("soft", "刪除", "IconDelete", async () =>
                        {
                            flyout.Hide();
                            await Try(async () =>
                            {
                                await _main.State.Api.Delete(c.Id);
                                if (_chat.ConversationId == c.Id) _chat.New();
                                await LoadList();
                            });
                        }),
                    },
                },
            },
        };
        flyout.ShowAt(at);
    }

    void OnNew(object? sender, RoutedEventArgs e)
    {
        _chat.New();
        Input.Focus();
    }

    async void OnExport(object? sender, RoutedEventArgs e)
    {
        var name = string.Concat(_chat.Title.Select(ch => Path.GetInvalidFileNameChars().Contains(ch) ? '_' : ch));
        if (new StringInfo(name) is { LengthInTextElements: > 30 } full) name = full.SubstringByTextElements(0, 30);
        var markdown = _chat.Markdown;
        var file = await TopLevel.GetTopLevel(this)!.StorageProvider.SaveFilePickerAsync(new FilePickerSaveOptions
        {
            Title = "匯出對話", SuggestedFileName = name, DefaultExtension = "md",
            FileTypeChoices = [new FilePickerFileType("Markdown") { Patterns = ["*.md"] }],
        });
        if (file is null) return;
        try
        {
            await using var stream = await file.OpenWriteAsync();
            stream.SetLength(0);
            await stream.WriteAsync(System.Text.Encoding.UTF8.GetBytes(markdown));
            _main.Say("已匯出 " + file.Name);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            _main.Say("存不了這個檔案：" + ex.Message);
        }
    }
}
