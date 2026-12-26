using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Input.Platform;
using Avalonia.Interactivity;
using Avalonia.Markup.Xaml.MarkupExtensions;
using Avalonia.Media.Imaging;
using Avalonia.Platform.Storage;
using Sinco.Core;

namespace Sinco.Views;

public partial class VisionView : UserControl
{
    const long MaxBytes = 30 * 1024 * 1024;
    readonly MainWindow _main;
    DetectionResult? _result;
    byte[]? _bytes;
    int _request;

    public VisionView() : this(new MainWindow()) { }

    public VisionView(MainWindow main)
    {
        _main = main;
        InitializeComponent();
        AddHandler(DragDrop.DragOverEvent, (_, e) => { e.DragEffects = e.DataTransfer.Contains(DataFormat.File) ? DragDropEffects.Copy : DragDropEffects.None; Glow(true); });
        AddHandler(DragDrop.DragLeaveEvent, (_, _) => Glow(false));
        AddHandler(DragDrop.DropEvent, async (_, e) =>
        {
            Glow(false);
            if (e.DataTransfer.TryGetFiles()?.OfType<IStorageFile>().FirstOrDefault() is { } file) await Load(file);
        });
        Threshold.ValueChanged += (_, _) => ShowResults(false);
        Glow(false);
    }

    void Glow(bool on) => Drop[!Border.BorderBrushProperty] = new DynamicResourceExtension(on ? "Accent" : "Line");

    /// <summary>Ctrl+V：由 MainWindow 轉來，焦點在哪裡都有效。</summary>
    public async void Paste()
    {
        if (TopLevel.GetTopLevel(this)?.Clipboard is not { } clipboard) return;
        try
        {
            if ((await clipboard.TryGetFilesAsync())?.OfType<IStorageFile>().FirstOrDefault() is { } file) await Load(file);
            else if (await clipboard.TryGetBitmapAsync() is { } bitmap)
            {
                using (bitmap)
                using (var memory = new MemoryStream())
                {
                    bitmap.Save(memory, new PngBitmapEncoderOptions());
                    await Analyze(memory.ToArray());
                }
            }
            else _main.Say("剪貼簿裡沒有圖片");
        }
        catch (Exception)
        {
            _main.Say("剪貼簿正被其他程式使用，請再貼一次");
        }
    }

    async void OnPick(object? sender, RoutedEventArgs e)
    {
        var files = await TopLevel.GetTopLevel(this)!.StorageProvider.OpenFilePickerAsync(new FilePickerOpenOptions
        {
            Title = "選擇圖片",
            FileTypeFilter = [new FilePickerFileType("圖片") { Patterns = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"], MimeTypes = ["image/*"] }],
        });
        if (files.Count > 0) await Load(files[0]);
    }

    async void OnRetry(object? sender, RoutedEventArgs e)
    {
        if (_bytes is not null) await Analyze(_bytes);
    }

    async Task Load(IStorageFile file)
    {
        try
        {
            if ((await file.GetBasicPropertiesAsync()).Size > MaxBytes)
            {
                Fail("這張圖片超過 30 MB，請先縮小", false);
                return;
            }
            await using var stream = await file.OpenReadAsync();
            using var memory = new MemoryStream();
            await stream.CopyToAsync(memory);
            await Analyze(memory.ToArray());
        }
        catch (Exception e)
        {
            Fail("讀不到這個檔案：" + e.Message, false);
        }
    }

    internal async Task Analyze(byte[] bytes)
    {
        var request = ++_request;
        Bitmap image;
        try
        {
            image = ImageFile.Decode(bytes);
        }
        catch (Exception)
        {
            Fail("這個檔案不是看得懂的圖片", false);
            return;
        }
        _bytes = bytes;
        _result = null;
        Picture.SetImage(image);
        Empty.IsVisible = Retry.IsVisible = Filter.IsVisible = false;
        (Error.Text, Summary.Text) = ("", "正在看這張圖…");
        Results.Children.Clear();
        Picture.Scanning = true;
        try
        {
            var result = await _main.State.Api.Detect(bytes);
            if (request != _request) return; // 又換了一張圖
            Picture.Scanning = false;
            _result = result;
            ShowResults(true);
        }
        catch (ApiException e)
        {
            if (request != _request) return;
            Picture.Scanning = false;
            Fail(e.Message, true);
        }
    }

    void Fail(string message, bool retry)
    {
        Error.Text = message;
        Summary.Text = "";
        Retry.IsVisible = retry;
    }

    void ShowResults(bool draw)
    {
        ThresholdText.Text = $"信心門檻 {Threshold.Value:0}%";
        if (_result is null) return;
        var shown = _result.Detections.Where(d => d.Confidence >= Threshold.Value / 100).ToArray();
        Picture.Focused = null;
        Picture.SetResult(_result, shown, draw);
        Filter.IsVisible = true;
        Summary.Text = shown.Length > 0 ? $"找到 {shown.Length} 個"
            : _result.Detections.Length > 0 ? "沒有夠確定的結果，可以把門檻調低" : "沒有找到認得的東西，換一張更清楚的試試";
        Results.Children.Clear();
        foreach (var d in shown)
        {
            var percent = new TextBlock { Text = $"{d.Confidence * 100:0}%", [Grid.ColumnProperty] = 1 };
            var button = new Button
            {
                Classes = { "soft" }, HorizontalAlignment = Avalonia.Layout.HorizontalAlignment.Stretch, HorizontalContentAlignment = Avalonia.Layout.HorizontalAlignment.Stretch,
                Content = new Grid { ColumnDefinitions = new("*,Auto"), Children = { new TextBlock { Text = d.Display }, percent } },
            };
            Avalonia.Automation.AutomationProperties.SetName(button, $"{d.Display}，信心 {d.Confidence * 100:0}%");
            button.PointerEntered += (_, _) => Picture.Focused = d;
            button.PointerExited += (_, _) => Picture.Focused = null;
            button.GotFocus += (_, _) => Picture.Focused = d;
            button.LostFocus += (_, _) => Picture.Focused = null;
            Results.Children.Add(draw ? button.Rise() : button);
        }
    }
}
