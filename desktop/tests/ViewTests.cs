using Avalonia.Controls;
using Avalonia.Headless;
using Avalonia.Headless.XUnit;
using Avalonia.Input;
using Avalonia.Threading;
using Avalonia.VisualTree;
using Sinco.Core;
using Sinco.Views;

namespace Sinco.Tests;

public class ViewTests
{
    internal static async Task Settle(int ms = 150)
    {
        for (var i = 0; i < ms / 10; i++)
        {
            await Task.Delay(10);
            Dispatcher.UIThread.RunJobs();
            AvaloniaHeadlessPlatform.ForceRenderTimerTick();
        }
    }

    internal static async Task<MainWindow> Open(Temp temp, FakeServer server, bool calm = false, double width = 1240, IAudio? audio = null)
    {
        var state = temp.State(server);
        state.Settings.ReduceMotion = calm;
        App.SetAccent("薄荷");
        var window = new MainWindow(state, audio ?? new FakeAudio()) { Width = width, Height = 720 };
        window.Show();
        await Settle();
        return window;
    }

    internal static T Find<T>(MainWindow w, string name) where T : Control => w.GetVisualDescendants().OfType<T>().First(c => c.Name == name);
    internal static string Texts(MainWindow w) => string.Join("\n", w.GetVisualDescendants().OfType<TextBlock>().Where(t => t.IsEffectivelyVisible).Select(t => t.Text));

    [AvaloniaTheory]
    [InlineData(1240, false)]
    [InlineData(760, true)]
    public async Task 每一頁都打得開(double width, bool calm)
    {
        using var temp = new Temp();
        var w = await Open(temp, new FakeServer(), calm, width);
        foreach (var key in new[] { Key.D2, Key.D3, Key.D4, Key.D5, Key.D6, Key.D1 })
        {
            w.KeyPress(key, RawInputModifiers.Control, PhysicalKey.None, null);
            await Settle(60);
            Assert.NotNull(w.CaptureRenderedFrame());
        }
        Assert.Equal("Home", w.Page);
        Assert.Contains("RTX 4060", Texts(w));
        w.Close();
    }

    [AvaloniaFact]
    public async Task 先登入才能用而且重開還記得()
    {
        using var temp = new Temp();
        var server = new FakeServer { NeedsLogin = true };
        var w = await Open(temp, server);
        Assert.Contains("請先登入", Texts(w));
        w.Go("Settings");
        await Settle();
        Find<TextBox>(w, "User").Text = "roy";
        foreach (var (password, seen) in new[] { ("wrong", "帳號或密碼不對"), ("admin-pass", "roy（管理員）") })
        {
            Find<TextBox>(w, "Password").Text = password;
            Find<TextBox>(w, "Password").Focus();
            w.KeyPress(Key.Enter, RawInputModifiers.None, PhysicalKey.Enter, null);
            await Settle();
            Assert.Contains(seen, Texts(w));
        }
        Assert.Equal(LinkState.Online, w.State.Link);
        await w.Chat.Send("你好");

        var again = temp.State(server);
        await again.Refresh();
        Assert.Equal(LinkState.Online, again.Link);
        await Assert.ThrowsAsync<ApiException>(() => again.Connect("沒有 這台"));
        await again.Connect("other:9000");
        Assert.Equal((LinkState.SignedOut, ""), (again.Link, again.Api.Cookie)); // 憑證不會送給別台伺服器

        server.Token = "換掉了"; // 後端重開，登入失效
        await w.Chat.Send("還在嗎");
        await Settle();
        Assert.Equal(LinkState.SignedOut, w.State.Link);
        Assert.Contains("請先登入", Texts(w) + string.Join("", w.Chat.Messages.Select(m => m.Text)));
        w.Close();
    }

    [AvaloniaFact]
    public async Task 一般使用者不會被登出而且換人或換伺服器就換一段對話()
    {
        using var temp = new Temp();
        var server = new FakeServer { NeedsLogin = true, Role = "user", Name = "小明" };
        var w = await Open(temp, server);
        await w.State.Login("小明", "admin-pass");
        await w.State.Refresh();
        await w.State.MarkNoticesRead();
        Assert.Equal((LinkState.Online, "小明"), (w.State.Link, w.State.Account?.Name));
        await w.Chat.Send("你好");
        Assert.NotEmpty(w.Chat.Messages);
        server.Name = "小華";
        await w.State.Login("小華", "admin-pass");
        Assert.Empty(w.Chat.Messages);
        await w.Chat.Send("你好");
        await w.State.Connect("other:9000");
        Assert.Empty(w.Chat.Messages);
        w.Close();
    }

    [AvaloniaFact]
    public async Task 從首頁提問到看見回答()
    {
        using var temp = new Temp();
        var w = await Open(temp, new FakeServer { Chat = (_, _) => Task.FromResult(FakeServer.Json("""{"reply":"def f():\n    pass","trace":"來源"}""")) });
        Find<TextBox>(w, "Ask").Focus();
        w.KeyTextInput("寫程式");
        w.KeyPress(Key.Enter, RawInputModifiers.None, PhysicalKey.Enter, null);
        await Settle(400);
        Assert.Equal("Chat", w.Page);
        Assert.Contains("寫程式", Texts(w));
        Assert.Contains("def f():\n    pass", Texts(w));
        Assert.Contains("怎麼得到這個回答", Texts(w));
        w.Close();
    }

    [AvaloniaFact]
    public async Task 指令用Tab補完後切換模型()
    {
        using var temp = new Temp();
        var w = await Open(temp, new FakeServer());
        w.Go("Chat");
        await Settle();
        var input = Find<TextBox>(w, "Input");
        input.Focus();
        w.KeyTextInput("/mod");
        await Settle(40);
        w.KeyPress(Key.Enter, RawInputModifiers.None, PhysicalKey.Enter, null); // 有候選時 Enter 也是補完，不會送出打到一半的字
        Assert.Equal("/model ", input.Text);
        await Settle(40);
        w.KeyPress(Key.Up, RawInputModifiers.None, PhysicalKey.ArrowUp, null);
        w.KeyPress(Key.Tab, RawInputModifiers.None, PhysicalKey.Tab, null);
        Assert.Equal("/model code", input.Text);
        w.KeyPress(Key.Enter, RawInputModifiers.None, PhysicalKey.Enter, null);
        await Settle(40);
        Assert.Equal("code", w.State.Settings.Mode);

        // 沒選引數就按 Enter：列出可用的模型，不會偷換成第一個
        w.KeyTextInput("/model ");
        await Settle(40);
        w.KeyPress(Key.Enter, RawInputModifiers.None, PhysicalKey.Enter, null);
        await Settle(40);
        Assert.Equal("", input.Text);
        Assert.Equal("code", w.State.Settings.Mode);
        w.Close();
    }

    [AvaloniaFact]
    public async Task 影像辨識_正常_壞檔_離線()
    {
        using var temp = new Temp();
        var server = new FakeServer();
        var w = await Open(temp, server);
        var vision = (VisionView)w.Go("Vision");
        var png = Convert.FromBase64String("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==");
        await vision.Analyze(png);
        await Settle();
        Assert.Contains("找到 1 個", Texts(w));
        Find<Slider>(w, "Threshold").Value = 15;
        await Settle(40);
        Assert.Contains("找到 2 個", Texts(w));
        await vision.Analyze([1, 2, 3]);
        await Settle(40);
        Assert.Contains("不是看得懂的圖片", Texts(w));
        server.Down = true;
        await vision.Analyze(png);
        await Settle(40);
        Assert.True(Find<Button>(w, "Retry").IsVisible);
        w.Close();
    }

    [AvaloniaFact]
    public void 手機照片會依EXIF轉正()
    {
        // 左上角是紅色、其餘藍色的 40x20 圖，加上「順時針轉 90 度才是正的」標記
        using var source = new SkiaSharp.SKBitmap(40, 20);
        source.Erase(SkiaSharp.SKColors.Blue);
        for (var x = 0; x < 16; x++) for (var y = 0; y < 8; y++) source.SetPixel(x, y, SkiaSharp.SKColors.Red);
        var jpeg = source.Encode(SkiaSharp.SKEncodedImageFormat.Jpeg, 100).ToArray();
        byte[] exif = [0xFF, 0xE1, 0, 34, .. "Exif\0\0MM\0*\0\0\0\b"u8, 0, 1, 1, 0x12, 0, 3, 0, 0, 0, 1, 0, 6, 0, 0, 0, 0, 0, 0];
        var bitmap = ImageFile.Decode([.. jpeg[..2], .. exif, .. jpeg[2..]]);
        Assert.Equal((20, 40), (bitmap.PixelSize.Width, bitmap.PixelSize.Height));
        using var memory = new MemoryStream();
        bitmap.Save(memory, new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
        using var turned = SkiaSharp.SKBitmap.Decode(memory.ToArray());
        Assert.True(turned.GetPixel(17, 3).Red > 200); // 紅色轉到右上角
        Assert.True(turned.GetPixel(3, 3).Blue > 200);
    }

    [AvaloniaFact]
    public async Task 換伺服器後舊對話清單會換掉_小視窗也看得到清單()
    {
        using var temp = new Temp();
        var state = new AppState(temp.File("settings.json"), uri => new SincoApi(uri, new FakeServer { Title = uri.Host + "的對話" }));
        App.SetAccent("薄荷");
        var w = new MainWindow(state, new FakeAudio()) { Width = 760, Height = 560 };
        w.Show();
        await Settle();
        w.Go("Chat");
        await Settle();
        await state.Refresh();
        await Settle();
        Assert.Contains("localhost的對話", Texts(w));
        await w.Chat.Send("嗨");
        await state.Connect("pc:9");
        await Settle();
        Assert.Contains("pc的對話", Texts(w));
        Assert.DoesNotContain("localhost的對話", Texts(w));
        Assert.Null(w.Chat.ConversationId);
        w.Close();
    }

    [AvaloniaFact]
    public async Task 離線時鎖住並顯示原因()
    {
        using var temp = new Temp();
        var w = await Open(temp, new FakeServer { Down = true });
        Assert.Contains("Sinco 還在睡", Texts(w));
        w.Open(Feature.All[0]);
        await Settle(40);
        Assert.Equal("Home", w.Page);
        Assert.Contains("連不上", Texts(w));
        w.Close();
    }
}
