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
    static async Task Settle(int ms = 150)
    {
        for (var i = 0; i < ms / 10; i++)
        {
            await Task.Delay(10);
            Dispatcher.UIThread.RunJobs();
            AvaloniaHeadlessPlatform.ForceRenderTimerTick();
        }
    }

    static async Task<MainWindow> Open(Temp temp, FakeServer server, bool calm = false, double width = 1240)
    {
        var state = temp.State(server);
        state.Settings.ReduceMotion = calm;
        App.SetAccent("薄荷");
        var window = new MainWindow(state) { Width = width, Height = 720 };
        window.Show();
        await Settle();
        return window;
    }

    static T Find<T>(MainWindow w, string name) where T : Control => w.GetVisualDescendants().OfType<T>().First(c => c.Name == name);
    static string Texts(MainWindow w) => string.Join("\n", w.GetVisualDescendants().OfType<TextBlock>().Where(t => t.IsEffectivelyVisible).Select(t => t.Text));

    [AvaloniaTheory]
    [InlineData(1240, false)]
    [InlineData(760, true)]
    public async Task 每一頁都打得開(double width, bool calm)
    {
        using var temp = new Temp();
        var w = await Open(temp, new FakeServer(), calm, width);
        foreach (var key in new[] { Key.D2, Key.D3, Key.D4, Key.D5, Key.D1 })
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
        w.KeyPress(Key.Tab, RawInputModifiers.None, PhysicalKey.Tab, null);
        Assert.Equal("/model ", input.Text);
        await Settle(40);
        w.KeyPress(Key.Up, RawInputModifiers.None, PhysicalKey.ArrowUp, null);
        w.KeyPress(Key.Tab, RawInputModifiers.None, PhysicalKey.Tab, null);
        Assert.Equal("/model code", input.Text);
        w.KeyPress(Key.Enter, RawInputModifiers.None, PhysicalKey.Enter, null);
        await Settle(40);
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
