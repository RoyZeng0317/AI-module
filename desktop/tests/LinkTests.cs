using Avalonia;
using Avalonia.Headless;
using Avalonia.Headless.XUnit;
using Avalonia.Input;
using Avalonia.VisualTree;
using Sinco.Controls;
using Sinco.Core;

namespace Sinco.Tests;

public class LinkTests
{
    const string Wiki = "https://zh.wikipedia.org/zh-tw/%E7%A5%9E%E7%B6%93";
    const string Answer = "【神經】\n內文。\n\n[https://zh.wikipedia.org/zh-tw/神經](<" + Wiki + ">)\n\n[甲 \\[乙\\] &lt;b&gt;](https://a.tw/x_(y))，https://b.tw/q?a=1&b=2。";

    static string Shown(string text) => string.Concat(ReplyText.Links(text).Select(p => p.Text));

    [Fact]
    public void 只留下看得懂的字_網址不變()
    {
        Assert.Equal("【神經】\n內文。\n\nhttps://zh.wikipedia.org/zh-tw/神經\n\n甲 [乙] <b>，https://b.tw/q?a=1&b=2。", Shown(Answer));
        Assert.Equal([Wiki, "https://a.tw/x_(y)", "https://b.tw/q?a=1&b=2"], ReplyText.Links(Answer).Where(p => p.Url is not null).Select(p => p.Url!.OriginalString));
        Assert.Equal($"【神經】\n內文。\n\n{Wiki}\n\n甲 [乙] <b> https://a.tw/x_(y)，https://b.tw/q?a=1&b=2。", ReplyText.Plain(Answer));
        Assert.Equal("【神經】\n內文。\n\n\n\n甲 [乙] <b>，。", ReplyText.Spoken(Answer));
        foreach (var fake in new[] { "https://bank.tw", "www.bank.tw", "https：//bank.tw", " https://bank.tw" })
            Assert.Equal("https://evil.tw/a", Shown($"[{fake}](https://evil.tw/a)")); // 不讓標籤假冒別的網站
        Assert.Equal("https://例子.台灣/神", Shown("[https://例子.台灣/神](<https://例子.台灣/%E7%A5%9E>)"));
        Assert.Equal("https://a.tw", ReplyText.Links($"[{new string('長', 1500)}](<https://a.tw>)").Single().Url!.OriginalString);
    }

    [Fact]
    public void 複製程式碼不會改到內容_有來源的文章不當成程式碼()
    {
        const string code = "def link():\n    return \"[docs](https://example.com)\"";
        Assert.Equal(code, ReplyText.Plain(code));
        Assert.True(ReplyText.Split(code).Single().IsCode);
        foreach (var source in new[] { $"[神經](<{Wiki}>)", Wiki })
        {
            var article = $"Function is a relation.\n\n{source}\n\nMore.";
            Assert.False(ReplyText.Split(article).Single().IsCode);
            Assert.Contains(Wiki, ReplyText.Plain(article));
            Assert.DoesNotContain("](<", ReplyText.Plain(article));
        }
    }

    [Theory]
    [InlineData("(https://a.tw/b).", "https://a.tw/b")]
    [InlineData("**https://a.tw/b**", "https://a.tw/b")]
    [InlineData("'https://a.tw/b' x", "https://a.tw/b")]
    [InlineData("\"https://a.tw/b\"", "https://a.tw/b")]
    [InlineData("<https://a.tw/b>", "https://a.tw/b")]
    [InlineData("看https://a.tw喔", "https://a.tw")]
    [InlineData("網址:https://a.tw/b", "https://a.tw/b")]
    [InlineData("URL:https://a.tw/b", "https://a.tw/b")]
    [InlineData("__https://a.tw/b__", "https://a.tw/b")]
    [InlineData("[https://a.tw/b]", "https://a.tw/b")]
    [InlineData("https://例子.台灣/a", "https://例子.台灣/a")]
    [InlineData("https://www.例子.台灣", "https://www.例子.台灣")]
    [InlineData("https://a.tw/a/../b?x=%3f%41", "https://a.tw/a/../b?x=%3f%41")]
    [InlineData("`https://a.tw`", "")]
    [InlineData("```\n[a](https://a.tw)\n```", "")]
    [InlineData("[x](javascript:alert(1)) [y](file:///etc)", "")]
    [InlineData("https://", "")]
    [InlineData("", "")]
    public void 標點與危險網址(string text, string want)
    {
        Assert.Equal(want, string.Join(" ", ReplyText.Links(text).Where(p => p.Url is not null).Select(p => p.Url!.OriginalString)));
        Assert.Equal(text, Shown(text));
    }

    [Fact]
    public void 超長內容不會卡住()
    {
        var clock = System.Diagnostics.Stopwatch.StartNew();
        foreach (var c in new[] { "[", "\\[", "(", "https://a", "[a](", "\\", "`", ")", "https://a.tw/)" })
            ReplyText.Links(string.Concat(Enumerable.Repeat(c, 20000)));
        Assert.True(clock.ElapsedMilliseconds < 5000, $"{clock.ElapsedMilliseconds}");
    }

    [AvaloniaFact]
    public async Task 點連結會打開_打不開就說明()
    {
        using var temp = new Temp();
        var opened = new List<string>();
        var works = true;
        var before = LinkedText.Open;
        LinkedText.Open = (_, url) => { opened.Add(url.OriginalString); return Task.FromResult(works); };
        try
        {
            var w = await ViewTests.Open(temp, new FakeServer { Chat = (_, _) => Task.FromResult(FakeServer.Json(System.Text.Json.JsonSerializer.Serialize(new { reply = Answer }))) });
            w.Go("Chat");
            await w.Chat.Send("嗨");
            await ViewTests.Settle(1500); // 等逐字顯示完
            var block = w.GetVisualDescendants().OfType<LinkedText>().Single(b => b.Message == Answer);
            var start = Shown(Answer).IndexOf("https", StringComparison.Ordinal);
            var box = block.TextLayout.HitTestTextPosition(start + 5);
            var at = block.TranslatePoint(box.Center, w)!.Value;
            async Task Click(Point from, Point to)
            {
                w.MouseMove(from);
                w.MouseDown(from, MouseButton.Left);
                w.MouseMove(to, RawInputModifiers.LeftMouseButton);
                w.MouseUp(to, MouseButton.Left);
                await ViewTests.Settle();
            }
            await Click(at, at);
            Assert.Equal([Wiki], opened);
            var last = block.TextLayout.HitTestTextPosition(Shown(Answer).IndexOf("神經\n", StringComparison.Ordinal) + 1);
            await Task.Delay(600);
            var edge = block.TranslatePoint(new(last.X + last.Width * .8, last.Center.Y), w)!.Value;
            await Click(edge, edge); // 最後一個字的右半邊
            Assert.Equal([Wiki, Wiki], opened);
            opened.RemoveAt(1);
            await Click(at, at + new Point(60, 0)); // 拖曳是選字
            var plain = block.TranslatePoint(block.TextLayout.HitTestTextPosition(1).Center, w)!.Value;
            await Click(plain, plain);
            Assert.Single(opened);
            works = false;
            await Task.Delay(600); // 不要變成連點
            await Click(at, at);
            Assert.Equal(2, opened.Count);
            Assert.Contains("已改成複製網址", ViewTests.Texts(w));
            w.Close();
        }
        finally
        {
            LinkedText.Open = before;
        }
    }
}
