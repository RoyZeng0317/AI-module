using System.Text.RegularExpressions;

namespace Sinco.Core;

public sealed record ReplyPart(string Text, bool IsCode);

/// <summary>一段文字；<see cref="Url"/> 有值時是可以點的連結。</summary>
public sealed record TextPiece(string Text, Uri? Url = null);

public static partial class ReplyText
{
    [GeneratedRegex(@"```[^\n]*\n([\s\S]*?)(?:\n?```|$)")]
    private static partial Regex Fence();

    [GeneratedRegex(@"^\s*(def |class |import |from \w+ import|#include|function |const |let |var |public |<!DOCTYPE|<html)", RegexOptions.IgnoreCase)]
    private static partial Regex CodeStart();

    /// <summary>後端的來源連結自己佔一行，程式碼不會這樣寫。</summary>
    [GeneratedRegex(@"^(?:\[.+\]\(<https?://[^\s<>]+>\)|https?://\S+)\r?$", RegexOptions.Multiline | RegexOptions.IgnoreCase)]
    private static partial Regex SourceLine();

    /// <summary>
    /// sinco 的程式碼模型常直接回傳沒有 ``` 的程式碼，所以「多行、而且第一行像程式碼」也當成程式碼；
    /// 有來源連結的是文章（例如用 Function 開頭的英文條目）。
    /// </summary>
    static bool IsBareCode(string text) => !text.Contains("```") && text.Trim().Contains('\n') && CodeStart().IsMatch(text) && !SourceLine().IsMatch(text);

    /// <summary>把回覆分成文字和程式碼。</summary>
    public static List<ReplyPart> Split(string text)
    {
        if (IsBareCode(text)) return [new(text.TrimEnd(), true)];
        var parts = new List<ReplyPart>();
        var at = 0;
        void Prose(string s)
        {
            if (s.Trim().Length > 0) parts.Add(new(s.Trim(), false));
        }
        foreach (Match m in Fence().Matches(text))
        {
            Prose(text[at..m.Index]);
            if (m.Groups[1].Value.Trim().Length > 0) parts.Add(new(m.Groups[1].Value, true));
            at = m.Index + m.Length;
        }
        Prose(text[at..]);
        return parts.Count == 0 ? [new(text, false)] : parts;
    }

    // 後端把中文網址寫成 [標籤](<網址>)，標籤裡的 \[]*_` 前面有反斜線（tranning/url_display.py）；
    // 網頁版的 _inline() 認得同樣的寫法。程式碼原樣保留；標籤限制長度，一長串 [ 才不會卡住。
    [GeneratedRegex(@"```[\s\S]*?(?:```|$)|`[^`\n]+`"
        + @"|\[((?:\\.|[^\[\]\\\n]){1,2000})\]\((?:<(https?://[^\s<>]+)>|(https?://(?:\([^\s<>()]*\)|[^\s<>()])+))\)"
        + @"|(?<![A-Za-z0-9/])(https?://(?:(?:[A-Za-z0-9\-]+\.)*[^\x00-\x7F，。、；：！？（）「」『』【】《》\u3000](?:[A-Za-z0-9\-]|[^\x00-\x7F，。、；：！？（）「」『』【】《》\u3000])*(?:\.(?:[A-Za-z0-9\-]|[^\x00-\x7F，。、；：！？（）「」『』【】《》\u3000])+)+(?::\d+)?|[A-Za-z0-9.\-_~%:@\[\]]+)(?:[/?#][^\s<>""，。、；：！？（）「」『』【】《》]*)?)", RegexOptions.IgnoreCase)]
    private static partial Regex Link();

    [GeneratedRegex(@"\\([\\\[\]*_`])")]
    private static partial Regex Escaped();

    /// <summary>把 Markdown 連結和裸網址找出來，其餘文字原樣保留。</summary>
    public static List<TextPiece> Links(string text)
    {
        var pieces = new List<TextPiece>();
        var at = 0;
        foreach (Match m in Link().Matches(text))
        {
            var label = m.Groups[1].Value;
            var bare = m.Groups[4].Success;
            if (!bare && label.Length == 0) continue; // 程式碼
            var address = bare ? TrimUrl(m.Value, m.Index > 0 ? text[m.Index - 1] : ' ') : m.Groups[2].Value + m.Groups[3].Value;
            if (!Uri.TryCreate(address, new UriCreationOptions { DangerousDisablePathAndQueryCanonicalization = address.All(char.IsAscii) }, out var url)) continue;
            if (m.Index > at) pieces.Add(new(text[at..m.Index]));
            at = m.Index + (bare ? address.Length : m.Length);
            if (bare) label = address;
            else
            {
                label = Escaped().Replace(label, "$1").Replace("&lt;", "<").Replace("&gt;", ">");
                // 標籤寫的是另一個網站時，顯示真正會打開的網址
                if (IsUrl(label) && Host(label) != Host(address)) label = address;
            }
            pieces.Add(new(label, url));
        }
        if (at < text.Length) pieces.Add(new(text[at..]));
        return pieces;
    }

    /// <summary>標籤看起來是網址；也抓得到全形冒號、開頭空白、只寫 www. 的寫法。</summary>
    [GeneratedRegex(@"^\s*(?:https?\s*[:：]\s*[/／]{2}|(?=www\.))(?:www\.)?([^/／:：?#\s]*)", RegexOptions.IgnoreCase)]
    private static partial Regex Address();

    static bool IsUrl(string s) => Address().IsMatch(s);

    static string Host(string s) => Address().Match(s).Groups[1].Value.ToLowerInvariant();

    /// <summary>裸網址後面常緊接標點或引號；維基百科的 Foo_(bar) 要保留右括號。</summary>
    static string TrimUrl(string url, char before)
    {
        if (before == '\'' && url.IndexOf('\'') is > 0 and var quote) url = url[..quote];
        if (before == '_') url = url.TrimEnd('_'); // __粗體__
        var end = url.Length;
        int round = url.Count(c => c == ')') - url.Count(c => c == '('), square = url.Count(c => c == ']') - url.Count(c => c == '[');
        for (; end > 0; end--)
        {
            var c = url[end - 1];
            if (c == ')' && round > 0) round--;
            else if (c == ']' && square > 0) square--;
            else if (!".,:;!?*'".Contains(c)) break;
        }
        return url[..end];
    }

    /// <summary>複製用的文字：網址可以直接貼到瀏覽器，程式碼原樣保留。</summary>
    public static string Plain(string text) => IsBareCode(text) ? text : string.Concat(Links(text).Select(p =>
        p.Url is null ? p.Text : IsUrl(p.Text) ? p.Url.OriginalString : $"{p.Text} {p.Url.OriginalString}"));

    /// <summary>唸出來的文字：網址一個字一個字唸沒有意義，跳過。</summary>
    public static string Spoken(string text) => string.Concat(Links(text).Select(p => p.Url is not null && IsUrl(p.Text) ? "" : p.Text)).Trim();

    public static string Ago(DateTimeOffset? time)
    {
        if (time is not { } t) return "";
        var d = DateTimeOffset.Now - t;
        return d.TotalMinutes < 1 ? "剛剛"
            : d.TotalHours < 1 ? $"{(int)d.TotalMinutes} 分鐘前"
            : d.TotalDays < 1 ? $"{(int)d.TotalHours} 小時前"
            : d.TotalDays < 7 ? $"{(int)d.TotalDays} 天前"
            : t.LocalDateTime.ToString("yyyy/M/d");
    }
}
