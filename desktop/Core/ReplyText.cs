using System.Text.RegularExpressions;

namespace Sinco.Core;

public sealed record ReplyPart(string Text, bool IsCode);

public static partial class ReplyText
{
    [GeneratedRegex(@"```[^\n]*\n([\s\S]*?)(?:\n?```|$)")]
    private static partial Regex Fence();

    [GeneratedRegex(@"^\s*(def |class |import |from \w+ import|#include|function |const |let |var |public |<!DOCTYPE|<html)", RegexOptions.IgnoreCase)]
    private static partial Regex CodeStart();

    /// <summary>
    /// 把回覆分成文字和程式碼。sinco 的程式碼模型常直接回傳沒有 ``` 的程式碼，
    /// 所以「多行、而且第一行像程式碼」也當成程式碼。
    /// </summary>
    public static List<ReplyPart> Split(string text)
    {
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
        if (at == 0 && text.Trim().Contains('\n') && CodeStart().IsMatch(text)) return [new(text.TrimEnd(), true)];
        Prose(text[at..]);
        return parts.Count == 0 ? [new(text, false)] : parts;
    }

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
