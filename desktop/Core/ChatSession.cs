using System.Collections.ObjectModel;

namespace Sinco.Core;

public enum Sender { User, Sinco, Notice, Error }

/// <param name="Retry">失敗訊息：按「再試一次」要重送的文字。</param>
public sealed record ChatMessage(Sender Sender, string Text, string Trace = "", string? Retry = null);

/// <summary>目前的對話與斜線指令。不屬於任何畫面，切換頁面不會中斷回覆。</summary>
public sealed class ChatSession(AppState app)
{
    public const string NewTitle = "新對話";
    CancellationTokenSource? _stop;
    int _session; // 每次切換對話就加一；晚到的回覆若屬於舊對話就丟棄
    int _activity; // 每次送出或切換就加一；讀取舊對話時若使用者已經做了別的事，就不要蓋掉

    public ObservableCollection<ChatMessage> Messages { get; } = [];
    public string? ConversationId { get; private set; }
    public string Title { get; private set; } = NewTitle;
    public bool Thinking { get; private set; }

    public event Action? Changed;
    /// <summary>伺服器上的對話清單可能變了（新增、改名、有新訊息）。</summary>
    public event Action? ListChanged;

    /// <summary>回傳這次得到的回答、錯誤或說明；中途換了對話就回傳 null。</summary>
    public async Task<ChatMessage?> Send(string raw)
    {
        var text = raw.Trim();
        if (text.Length == 0 || Thinking) return null;
        _activity++;
        if (text.Equals("/clear", StringComparison.OrdinalIgnoreCase))
        {
            await Clear();
            return Messages.LastOrDefault();
        }
        if (RunLocal(text)) return Messages.LastOrDefault();
        Messages.Add(new(Sender.User, text));
        return await Ask(text);
    }

    public async Task<ChatMessage?> Retry(ChatMessage failed)
    {
        var at = Messages.IndexOf(failed);
        if (Thinking || failed.Retry is null || at < 0) return null;
        Messages.RemoveAt(at);
        // 後面已經聊了別的：把問題再寫一次，回答才不會接在別的對話下面
        if (Messages.Skip(at).Any(m => m.Sender == Sender.User)) Messages.Add(new(Sender.User, failed.Retry));
        _activity++;
        return await Ask(failed.Retry);
    }

    async Task<ChatMessage?> Ask(string text)
    {
        var session = _session;
        var stop = _stop = new CancellationTokenSource();
        Thinking = true;
        Changed?.Invoke();
        try
        {
            if (ConversationId is null)
            {
                var id = (await app.Api.CreateConversation()).Id;
                if (session != _session) return null;
                ConversationId = id;
            }
            var reply = await app.Api.Chat(text, ConversationId, app.Settings.Mode, app.Settings.Persona, stop.Token);
            if (session != _session) return null;
            var answer = new ChatMessage(Sender.Sinco, reply.Reply, reply.Trace ?? "");
            Messages.Add(answer);
            if (Title == NewTitle) Title = text.Split('\n')[0];
            ListChanged?.Invoke();
            _ = app.Refresh();
            return answer;
        }
        catch (ApiException e)
        {
            if (session != _session) return null;
            if (e.Status == 404) ConversationId = null; // 對話已在別處刪除，重試時另開一個
            var error = new ChatMessage(Sender.Error, e.Message, Retry: text);
            Messages.Add(error);
            return error;
        }
        finally
        {
            if (session == _session)
            {
                Thinking = false;
                Changed?.Invoke();
            }
        }
    }

    public void Stop() => _stop?.Cancel();

    public void New()
    {
        Stop();
        _session++;
        _activity++;
        Messages.Clear();
        (ConversationId, Title, Thinking) = (null, NewTitle, false);
        Changed?.Invoke();
    }

    public async Task Open(Conversation conversation)
    {
        var activity = ++_activity; // 先加一：點回目前的對話，也代表不要剛才還在讀的那一段
        if (conversation.Id == ConversationId && Messages.Count > 0) return; // 已經開著，別打斷正在進行的回答
        var loaded = await app.Api.LoadMessages(conversation.Id);
        if (activity != _activity) return;
        New();
        (ConversationId, Title) = (conversation.Id, conversation.Title);
        foreach (var m in loaded) Messages.Add(new(m.Role == "user" ? Sender.User : Sender.Sinco, m.Content));
        Changed?.Invoke();
    }

    /// <summary>和網頁版的「清除對話」一樣：伺服器上的訊息也刪掉，但仍是同一段對話。</summary>
    async Task Clear()
    {
        var session = _session;
        Thinking = true; // 清完之前不能送出，否則伺服器可能把新訊息也清掉
        Changed?.Invoke();
        try
        {
            if (ConversationId is not null) await app.Api.ClearMessages(ConversationId);
        }
        catch (ApiException e) when (e.Status == 404)
        {
            if (session == _session) ConversationId = null; // 對話已在別處刪除
        }
        catch (ApiException e)
        {
            if (session == _session) Note($"沒有清除成功：{e.Message}");
            return;
        }
        finally
        {
            if (session == _session)
            {
                Thinking = false;
                Changed?.Invoke();
            }
        }
        if (session != _session) return;
        Messages.Clear();
        Changed?.Invoke();
    }

    public void SetTitle(string title)
    {
        Title = title;
        Changed?.Invoke();
    }

    public string Markdown => $"# {Title}\n\n" + string.Join("\n\n", Messages
        .Where(m => m.Sender is Sender.User or Sender.Sinco)
        .Select(m => $"**{(m.Sender == Sender.User ? "你" : app.Settings.Persona)}：** {m.Text}")) + "\n";

    void Note(string text) => Messages.Add(new(Sender.Notice, text));

    /// <summary>這幾個指令由介面自己處理（和網頁版、CLI 一致），其餘送給伺服器。</summary>
    bool RunLocal(string text)
    {
        if (!text.StartsWith('/')) return false;
        var split = text.Split(' ', 2);
        var arg = split.Length > 1 ? split[1].Trim() : "";
        switch (split[0].ToLowerInvariant())
        {
            case "/model" when app.Commands.ModelModes.Contains(arg):
                app.Update(s => s.Mode = arg);
                Note($"已切換模型：{arg}");
                break;
            case "/model":
                Note($"可用的模型：{string.Join("、", app.Commands.ModelModes)}\n目前是 {app.Settings.Mode}");
                break;
            case "/character":
                var names = app.Commands.ArgSuggestions.GetValueOrDefault("character", []);
                if (arg is "sinco" or "default" or "reset" || names.Contains(arg))
                {
                    var persona = names.Contains(arg) ? arg : "sinco";
                    app.Update(s => s.Persona = persona);
                    Note(persona == "sinco" ? "已換回一般的 Sinco" : $"現在由「{persona}」陪你聊天");
                }
                else Note($"可用的角色：{string.Join("、", names.Prepend("sinco"))}");
                break;
            case "/help":
                Note("可用指令：\n" + string.Join("　", app.Commands.Commands.Select(c => "/" + c)));
                break;
            case "/chat":
                Note("按右上角的「匯出」，就能把這段對話存成 Markdown 檔");
                break;
            case "/conversations" when arg == "new":
                New();
                break;
            case "/conversations":
                Note("過去的對話都在左邊的清單");
                break;
            default:
                return false;
        }
        return true;
    }

    /// <summary>輸入「/」後的候選：先列指令，指令打完再列引數。</summary>
    public static string[] Suggest(CommandCatalog catalog, string input)
    {
        if (!input.StartsWith('/') || input.Contains('\n')) return [];
        var space = input.IndexOf(' ');
        if (space < 0)
        {
            var typed = input[1..];
            return [.. catalog.Commands
                .Where(c => c.StartsWith(typed, StringComparison.OrdinalIgnoreCase)
                    && (c.Length > typed.Length || catalog.ArgSuggestions.ContainsKey(c)))
                .Select(c => $"/{c}{(catalog.ArgSuggestions.ContainsKey(c) ? " " : "")}")];
        }
        var (name, arg) = (input[1..space], input[(space + 1)..]);
        return [.. catalog.ArgSuggestions.GetValueOrDefault(name, [])
            .Where(a => a.StartsWith(arg) && a != arg)
            .Select(a => $"/{name} {a}")];
    }
}
