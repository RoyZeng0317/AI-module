using System.Net;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Sinco.Core;

/// <summary>Message 一律是可以直接顯示給使用者看的中文。</summary>
public sealed class ApiException(string message, int? status = null) : Exception(message)
{
    public int? Status { get; } = status;
}

/// <param name="Role">admin、user，或 null（還沒登入）。</param>
public sealed record Account(string? Role = null, string? Name = null)
{
    public bool Admin => Role == "admin";
}
public sealed record ChatReply(string Reply, string? Trace = null);
public sealed record Conversation(string Id, string Title, DateTimeOffset? UpdatedAt = null);
public sealed record StoredMessage(string Role, string Content);
public sealed record Detection(string Label, double Confidence, double[] Box, string? Name = null)
{
    public string Display => Name ?? Label;
}
public sealed record DetectionResult(Detection[] Detections, double Width, double Height, string? Error = null);
public sealed record CommandCatalog(string[] Commands, Dictionary<string, string[]> ArgSuggestions, string[] ModelModes, Dictionary<string, string> ModelLabels)
{
    public static readonly CommandCatalog Empty = new([], [], ["auto", "sinco", "code"], []);
}
public sealed record Usage(int CharsUsed, int CharLimit, int WindowHours)
{
    public double Ratio => CharLimit <= 0 ? 0 : Math.Clamp((double)CharsUsed / CharLimit, 0, 1);
}
public sealed record GpuInfo(bool Available, string? Name = null, double? UsedMemoryMb = null, double? TotalMemoryMb = null, double? TemperatureC = null);
public sealed record Notice(string Message, DateTimeOffset? CreatedAt = null, bool Read = false);

/// <summary>web/backend/app.py 的用戶端。所有失敗都轉成 <see cref="ApiException"/>。</summary>
public sealed class SincoApi(Uri baseUri, HttpMessageHandler? handler = null) : IDisposable
{
    static readonly TimeSpan Short = TimeSpan.FromSeconds(12);
    // 本機模型在 CPU 上可能要想很久。
    static readonly TimeSpan Long = TimeSpan.FromMinutes(3);

    static readonly JsonSerializerOptions Json = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        RespectNullableAnnotations = true,
        RespectRequiredConstructorParameters = true,
        NumberHandling = JsonNumberHandling.AllowReadingFromString,
    };

    readonly HttpClient _http = new(handler ?? new SocketsHttpHandler { UseCookies = false, ConnectTimeout = TimeSpan.FromSeconds(5) })
    {
        Timeout = Timeout.InfiniteTimeSpan,
    };

    /// <summary>伺服器網址，含子路徑（例如 https://pi.example.ts.net/AI-Module）。</summary>
    public Uri BaseUri { get; } = baseUri;

    /// <summary>登入憑證（後端 set-cookie 給的），每次請求都帶著。</summary>
    public string Cookie { get; set; } = "";

    /// <summary>登入過期。</summary>
    public event Action? SignedOut;

    void Remember(HttpResponseMessage response)
    {
        if (!response.Headers.TryGetValues("Set-Cookie", out var all)) return;
        var kept = Cookie.Split("; ", StringSplitOptions.RemoveEmptyEntries).ToDictionary(c => c.Split('=')[0]);
        foreach (var pair in all.Select(c => c.Split(';')[0].Trim()).Where(c => c.StartsWith("sinco_") && c.Contains('=')))
        {
            var name = pair.Split('=')[0];
            if (pair[(name.Length + 1)..].Trim('"').Length == 0) kept.Remove(name);
            else kept[name] = pair;
        }
        Cookie = string.Join("; ", kept.Values);
    }

    public void Dispose() => _http.Dispose();

    public Uri Url(string path) => new(BaseUri.AbsoluteUri.TrimEnd('/') + path);

    /// <summary>整理使用者輸入的網址；看不懂就回傳 null。</summary>
    public static Uri? ParseServer(string? input)
    {
        var text = input?.Trim() ?? "";
        if (text.Length == 0 || text.Any(char.IsWhiteSpace)) return null;
        if (!text.Contains("://")) text = (text.Split('/')[0].EndsWith(".ts.net") ? "https://" : "http://") + text;
        if (!Uri.TryCreate(text, UriKind.Absolute, out var uri) || uri.Host.Length == 0) return null;
        if (uri.Scheme != Uri.UriSchemeHttp && uri.Scheme != Uri.UriSchemeHttps) return null;
        return new UriBuilder(uri.Scheme, uri.Host, uri.Port, uri.AbsolutePath.TrimEnd('/')).Uri;
    }

    async Task<byte[]> Fetch(HttpMethod method, string path, HttpContent? content = null, TimeSpan? timeout = null, CancellationToken stop = default)
    {
        using var limit = CancellationTokenSource.CreateLinkedTokenSource(stop);
        limit.CancelAfter(timeout ?? Short);
        HttpStatusCode status;
        byte[] body;
        try
        {
            using var request = new HttpRequestMessage(method, Url(path)) { Content = content };
            if (Cookie.Length > 0) request.Headers.TryAddWithoutValidation("Cookie", Cookie);
            using var response = await _http.SendAsync(request, limit.Token);
            status = response.StatusCode;
            Remember(response);
            body = await response.Content.ReadAsByteArrayAsync(limit.Token);
        }
        catch (OperationCanceledException)
        {
            throw new ApiException(stop.IsCancellationRequested ? "已停止等待，不過伺服器可能還是會把這題算完" : "伺服器太久沒有回應，請稍後再試");
        }
        catch (Exception e) when (e is HttpRequestException or IOException or ObjectDisposedException or InvalidOperationException)
        {
            throw new ApiException("連不上 Sinco 伺服器，請確認它有啟動、網址也正確");
        }

        if ((int)status >= 400)
        {
            if (status == HttpStatusCode.Unauthorized && !path.StartsWith("/api/account/")) SignedOut?.Invoke();
            var detail = ReadDetail(Encoding.UTF8.GetString(body));
            if (status == HttpStatusCode.InternalServerError)
            {
                // 沒被攔截的程式錯誤：原文可能是一大段英文，只留第一行的開頭方便查問題。
                var line = (detail ?? "").Split('\n')[0];
                throw new ApiException($"Sinco 執行時出錯了，請看伺服器的紀錄\n（{(line.Length > 90 ? line[..90] + "…" : line)}）", 500);
            }
            throw new ApiException(string.IsNullOrEmpty(detail) ? $"伺服器回報錯誤（{(int)status}）" : detail, (int)status);
        }
        return body;
    }

    async Task<T> Send<T>(HttpMethod method, string path, HttpContent? content = null, TimeSpan? timeout = null, CancellationToken stop = default)
    {
        var body = Encoding.UTF8.GetString(await Fetch(method, path, content, timeout, stop));
        try
        {
            return JsonSerializer.Deserialize<T>(body, Json) ?? throw new JsonException();
        }
        catch (JsonException)
        {
            throw new ApiException(body.TrimStart().StartsWith('<')
                ? "這個網址有回應，但不是 Sinco 伺服器"
                : "伺服器回傳的資料格式看不懂，App 和伺服器版本可能不同");
        }
    }

    static string? ReadDetail(string body)
    {
        try
        {
            using var doc = JsonDocument.Parse(body);
            return doc.RootElement.ValueKind == JsonValueKind.Object
                && doc.RootElement.TryGetProperty("detail", out var d) && d.ValueKind == JsonValueKind.String ? d.GetString() : null;
        }
        catch (JsonException)
        {
            return null;
        }
    }

    static StringContent Body(object value) => new(JsonSerializer.Serialize(value, Json), Encoding.UTF8, "application/json");

    sealed record Health(string Status);
    sealed record Features(string[] Routes);

    public async Task CheckHealth()
    {
        if ((await Send<Health>(HttpMethod.Get, "/api/health")).Status != "ok")
            throw new ApiException("這個網址有回應，但不是 Sinco 伺服器");
    }

    /// <summary>現在登入的人；Role 是 null 代表要先登入。</summary>
    public async Task<Account> Session()
    {
        try
        {
            return await Send<Account>(HttpMethod.Get, "/api/account/session");
        }
        catch (ApiException e) when (e.Status == 404)
        {
            return new("admin"); // 還沒有登入功能的舊伺服器
        }
    }

    public Task<Account> Login(string name, string password) =>
        Send<Account>(HttpMethod.Post, "/api/account/login", Body(new { Username = name, Password = password }));
    public Task Logout() => Send<JsonElement>(HttpMethod.Post, "/api/account/logout");

    /// <summary>伺服器有哪些路由。舊版伺服器沒有這支 API，就只當作有基本功能。</summary>
    public async Task<HashSet<string>> Routes()
    {
        try
        {
            return [.. (await Send<Features>(HttpMethod.Get, "/api/features")).Routes];
        }
        catch (ApiException e) when (e.Status == 404)
        {
            return ["/api/chat", "/api/detect", "/api/notifications"];
        }
    }

    public Task<CommandCatalog> Commands() => Send<CommandCatalog>(HttpMethod.Get, "/api/commands");

    public Task<ChatReply> Chat(string message, string? conversationId, string mode, string persona, CancellationToken stop) =>
        Send<ChatReply>(HttpMethod.Post, "/api/chat",
            Body(new { Message = message, ConversationId = conversationId, ForceMode = mode, Persona = persona }), Long, stop);

    public Task<Conversation[]> Conversations() => Send<Conversation[]>(HttpMethod.Get, "/api/conversations");
    public Task<Conversation> CreateConversation() => Send<Conversation>(HttpMethod.Post, "/api/conversations");

    public async Task<StoredMessage[]> LoadMessages(string id)
    {
        var data = await Send<Dictionary<string, JsonElement>>(HttpMethod.Get, $"/api/conversations/{id}");
        try
        {
            return data["messages"].Deserialize<StoredMessage[]>(Json) ?? [];
        }
        catch (Exception e) when (e is JsonException or KeyNotFoundException)
        {
            throw new ApiException("這段對話的紀錄讀不出來");
        }
    }

    public Task Rename(string id, string title) => Send<JsonElement>(HttpMethod.Patch, $"/api/conversations/{id}", Body(new { Title = title }));
    public Task ClearMessages(string id) => Send<JsonElement>(HttpMethod.Post, $"/api/conversations/{id}/clear");
    public Task Delete(string id) => Send<JsonElement>(HttpMethod.Delete, $"/api/conversations/{id}");

    public async Task<DetectionResult> Detect(byte[] image, double conf = .15)
    {
        var file = new ByteArrayContent(image);
        file.Headers.ContentType = new MediaTypeHeaderValue("application/octet-stream");
        using var form = new MultipartFormDataContent { { file, "frame", "photo.jpg" } };
        var result = await Send<DetectionResult>(HttpMethod.Post, FormattableString.Invariant($"/api/detect?conf={conf}"), form, Long);
        if (result.Error is not null) throw new ApiException("這個檔案不是看得懂的圖片");
        return result with { Detections = [.. result.Detections.Where(d => d is { Box.Length: >= 4 })] };
    }

    sealed record Transcript(string Text);

    /// <summary>16-bit PCM 的 WAV 轉成文字；聽不清楚時是空字串。</summary>
    public async Task<string> Transcribe(byte[] wav, CancellationToken stop)
    {
        var file = new ByteArrayContent(wav);
        file.Headers.ContentType = new MediaTypeHeaderValue("audio/wav");
        using var form = new MultipartFormDataContent { { file, "audio", "voice.wav" } };
        return (await Send<Transcript>(HttpMethod.Post, "/api/voice/transcribe", form, Long, stop)).Text.Trim();
    }

    /// <summary>把文字唸出來，回傳 WAV。</summary>
    public Task<byte[]> Speak(string text, CancellationToken stop) =>
        Fetch(HttpMethod.Post, "/api/voice/speak", Body(new { Text = text }), Long, stop);

    public Task<Usage> Usage() => Send<Usage>(HttpMethod.Get, "/api/usage");
    public Task<GpuInfo> Gpu() => Send<GpuInfo>(HttpMethod.Get, "/api/gpu_info");
    public Task<Notice[]> Notifications() => Send<Notice[]>(HttpMethod.Get, "/api/notifications");
    public Task<Notice[]> MarkNotificationsRead() => Send<Notice[]>(HttpMethod.Post, "/api/notifications/mark_all_read");
}
