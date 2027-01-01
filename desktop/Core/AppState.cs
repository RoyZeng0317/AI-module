using System.Text.Json;

namespace Sinco.Core;

public enum LinkState { Connecting, Online, Offline, SignedOut }

public sealed class Settings
{
    public string Server { get; set; } = "http://localhost:8080";
    /// <summary>登入憑證，只用在 Server 這台；過期或登出就清掉。</summary>
    public string Session { get; set; } = "";
    public string ProjectDir { get; set; } = "";
    public string Accent { get; set; } = "薄荷";
    public bool ReduceMotion { get; set; }
    public string Mode { get; set; } = "auto";
    public string Persona { get; set; } = "sinco";
    public bool ControlPreview { get; set; } = true;
    public bool VoiceSpeak { get; set; } = true;
    public bool VoiceAutoSend { get; set; }
}

/// <summary>全 App 共用的狀態：設定、連線、伺服器提供的功能與用量。</summary>
public sealed class AppState
{
    static readonly JsonSerializerOptions Json = new() { WriteIndented = true, RespectNullableAnnotations = true };

    readonly string _path;
    readonly Func<Uri, SincoApi> _factory;

    public AppState(string? settingsPath = null, Func<Uri, SincoApi>? factory = null)
    {
        _path = settingsPath ?? Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData, Environment.SpecialFolderOption.Create), "Sinco", "settings.json");
        _factory = factory ?? (uri => new SincoApi(uri));
        try
        {
            Settings = JsonSerializer.Deserialize<Settings>(File.ReadAllText(_path), Json) ?? new();
        }
        catch (Exception e) when (e is IOException or JsonException or UnauthorizedAccessException)
        {
            Settings = new(); // 第一次啟動，或設定檔壞了：用預設值
        }
        if (!LocalServer.IsProject(Settings.ProjectDir)) Settings.ProjectDir = LocalServer.FindProject(AppContext.BaseDirectory) ?? "";
        Api = Use(SincoApi.ParseServer(Settings.Server) ?? new Uri("http://localhost:8080"));
        Api.Cookie = Settings.Session;
    }

    SincoApi Use(Uri uri)
    {
        var api = _factory(uri);
        api.SignedOut += () =>
        {
            if (api == Api) ShowSignedOut();
        };
        return api;
    }

    void ShowSignedOut()
    {
        (Account, Usage, Gpu, Notices, Link, Api.Cookie) = (null, null, null, [], LinkState.SignedOut, "");
        if (Settings.Session.Length > 0) Update(s => s.Session = "");
        else Changed?.Invoke();
    }

    public async Task Login(string name, string password)
    {
        await Api.Login(name, password);
        Update(s => s.Session = Api.Cookie);
        await Refresh();
    }

    /// <summary>就算伺服器沒回應，這台電腦也要登出。</summary>
    public async Task Logout()
    {
        try
        {
            await Api.Logout();
        }
        catch (ApiException)
        {
        }
        ShowSignedOut();
    }

    public Settings Settings { get; }
    public SincoApi Api { get; private set; }
    public LinkState Link { get; private set; } = LinkState.Connecting;
    /// <summary>登入的人；還不知道或還沒登入時是 null。</summary>
    public Account? Account { get; private set; }
    public string LinkError { get; private set; } = "";
    public HashSet<string> Routes { get; private set; } = [];
    public CommandCatalog Commands { get; private set; } = CommandCatalog.Empty;
    public Usage? Usage { get; private set; }
    public GpuInfo? Gpu { get; private set; }
    public Notice[] Notices { get; private set; } = [];
    public LocalServer Server { get; } = new();

    public event Action? Changed;

    public bool HasRoute(string? route) => route is null || (Link == LinkState.Online && Routes.Contains(route));

    /// <summary>改設定、存檔並通知畫面。</summary>
    public void Update(Action<Settings> change)
    {
        change(Settings);
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(_path)!);
            File.WriteAllText(_path, JsonSerializer.Serialize(Settings, Json));
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // 存不了檔只影響下次啟動，這次照常使用
        }
        Changed?.Invoke();
    }

    /// <summary>先測試再切換；失敗時丟出 <see cref="ApiException"/>，原本的設定不變。</summary>
    public async Task Connect(string input)
    {
        var uri = SincoApi.ParseServer(input) ?? throw new ApiException("網址格式不對，例如 localhost:8080 或 https://名稱.ts.net/AI-Module");
        var next = Use(uri);
        try
        {
            await next.CheckHealth();
        }
        catch
        {
            next.Dispose();
            throw;
        }
        if (uri == Api.BaseUri)
        {
            next.Dispose(); // 同一台，不用換連線，也不會打斷正在進行的對話
        }
        else
        {
            var old = Api;
            Api = next;
            old.Dispose();
            Account = null;
            Settings.Session = ""; // 登入憑證只給原本那台伺服器
        }
        Update(s => s.Server = uri.AbsoluteUri.TrimEnd('/'));
        await Refresh();
    }

    public async Task Refresh()
    {
        var api = Api;
        if (Link == LinkState.Offline)
        {
            Link = LinkState.Connecting;
            Changed?.Invoke();
        }
        Account who;
        try
        {
            who = await api.Session();
            if (api != Api) return;
            if (who.Role is null)
            {
                ShowSignedOut();
                return;
            }
            Account = who;
            var routes = api.Routes();
            var commands = api.Commands();
            await Task.WhenAll(routes, commands);
            if (api != Api) return;
            (Routes, Commands, Link, LinkError) = (await routes, await commands, LinkState.Online, "");
        }
        catch (ApiException e)
        {
            if (api != Api || Link == LinkState.SignedOut && e.Status == 401) return;
            (Link, LinkError) = (LinkState.Offline, e.Message);
            Changed?.Invoke();
            return;
        }
        Changed?.Invoke();
        // 這三項只是輔助資訊，任何一項失敗都不影響連線狀態。
        await Task.WhenAll(
            Optional(api, api.Usage(), v => Usage = v),
            who.Admin ? Optional(api, api.Gpu(), v => Gpu = v) : Task.CompletedTask, // 只有管理員能查
            Optional(api, api.Notifications(), v => Notices = v));
        if (api == Api) Changed?.Invoke();
    }

    public string ErrorLogPath => Path.Combine(Path.GetDirectoryName(_path)!, "error.log");

    public void LogError(Exception error)
    {
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(_path)!);
            File.AppendAllText(ErrorLogPath, $"{DateTime.Now:yyyy-MM-dd HH:mm:ss}\n{error}\n\n");
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
        }
    }

    async Task Optional<T>(SincoApi api, Task<T> task, Action<T> store)
    {
        try
        {
            var value = await task;
            if (api == Api) store(value);
        }
        catch (ApiException)
        {
        }
    }

    public async Task MarkNoticesRead()
    {
        if (Account?.Admin != true || Notices.All(n => n.Read)) return; // 已讀是全站共用的，只有管理員能改
        await Optional(Api, Api.MarkNotificationsRead(), v => Notices = v);
        Changed?.Invoke();
    }
}
