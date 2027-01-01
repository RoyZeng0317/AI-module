namespace Sinco.Core;

/// <summary>
/// 首頁上的一個功能。要接上新功能：在 <see cref="All"/> 填 Page（MainWindow 的頁面名稱）
/// 與它需要的後端路由；伺服器的 GET /api/features 沒列出該路由時，按鈕會鎖住。
/// </summary>
/// <param name="LocalOnly">在這台電腦上執行、不經過伺服器的功能；看專案資料夾裡有沒有程式。</param>
public sealed record Feature(string Title, string Subtitle, string Icon, string Color, string? Page, string? Route = null, bool LocalOnly = false)
{
    public static readonly Feature[] All =
    [
        new("對話", "問問題、聊天、寫程式", "IconChat", "#9FDDB4", "Chat", "/api/chat"),
        new("影像辨識", "拖一張圖進來，找出裡面的東西", "IconVision", "#F3BE73", "Vision", "/api/detect"),
        new("電腦操作", "說出要做的事，看著它動滑鼠", "IconControl", "#84C9F2", "Control", LocalOnly: true),
        new("語音對話", "用說的，也用聽的", "IconVoice", "#F79A86", "Voice", "/api/voice/transcribe"),
    ];

    public bool Unlocked(AppState app) =>
        Page is not null && (LocalOnly ? ScreenControl.Available(app.Settings.ProjectDir) : app.HasRoute(Route));

    /// <summary>鎖住的原因。</summary>
    public string LockReason(AppState app) =>
        Page is null ? $"「{Title}」的電腦版畫面還沒接上"
        : LocalOnly ? "專案資料夾裡還沒有這個功能，更新 AI-module 後就會解鎖"
        : app.Link == LinkState.SignedOut ? "請先到「設定」登入"
        : app.Link != LinkState.Online ? "目前連不上 Sinco 伺服器"
        : $"伺服器還沒有「{Title}」，更新 AI-module 後就會解鎖";
}
