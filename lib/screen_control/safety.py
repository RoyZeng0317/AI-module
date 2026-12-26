"""哪些步驟直接禁止、哪些要先問使用者。寧可多問，不做白做的事才需要省。"""
from __future__ import annotations

import re

from .planner import Step

BLOCK, CONFIRM, OK = "block", "confirm", "ok"

# 送出去或刪掉就收不回來、花錢、改權限，或只寫「確定」看不出後果的按鈕
_RISKY = re.compile(
    r"刪|捨棄|丟掉|作廢|移除|清空|清除|永久|銷毀|丟棄|垃圾桶|回收|不要?儲存|不儲存|覆寫|覆蓋|取代|還原|重設|重置|格式化"
    r"|傳送|送出|寄|發送|發佈|發布|發文|張貼|提交|回覆|分享|上傳|邀請|轉寄|撥打|通話"
    r"|付款|付費|支付|買|預訂|預約|訂位|退款|退貨|結帳|下單|訂購|訂閱|轉帳|匯款|捐款|續約|取消訂|儲值"
    r"|安裝|更新|執行|允許|同意|接受|授權|信任|核准|確定|確認|是|好|繼續|登出|離開|退出|退訂|解散|封鎖|拉黑|檢舉|關閉帳|關機|重新啟動|重開|停用|解除"
    r"|\b(?:delete|remove|erase|clear|discard|don'?t save|overwrite|replace|reset|restore|format|trash|empty"
    r"|send|submit|post|publish|reply|share|upload|invite|forward|call|tweet"
    r"|pay|buy|purchase|order|checkout|check out|subscribe|unsubscribe|transfer|donate"
    r"|install|uninstall|update|run|allow|agree|accept|authorize|trust|approve|ok|okay|yes|confirm|continue"
    r"|sign ?out|log ?out|shut ?down|restart|disable|leave|block|proceed|quit|exit|close account|book|reserve|report|merge|push|deploy)\b", re.I)
_RISKY_EXACT = {"是", "好"}  # 單字太常見，只有整個標籤就是它才算
_SECRET = re.compile(r"密碼|密码|口令|通行碼|驗證碼|安全碼|信用卡|卡號|卡片號碼|提款卡|身[分份]證|私鑰|金鑰|助記詞"
                     r"|(?<![a-z])(?:pass ?words?|pass ?codes?|passwd|pwd|pin|otp|cvv2?|cvc|card number|credit card"
                     r"|secret|api key|private key|ssn)(?![a-z])", re.I)

_SAFE_KEYS = {
    ("tab",), ("shift", "tab"), ("esc",), ("up",), ("down",), ("left",), ("right",), ("home",), ("end",),
    ("page_up",), ("page_down",), ("f5",), ("backspace",),
    *(("ctrl", k) for k in "acfzytns0+-="), ("ctrl", "home"), ("ctrl", "end"), ("ctrl", "tab"), ("alt", "left"), ("alt", "right"),
}
_BLOCKED_KEYS = {("cmd", "r"), ("cmd", "x"), ("ctrl", "alt", "delete"), ("ctrl", "alt", "t"), ("cmd", "l")}
_BLOCKED_OPEN = re.compile(r"cmd|command|powers|power s|shell|pwsh|termin|終端|命令|主控台|控制台|bash|wsl|regedit|登錄編輯|registry"
                           r"|shutdown|logoff|format|diskpart|執行|\brun\b|群組原則|gpedit|mmc|sudo", re.I)

# 執行檔／視窗類別名稱（小寫、去掉 .exe）；不比對視窗標題，免得瀏覽 PowerShell 教學也被擋
_BLOCKED_APPS = {
    "windowsterminal", "wt", "openconsole", "conhost", "cmd", "powershell", "powershell_ise", "pwsh", "bash", "wsl", "mintty",
    "regedit", "mmc", "consent", "credentialuibroker", "logonui", "securityhealthui",
    "xterm", "uxterm", "gnome-terminal", "gnome-terminal-server", "konsole", "alacritty", "kitty", "wezterm-gui",
    "keepass", "keepassxc", "1password", "bitwarden",
}


def is_risky_label(label: str) -> bool:
    return any(m.group(0) not in _RISKY_EXACT or label.strip() in _RISKY_EXACT for m in _RISKY.finditer(label))


def is_secret_label(label: str) -> bool:
    return bool(_SECRET.search(label))


def blocked_app(app: str | None) -> bool:
    return (app or "").lower().removesuffix(".exe") in _BLOCKED_APPS


def check_step(step: Step) -> tuple[str, str]:
    """回傳 (判斷, 禁止原因或要問使用者的問題)。只看指令本身；畫面相關的（視窗、標籤不完整）由 agent 在動手前再查。"""
    if step.kind == "type" and is_secret_label(step.target):
        return BLOCK, f"「{step.target}」看起來是密碼或付款資料，請自己輸入"
    if step.kind == "type" and not step.text.strip():
        return CONFIRM, "要打的只有空白。游標如果停在按鈕上，空白會把它按下去，要繼續嗎？"
    if step.kind == "open":
        if _BLOCKED_OPEN.search(step.target) or _BLOCKED_OPEN.search(step.target.replace(" ", "")):
            return BLOCK, f"不開啟終端機或系統管理工具（{step.target}）"
        return CONFIRM, f"要從開始功能表搜尋並開啟「{step.target}」嗎？"
    if step.kind == "keys":
        combo = "+".join(step.keys)
        ordered = tuple(sorted(step.keys[:-1])) + step.keys[-1:]
        if any(ordered == tuple(sorted(b[:-1])) + b[-1:] for b in _BLOCKED_KEYS):
            return BLOCK, f"不使用系統快捷鍵 {combo}"
        if step.keys not in _SAFE_KEYS:
            return CONFIRM, f"要按下 {combo} 嗎？" + ("可能會送出訊息或表單。" if step.keys[-1] == "enter" else "")
    if step.kind == "click" and is_risky_label(step.target):
        return CONFIRM, f"要點擊「{step.target}」嗎？這類按鈕按下去可能無法復原。"
    return OK, ""
