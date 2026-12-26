"""指令拆解與安全規則。不需要桌面，也不會動到滑鼠鍵盤。"""
import pytest

from lib.screen_control import safety
from lib.screen_control.planner import PlanError, parse


def one(command):
    steps = parse(command)
    assert len(steps) == 1, steps
    return steps[0]


@pytest.mark.parametrize("command,kind,target", [
    ("點擊 檔案", "click", "檔案"), ("請幫我點一下登入按鈕", "click", "登入按鈕"), ("點擊 複製連結", "click", "複製連結"), ("click on Save", "click", "Save"),
    ("按 「Delete」", "click", "Delete"), ("等待 下載完成 出現", "wait_for", "下載完成"), ("wait for Done", "wait_for", "Done"),
    ("開啟 記事本", "open", "記事本"), ("點擊 開啟", "click", "開啟"), ("點擊「再試一次」", "click", "再試一次"),
    ('點擊 "另存新檔, 然後關閉"', "click", "另存新檔, 然後關閉"), ("在 檔案 按右鍵", "click", "檔案"),
])
def test_single_steps(command, kind, target):
    step = one(command)
    assert (step.kind, step.target) == (kind, target)


def test_type_forms_keep_text_exactly():
    assert (one('在 搜尋框 輸入 "RTX 4060, 8GB"').target, one('在 搜尋框 輸入 "RTX 4060, 8GB"').text) == ("搜尋", "RTX 4060, 8GB")
    assert one('輸入 "  前後空白 "').text == "  前後空白 "
    assert one("輸入 hello,world").text == "hello,world"
    step = one("type hello into Search")
    assert (step.text, step.target) == ("hello", "Search")


def test_other_kinds():
    assert one("按 Ctrl+Shift+S").keys == ("ctrl", "shift", "s")
    assert one("按 Enter").keys == ("enter",)
    assert one("往下捲動 5").amount == -5
    assert one("scroll up").amount == 3
    assert one("等 2.5 秒").amount == 2.5
    assert one("雙擊 圖片").count == 2
    assert one("右鍵 圖片").button == "right"
    assert one("點擊 第二個 下載").nth == 2


def test_phrases_found_by_independent_tester():
    assert [s.kind for s in parse("在 搜尋 輸入 hello world 並按 Enter")] == ["type", "keys"]
    assert [(s.kind, s.text) for s in parse('在 搜尋 輸入 "abc" 並按 Enter')] == [("type", "abc"), ("keys", "")]
    assert one("在輸入框輸入 abc").target == ""
    assert [one(c).amount for c in ("等待三秒", "等兩秒", "等 1 分鐘", "等半分鐘", "等一下")] == [3, 2, 60, 30, 2]
    for unclear in ("輸入 不要再等了", "輸入 我們再點餐", '輸入 "abc"def'):
        with pytest.raises(PlanError):
            parse(unclear)


@pytest.mark.parametrize("label", ["捨棄變更", "封鎖", "退出群組", "立即付費", "買", "預訂", "Leave", "Block", "Proceed", "關閉帳戶"])
def test_more_risky_labels(label):
    assert safety.is_risky_label(label)


@pytest.mark.parametrize("label", ["Pwd", "PIN碼", "CVV碼", "OTP碼", "卡片號碼", "通行碼", "身份證字號", "passwords", "pass word"])
def test_more_secret_labels(label):
    assert safety.is_secret_label(label)


def test_secret_words_do_not_catch_ordinary_ones():
    assert not any(map(safety.is_secret_label, ["Shipping", "Spin", "Opinion", "搜尋", "Secretary"]))


def test_sequences():
    assert [s.kind for s in parse("點擊 檔案，然後點擊 開啟舊檔；等 1 秒 接著 按 Esc")] == ["click", "click", "wait", "keys"]
    assert [s.target for s in parse("點擊檔案再點擊儲存")] == ["檔案", "儲存"]
    assert [s.target for s in parse("click File then click Open and press Tab")] == ["File", "Open", ""]


@pytest.mark.parametrize("command", [
    "", "   ", "，，", "幫我把報告寫完", "點擊", "點擊 檔案，做點什麼", '輸入 "沒關', "點擊 ！！", "等 9999 秒", "往下捲動 999",
    "開啟 C:\\Windows\\System32\\cmd.exe", "開啟 https://example.com", "點擊 第0個 下載", '輸入 "a\nb"',
    "，".join(["按 Tab"] * 21), "輸入 " + "字" * 2001,
])
def test_unclear_commands_are_refused_whole(command):
    with pytest.raises(PlanError):
        parse(command)


@pytest.mark.parametrize("command,verdict", [
    ("點擊 檔案", "ok"), ("點擊 登入", "ok"), ("按 Tab", "ok"), ("按 Ctrl+C", "ok"), ("往下捲動", "ok"),
    ("點擊 刪除", "confirm"), ("點擊 傳送", "confirm"), ("點擊 立即購買", "confirm"), ("點擊 Send now", "confirm"),
    ("點擊 確定", "confirm"), ("點擊 不要儲存", "confirm"), ("點擊 Don't Save", "confirm"), ("點擊 是", "confirm"),
    ("按 Enter", "confirm"), ("按 空白鍵", "confirm"), ('輸入 " "', "confirm"), ("開啟 PowerPoint", "confirm"), ("按 Delete", "confirm"), ("按 Alt+F4", "confirm"), ("按 Ctrl+V", "confirm"), ("按 Ctrl+Enter", "confirm"),
    ("開啟 記事本", "confirm"),
    ("開啟 PowerShell", "block"), ("開啟 終端", "block"), ("開啟 命令", "block"), ("開啟 powershel", "block"), ("open command prompt", "block"), ("開啟 c m d", "block"), ("開啟 命令提示字元", "block"), ("開啟 shutdown", "block"), ("按 Win+R", "block"), ("按 Alt+Ctrl+Delete", "block"),
    ("在 密碼 輸入 abc", "block"), ("在 Password 輸入 abc", "block"), ("在 信用卡卡號 輸入 1234", "block"),
])
def test_safety_verdicts(command, verdict):
    assert safety.check_step(one(command))[0] == verdict


def test_blocked_apps_compare_program_not_title():
    assert safety.blocked_app("WindowsTerminal.exe") and safety.blocked_app("xterm")
    assert not safety.blocked_app("chrome.exe") and not safety.blocked_app(None)


def test_common_words_are_not_risky():
    assert not any(map(safety.is_risky_label, ["是否顯示格線", "偏好設定", "Settings", "Information", "Borders", "檢視"]))
