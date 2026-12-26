"""用假桌面測控制迴圈：會移動的目標、使用者接手、Esc、焦點跑掉。不會動到真的滑鼠鍵盤。"""
import time
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

pytest.importorskip("cv2")
from lib.screen_control.agent import ControlAgent  # noqa: E402
from lib.screen_control.desktop import Window, _Input, unicode_inputs  # noqa: E402
from lib.screen_control.planner import parse  # noqa: E402
from lib.screen_control.vision import TextFinder, _fonts  # noqa: E402

if not _fonts(True):
    pytest.skip("沒有中文字型", allow_module_level=True)
FINDER = TextFinder()
APP = Window(1, "app.exe")


class FakeDesktop:
    TYPE_CHUNK = 1

    def __init__(self, buttons, box=None):
        self.buttons = dict(buttons)  # 標籤 -> (x, y)
        self.box, self.typed = box, ""
        self.pos, self.events = (5, 390), []
        self.window, self.under = APP, APP
        self.on_move = self.on_click = self.on_type = lambda *a: None
        self.on_key = None

    def frame(self):
        image = Image.new("RGB", (640, 400), "#f4f4f4")
        draw, font = ImageDraw.Draw(image), ImageFont.truetype(_fonts(True)[0], 16)
        for label, (x, y) in self.buttons.items():
            draw.text((x, y), label.rstrip("*"), font=font, fill="black")
        if self.box:
            x, y, w, h = self.box
            draw.rectangle((x, y, x + w, y + h), fill="white", outline="black")
            draw.text((x + 4, y + 4), self.typed, font=font, fill="black")
        return np.asarray(image)[:, :, ::-1].copy()

    def capture_loop(self):
        while True:
            yield self.frame(), (0, 0)

    def position(self):
        return self.pos

    def move(self, x, y):
        self.pos = (x, y)
        self.on_move()

    def hit(self):
        for label, (x, y) in self.buttons.items():
            if x - 5 <= self.pos[0] <= x + 90 and y - 5 <= self.pos[1] <= y + 25:
                return label
        return "空白處"

    def click(self, button, count):
        self.events.append(("click", self.hit()))
        self.on_click()

    def scroll(self, amount):
        self.events.append(("scroll", amount))

    def tap(self, keys):
        self.events.append(("keys", keys))

    def type_text(self, text):
        self.typed += text
        self.on_type()

    def listen(self, on_press):
        self.on_key = on_press
        return SimpleNamespace(stop=lambda: None)

    def active_window(self):
        return self.window

    def window_at(self, x, y):
        return self.under


def run(desktop, command, answers=(), **kwargs):
    answers, asked = list(answers), []

    def ask(text, target=None):
        asked.append(text)
        return answers.pop(0) if answers else False
    agent = ControlAgent(desktop, ask, finder=FINDER)
    desktop.agent = agent
    ok, report = agent.run(parse(command), **kwargs)
    return ok, report, asked


def test_click_and_lookalike_labels():
    d = FakeDesktop({"登出": (60, 60), "登入": (200, 60)})
    ok, report, asked = run(d, "點擊 登入")
    assert ok and not asked and d.events == [("click", "登入")], report


def test_preview_never_acts():
    d = FakeDesktop({"傳送": (60, 60)})
    ok, report, asked = run(d, "點擊 傳送，按 Enter", preview=True)
    assert ok and not asked and d.events == [] and d.pos == (5, 390) and "會先問你" in report


def test_risky_click_needs_consent():
    d = FakeDesktop({"刪除": (60, 60)})
    assert not run(d, "點擊 刪除", [False])[0] and d.events == []
    assert run(d, "點擊 刪除", [True])[0] and d.events == [("click", "刪除")]


def test_partial_label_asks_first():
    d = FakeDesktop({"不要儲存": (60, 60)})
    ok, _, asked = run(d, "點擊 要儲", [False])
    assert not ok and len(asked) == 1 and d.events == []


def test_block_stops_the_whole_command():
    d = FakeDesktop({"登入": (60, 60)})
    ok, report, _ = run(d, "點擊 登入，在 密碼 輸入 1234")
    assert not ok and d.events == [] and "密碼" in report


def test_suffix_words_are_only_dropped_as_a_fallback():
    d = FakeDesktop({"複製": (60, 60), "複製連結": (300, 60)})
    assert run(d, "點擊 複製連結")[0] and d.events == [("click", "複製連結")]
    d = FakeDesktop({"登入": (60, 60)})
    ok, _, asked = run(d, "點擊 登入按鈕")
    assert ok and not asked and d.events == [("click", "登入")]
    d = FakeDesktop({"複製": (60, 60)})
    ok, _, asked = run(d, "點擊 複製連結", [False])
    assert not ok and "只找到「複製」" in asked[0] and d.events == []


def test_consent_does_not_carry_over_to_a_different_target():
    d = FakeDesktop({"刪除": (200, 60), "暫存檔": (145, 60)})

    def swap():
        d.buttons = {"刪除": (300, 200), "全部照片": (230, 200)}
    answers = []
    agent = ControlAgent(d, lambda text, target=None: (answers.append(text), swap(), len(answers) == 1)[2], finder=FINDER)
    ok, _ = agent.run(parse("點擊 刪除"))
    assert not ok and len(answers) == 2 and "另一個按鈕" in answers[1] and d.events == []


def test_lookalike_popup_while_moving_asks():
    d = FakeDesktop({"下載": (200, 60), "檔案一": (145, 60)})
    moves = iter(range(1000))

    def popup():
        if next(moves) == 2:
            d.buttons = {"下載": (320, 200)}
            time.sleep(0.15)
    d.on_move = popup
    ok, _, asked = run(d, "點擊 下載", [False])
    assert not ok and asked and d.events == []


def test_old_text_that_moved_is_not_new_text():
    d = FakeDesktop({"會議紀錄": (60, 200)}, box=(100, 96, 260, 28))
    d.type_text = lambda text: d.buttons.update({"會議紀錄": (60, 220)})
    assert "沒認出來" in run(d, "輸入 會議紀錄", [True])[1]


def test_status_bar_moves_away_when_it_hides_the_target():
    d = FakeDesktop({"登入": (60, 60)})
    bar = [(0, 40, 640, 60)]
    agent = ControlAgent(d, lambda *a: False, finder=FINDER, masks=lambda: bar, dodge=bar.clear)
    assert agent.run(parse("點擊 登入"))[0] and d.events == [("click", "登入")]


def test_duplicate_labels_are_not_guessed():
    d = FakeDesktop({"下載": (60, 60), "下載*": (300, 60)})
    ok, report, _ = run(d, "點擊 下載")
    assert not ok and "2 個" in report and d.events == []
    assert run(d, "點擊 第2個 下載")[0] and d.events == [("click", "下載*")]


def test_target_that_moves_while_approaching_is_followed_after_asking():
    d = FakeDesktop({"登入": (60, 60)})
    moves = iter(range(1000))

    def shift():
        if next(moves) == 2:
            d.buttons = {"登入": (400, 200), "登出": (60, 60)}  # 原位換成另一顆按鈕
            time.sleep(0.15)
    d.on_move = shift
    ok, report, asked = run(d, "點擊 登入", [True])
    assert ok and len(asked) == 1 and d.events == [("click", "登入")], report


def test_user_moving_mouse_pauses_then_can_stop():
    d = FakeDesktop({"登入": (400, 60)})
    moves = iter(range(1000))
    d.on_move = lambda: setattr(d, "pos", (300, 300)) if next(moves) == 2 else None
    ok, _, asked = run(d, "點擊 登入", [False])
    assert not ok and d.events == [] and "暫停" in asked[0]


def test_takeover_right_after_click_does_not_click_twice():
    d = FakeDesktop({"登入": (60, 60), "登出": (300, 60)})
    d.on_click = lambda: setattr(d, "pos", (500, 300))
    ok, _, asked = run(d, "點擊 登入，點擊 登出", [True, True])
    assert ok and asked and d.events == [("click", "登入"), ("click", "登出")]


def test_double_esc_stops_and_own_esc_does_not():
    esc = SimpleNamespace(name="esc")
    d = FakeDesktop({"登入": (60, 60)})
    d.on_click = lambda: (d.on_key(esc), d.on_key(esc))
    ok, report, _ = run(d, "點擊 登入，點擊 登入")
    assert not ok and len(d.events) == 1 and "停止" in report

    d = FakeDesktop({"登入": (60, 60)})
    d.tap = lambda keys: (d.events.append(("keys", keys)), d.on_key(esc))
    assert run(d, "按 Esc，按 Esc")[0]


def test_typing_into_box_and_verification():
    d = FakeDesktop({"姓名": (40, 100)}, box=(100, 96, 260, 28))
    ok, report, _ = run(d, "在 姓名 輸入 王小明")
    assert ok and d.typed == "王小明" and "看得到" in report


def test_typing_that_goes_nowhere_is_reported():
    d = FakeDesktop({"姓名": (40, 100)}, box=(100, 96, 260, 28))
    d.type_text = lambda text: None
    ok, report, _ = run(d, "在 姓名 輸入 王小明")
    assert not ok and "沒有任何變化" in report


def test_typing_stops_when_focus_moves():
    d = FakeDesktop({"姓名": (40, 100)}, box=(100, 96, 260, 28))
    d.on_type = lambda: setattr(d, "window", Window(2, "other.exe")) if len(d.typed) == 3 else None
    ok, report, _ = run(d, "在 姓名 輸入 abcdefgh")
    assert not ok and d.typed == "abc" and "焦點" in report


def test_label_without_box_is_not_typed():
    d = FakeDesktop({"姓名": (40, 100)})
    assert not run(d, "在 姓名 輸入 王小明")[0] and d.typed == "" and d.events == []


def test_terminal_and_unknown_windows():
    d = FakeDesktop({"登入": (60, 60)})
    d.under = Window(3, "WindowsTerminal.exe")
    ok, report, _ = run(d, "點擊 登入")
    assert not ok and d.events == [] and "WindowsTerminal" in report
    d.under = None
    assert not run(d, "點擊 登入", [False])[0] and d.events == []
    d.window = Window(3, "cmd.exe")
    assert not run(d, "輸入 dir")[0] and d.typed == ""


def test_capture_failure_and_blank_screen_are_reported():
    d = FakeDesktop({})
    d.frame = lambda: np.zeros((400, 640, 3), np.uint8)
    assert "空白" in run(d, "點擊 登入")[1]

    def broken():
        raise OSError("no display")
        yield
    d.capture_loop = broken
    assert "無法擷取畫面" in run(d, "點擊 登入")[1]


def test_no_stop_key_means_no_action():
    d = FakeDesktop({"登入": (60, 60)})

    def listen(_):
        raise RuntimeError("hook denied")
    d.listen = listen
    ok, report, _ = run(d, "點擊 登入")
    assert not ok and d.events == [] and "Esc" in report


def test_windows_unicode_events_layout():
    import ctypes
    if ctypes.sizeof(ctypes.c_void_p) == 8:
        assert ctypes.sizeof(_Input) == 40  # 跟 Win64 的 INPUT 一樣大，否則 SendInput 會失敗
    assert [(e.u.ki.scan, e.u.ki.flags) for e in unicode_inputs("中")] == [(0x4E2D, 4), (0x4E2D, 6)]
    assert len(unicode_inputs("😀")) == 4


def test_already_visible_text_does_not_count_as_typed():
    d = FakeDesktop({"姓名": (40, 100), "登入": (400, 200)}, box=(100, 96, 260, 28))
    d.type_text = lambda text: setattr(d, "typed", "xxxxxx")  # 打進去的不是要的字，但畫面有變、別處也有「登入」
    ok, report, _ = run(d, "在 姓名 輸入 登入")
    assert ok and "沒認出來" in report


def test_typing_without_named_field_asks_unless_os_says_it_is_an_edit():
    d = FakeDesktop({"登入": (60, 60)}, box=(100, 96, 260, 28))
    ok, _, asked = run(d, "輸入 abc", [False])
    assert not ok and "密碼" in asked[0] and d.typed == ""


def test_scroll_resumes_with_what_is_left():
    d = FakeDesktop({"登入": (60, 60)})
    real = d.scroll

    def scroll(amount):
        real(amount)
        if len(d.events) == 4:
            d.pos = (300, 300)
    d.scroll = scroll
    ok, _, asked = run(d, "往下捲動 10", [True])
    assert ok and asked and len(d.events) == 10


def test_open_never_restarts_after_takeover():
    d = FakeDesktop({"登入": (60, 60)})

    def tap(keys):
        d.events.append(("keys", keys))
        d.window = Window(9, "SearchHost.exe")
    d.tap = tap
    d.on_type = lambda: setattr(d, "pos", (300, 300))
    ok, report, _ = run(d, "開啟 記事本", [True, True, True])
    assert not ok and d.events == [("keys", ("cmd",))] and "接手" in report
    d = FakeDesktop({"登入": (60, 60)})
    d.window = Window(4, "LINE.exe")  # 開始功能表沒打開
    assert not run(d, "開啟 記事本", [True])[0] and d.typed == ""


@pytest.mark.parametrize("command, expected", [("點擊 登入", ("click", "登入")), ("往下捲 1 格", ("scroll", -1))])
def test_pointer_returns_after_the_user_answers_on_the_status_bar(command, expected):
    d = FakeDesktop({"登入": (60, 60)})
    d.under, d.pos, where = None, (300, 200), []
    d.on_click = lambda: where.append(d.pos)
    scroll = d.scroll
    d.scroll = lambda amount: (where.append(d.pos), scroll(amount))

    def ask(text, target=None):
        d.home, d.pos = d.pos, (600, 380)  # 使用者把滑鼠移到狀態列按「允許」
        return True
    agent = ControlAgent(d, ask, finder=FINDER)
    ok, report = agent.run(parse(command))
    assert ok and d.events == [expected] and where == [d.home], report
