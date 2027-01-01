"""手機即時影像問答：規則層（live_vision）與端點（live_api）。"""

import io
import json
import time
import wave

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from web.backend import app as app_module
import live_api
import live_vision as lv

pytestmark = pytest.mark.usefixtures("as_admin")

client = TestClient(app_module.app)


def _det(label, box, confidence=0.9):
    return {"label": label, "confidence": confidence, "box": box}


def _scene(*detections, image=None):
    memory = lv.SceneMemory()
    memory.add(np.full((300, 600, 3), 128, np.uint8) if image is None else image, list(detections), 0.0)
    return memory.scene(0.0)


def _ask(text, scene):
    return lv.answer(lv.parse(text), scene)


# --- 問題解析 ---

QUESTIONS = """
chat: 你是什麼 | 你是誰 | 你有什麼功能 | 你叫什麼名字 | 台灣有多少人 | 我有一隻狗 | 我有一台車 | 我想買手機 | 手機多少錢 | 推薦一本書 | 幫我寫一首詩 | 講個笑話 | 這個週末有什麼活動 | what is your name | who are you | what is on tv tonight | what's the weather | see you later | tell me about cats | 貓跟狗哪個聰明 | 人生的意義是什麼 | 為什麼天空是藍色 | 書是什麼時候發明的 | 左營在哪裡 | 右腦有什麼功能 | 鳥為什麼會飛 | 蘋果公司在哪 | how do I fix my car | what color is the sky | good morning | 你喜歡什麼顏色 | 你在做什麼 | 貓有幾條腿 | 貓可以吃巧克力嗎 | 人工智慧是什麼 | 你有養貓嗎 | 機器人是什麼 | 哪裡可以買椅子 | how many legs does a cat have | who invented the car
count/person: 教室裡有幾個人 | 這裡總共有多少人 | 現在畫面上有幾個人啊 | 左邊有幾位 | 有幾個人
count/cup: 桌上有幾個杯子 | 幫我數一下有幾個杯子 | 杯子總共有幾個呢
count/book: 桌上有幾本書
where/cell phone: 我的手機放在哪裡 | 手機跑去哪了 | 幫我找一下手機 | 我手機呢 | find my phone | 手機在哪裡 | where is my phone
color/cup: 這個杯子是什麼顏色的 | 杯子的顏色是什麼 | 杯子是紅色的嗎 | what color is my cup | 杯子是什麼顏色
exist/person: 有沒有人在 | 外面有人嗎 | is there anybody | 有看到人嗎 | 沒有人嗎
exist/dog: 旁邊有狗嗎 | 這隻是狗嗎 | 你有看到狗嗎 | can you see the dog | 這是狗嗎 | is there a dog here?
trait: 有幾個女生 | 他是不是男生 | 有小孩嗎 | 他幾歲 | how many women are there | is that a man
color/person: 他穿什麼顏色 | 穿什麼顏色的衣服 | what color is his shirt | 左邊那個女生穿什麼顏色 | 那個人穿什麼顏色的衣服
other_visual: 不是紅色的杯子在哪 | 除了杯子還有什麼 | 這個可以吃嗎 | 他在笑嗎 | 這是什麼牌子 | 有紅色的杯子和藍色的瓶子嗎 | is this safe to eat | 這個杯子好看嗎 | 他在做什麼 | 這東西多少錢
each: 有沒有貓跟狗 | 這是貓還是狗 | is this a cat or a dog | 有狗或貓嗎
what: 這是啥 | 那是什麼啊 | 這個是什麼 | 這些是什麼 | 你現在看到什麼 | 前面有什麼東西呀 | 告訴我這是什麼 | 右下角是什麼 | what's this thing | tell me what you see | what's that | 這什麼 | 這是什麼？ | 画面里有什么 | 我手上拿的是什麼 | what is this?
who: 他是誰 | 左邊的人是誰 | who is that man | 這是誰
read: 這上面寫什麼 | 幫我讀一下 | 招牌上寫了什麼 | what does the sign say | 上面寫什麼 | what does this say
count/cat: 有几只猫? | 貓有幾隻 | How many cats are there
exist/cat: 有沒有貓
color: 這是什麼顏色
count/bottle: 幾瓶水 | how many water bottles are there
"""


@pytest.mark.parametrize("line", QUESTIONS.strip().splitlines(), ids=lambda line: line.split(":")[0])
def test_questions_are_understood(line):
    kind, texts = line.split(": ", 1)
    kind, _, label = kind.partition("/")
    wrong = []
    for text in texts.split(" | "):
        question = lv.parse(text)
        if question.kind != kind or (label and question.label != label):
            wrong.append((text, question.kind, question.label))
    assert not wrong


def test_color_filter_and_side_are_parsed():
    question = lv.parse("左邊有沒有红色的车")
    assert (question.kind, question.label, question.color, question.sides) == ("exist", "car", "red", ("left",))


def test_every_coco_label_has_a_name_that_parses():
    assert len(lv.LABELS) == 80
    for label, (zh, unit, _) in lv.LABELS.items():
        assert lv.parse(f"有沒有{zh}").label == label
        assert lv.parse(f"is there a {label}").label == label


# --- 畫面穩定 ---

def test_single_frame_flicker_is_ignored_and_dropout_is_bridged():
    cat, dog = _det("cat", [0, 0, 100, 100]), _det("dog", [300, 0, 400, 100])
    memory = lv.SceneMemory()
    for i, detections in enumerate([[cat], [cat, dog], [cat], [cat], []]):
        memory.add(np.zeros((300, 600, 3), np.uint8), detections, i * 0.2)
    assert [i.label for i in memory.scene(0.8).items] == ["cat"]


def test_objects_leave_after_the_camera_moves_away():
    memory = lv.SceneMemory()
    memory.add(np.zeros((300, 600, 3), np.uint8), [_det("cat", [0, 0, 9, 9])], 0.0)
    memory.add(np.zeros((300, 600, 3), np.uint8), [], 2.0)
    assert memory.scene(2.0).items == []


def test_old_frames_are_never_used_as_now():
    memory = lv.SceneMemory()
    memory.add(np.zeros((300, 600, 3), np.uint8), [_det("cat", [0, 0, 9, 9])], 0.0)
    assert memory.scene(lv.STALE_SEC + 0.1) is None
    assert "沒有收到鏡頭畫面" in _ask("有沒有貓", None)


# --- 回答 ---

def test_answers_match_the_scene():
    image = np.full((300, 600, 3), 255, np.uint8)
    image[100:200, 0:100] = (0, 0, 220)
    scene = _scene(_det("car", [0, 100, 100, 200]), _det("person", [400, 0, 600, 300]), image=image)
    assert _ask("有幾台車", scene) == "畫面中有 1 台汽車。"
    assert _ask("車子在哪裡", scene) == "汽車在畫面的左邊。"
    assert _ask("車是什麼顏色", scene) == "汽車看起來是紅色。"
    assert _ask("有沒有藍色的車", scene) == "畫面中沒有看到藍色的汽車。"
    assert _ask("右邊有什麼", scene) == "右邊我看到 1 個人。"
    assert _ask("有沒有貓", scene) == "畫面中沒有看到貓。"
    assert _ask("where is the car", scene) == "The car is on the left."
    assert "身分" in _ask("這是誰", scene)


def _three_cups():
    image = np.full((300, 600, 3), 255, np.uint8)
    boxes = [[0, 100, 100, 200], [250, 100, 350, 200], [500, 110, 580, 190]]
    for (x1, y1, x2, y2), color in zip(boxes, [(0, 0, 220), (220, 0, 0), (0, 180, 0)]):
        image[y1:y2, x1:x2] = color
    return _scene(*[_det("cup", box) for box in boxes], image=image)


def test_several_objects_of_the_same_kind():
    scene = _three_cups()
    assert _ask("杯子是什麼顏色", scene) == "有 3 個杯子：左邊的是紅色、正中間的是藍色、右邊的是綠色。"
    assert _ask("what color is the cup", scene) == "I see 3 cups: red on the left, blue in the center and green on the right."
    assert _ask("有幾個紅色的杯子", scene) == "畫面中有 1 個紅色的杯子。"
    assert _ask("how many red cups", scene) == "I see 1 red cup in view."
    assert _ask("杯子在哪", scene) == "有 3 個杯子，在畫面的左邊、正中間、右邊。"
    # 點了右邊那個，就只回答那一個
    assert lv.answer(lv.parse("杯子是什麼顏色"), scene, (0.83, 0.36, 0.97, 0.64)) == "杯子看起來是綠色。"
    assert lv.answer(lv.parse("杯子在哪裡"), scene, (0.83, 0.36, 0.97, 0.64)) == "杯子在畫面的右邊。"


def test_nothing_is_claimed_beyond_what_was_seen():
    scene = _scene(_det("person", [400, 0, 600, 300]), _det("cat", [0, 0, 100, 100]))
    assert _ask("有幾個女生", scene) == "我分不出性別和年齡。畫面中有 1 個人。"
    assert "看畫面還答不出來" in _ask("不是紅色的貓在哪", scene)
    assert _ask("有沒有貓跟狗", scene) == "畫面中有 1 隻貓，沒有看到狗。"
    assert _ask("is this a cat or a dog", scene) == "I see 1 cat and no dog in view."


@pytest.mark.parametrize("bgr,name", [((0, 0, 255), "red"), ((0, 255, 255), "yellow"), ((0, 200, 0), "green"),
                                      ((255, 0, 0), "blue"), ((0, 0, 0), "black"), ((255, 255, 255), "white"),
                                      ((128, 128, 128), "gray"), ((0, 140, 255), "orange"), ((20, 60, 110), "brown"),
                                      ((160, 190, 215), "beige"), ((200, 170, 255), "pink"), ((160, 0, 130), "purple")])
def test_dominant_color(bgr, name):
    assert lv.dominant_color(np.full((60, 60, 3), bgr, np.uint8)) == name


@pytest.mark.parametrize("box", [[-50, -50, -10, -10], [10, 10, 10, 10], [590, 290, 900, 900]])
def test_odd_boxes_do_not_crash(box):
    scene = _scene(_det("cup", box))
    for text in ("杯子是什麼顏色", "杯子在哪裡", "這是什麼顏色", "這是什麼"):
        assert _ask(text, scene)


# --- 端點 ---

@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module.usage_store, "USAGE_PATH", tmp_path / "usage.json")
    app_module._chat_request_log.clear()
    monkeypatch.setattr(app_module, "detect", lambda image, **_: [_det("cat", [0, 0, 60, 60])])
    monkeypatch.setattr(app_module, "smart_reply_traced", lambda text, **_: ("聊天", f"回覆 {text}"))


def _jpeg(width=120, height=80):
    return cv2.imencode(".jpg", np.full((height, width, 3), 90, np.uint8))[1].tobytes()


def _say(ws, text):
    ws.send_text(json.dumps({"type": "ask", "text": text}))
    return ws.receive_json()


def test_frame_then_question():
    with client.websocket_connect("/ws/live") as ws:
        assert "沒有收到鏡頭畫面" in _say(ws, "這是什麼")["text"]
        ws.send_bytes(_jpeg())
        scene = ws.receive_json()
        assert (scene["type"], scene["width"], scene["height"]) == ("scene", 120, 80)
        assert (scene["detections"][0]["name"], scene["detections"][0]["unit"]) == ("貓", "隻")
        reply = _say(ws, "這是什麼")
        assert reply["type"] == "answer" and "1 隻貓" in reply["text"] and reply["lang"] == "zh"
        assert _say(ws, "你好")["text"] == "回覆 你好"


def test_bad_input_keeps_the_connection_alive():
    bomb = io.BytesIO()
    from PIL import Image
    Image.new("L", (9000, 9000)).save(bomb, "JPEG")
    with client.websocket_connect("/ws/live") as ws:
        for data in (b"", b"not an image", b"\xff\xd8broken", _jpeg()[:200], bomb.getvalue(), b"\xff\xd8" + bytes(2_100_000)):
            ws.send_bytes(data)
            assert ws.receive_json()["type"] == "scene"
        for text in ("", "null", "[]", "{", '{"type":"ask"}', '{"type":"ask","text":5}', '{"type":"ask","text":"  "}',
                     '{"type":"ask","text":"貓","target":[0,1]}', '{"type":"ask","text":"貓","target":"x"}',
                     '{"type":"ask","text":"貓","target":[0,0,9,NaN]}',
                     json.dumps({"type": "ask", "text": "貓" * 201})):
            ws.send_text(text)
            assert ws.receive_json()["type"] == "error"
        ws.send_bytes(_jpeg())
        assert ws.receive_json()["detections"]


def test_detector_failure_is_reported(monkeypatch):
    def broken(image, **_):
        raise RuntimeError("secret path")
    monkeypatch.setattr(app_module, "detect", broken)
    with client.websocket_connect("/ws/live") as ws:
        ws.send_bytes(_jpeg())
        assert ws.receive_json()["error"] == "偵測失敗：RuntimeError"


def test_slow_chat_does_not_freeze_the_camera(monkeypatch):
    def slow(text, **_):
        time.sleep(0.6)
        return "聊天", "慢回覆"
    monkeypatch.setattr(app_module, "smart_reply_traced", slow)
    with client.websocket_connect("/ws/live") as ws:
        ws.send_text(json.dumps({"type": "ask", "text": "你好"}))
        ws.send_bytes(_jpeg())
        assert ws.receive_json()["type"] == "scene"
        assert "還在回答" in _say(ws, "你好")["text"]
        assert ws.receive_json()["text"] == "慢回覆"


def test_chat_history_is_passed_on(monkeypatch):
    seen = []
    monkeypatch.setattr(app_module, "smart_reply_traced", lambda text, history=None, **_: (seen.append(history), ("t", "ok"))[1])
    with client.websocket_connect("/ws/live") as ws:
        _say(ws, "你好")
        _say(ws, "再見")
    assert seen == [None, [("你好", "ok")]]


def test_chat_rate_limit_applies(as_user, monkeypatch):
    monkeypatch.setattr(app_module, "CHAT_RATE_LIMIT", 1)
    with client.websocket_connect("/ws/live") as ws:
        assert _say(ws, "你好")["type"] == "answer"
        limited = _say(ws, "你好")
        assert limited["type"] == "error" and "頻繁" in limited["text"]


def test_other_websites_cannot_connect():
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/live", headers={"origin": "https://evil.example"}) as ws:
            ws.receive_json()
    with client.websocket_connect("/ws/live", headers={"origin": "http://testserver"}):
        pass


def test_admin_content_rule_blocks_frame_and_answer(monkeypatch):
    monkeypatch.setattr(live_api, "admin_block_reason", lambda connection, image: "已阻擋")
    with client.websocket_connect("/ws/live") as ws:
        ws.send_bytes(_jpeg())
        scene = ws.receive_json()
        assert scene["detections"] == [] and scene["error"] == "已阻擋"
        assert _say(ws, "這是什麼")["text"] == "已阻擋"


# --- 語音 ---

def _wav(seconds=1.0, width=2):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1); wav.setsampwidth(width); wav.setframerate(16000)
        wav.writeframes(bytes(int(16000 * seconds) * width))
    return buffer.getvalue()


def test_speech_without_a_model_says_so(monkeypatch):
    monkeypatch.setattr(live_api, "speech_ready", lambda: False)
    assert client.get("/api/live/status").json() == {"speech_ready": False}
    response = client.post("/api/live/listen", content=_wav())
    assert response.status_code == 503 and "鍵盤" in response.json()["detail"]


def test_speech_with_a_model(monkeypatch):
    import speech_to_text
    monkeypatch.setattr(live_api, "speech_ready", lambda: True)
    monkeypatch.setattr(speech_to_text, "recognize_waveform", lambda waveform: f"{len(waveform)}")
    assert client.post("/api/live/listen", content=_wav()).json() == {"text": "16000"}
    for bad in (b"", b"junk", _wav(0.05), _wav(16), _wav(1, width=1)):
        assert client.post("/api/live/listen", content=bad).status_code == 400
    assert client.post("/api/live/listen", content=bytes(1_100_000)).status_code == 413
