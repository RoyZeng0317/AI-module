"""管理員登入、自訂背景、使用量總覽：權限邊界與壞輸入。"""
import io
import json
import re
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from web.backend import app as backend

admin_gui = backend.admin_gui
PASSWORD = "正確的密碼 1234"
USERNAME = "Roy管理"
SETTINGS = {"background": "color", "color": "#141c2b", "dim": 75, "show_usage": True}
PRIVATE = [("GET", "gui"), ("PUT", "gui"), ("GET", "background"), ("PUT", "background"),
           ("DELETE", "background"), ("GET", "usage")]


class Detector:
    """固定回傳指定類別，代替 NudeNet。"""
    def __init__(self, *labels):
        self.labels = labels

    def detect(self, image):
        return [{"class": label, "score": 0.9} for label in self.labels]


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(admin_gui, "AUTH_PATH", tmp_path / "admin_auth.json")
    monkeypatch.setattr(admin_gui, "SETTINGS_PATH", tmp_path / "admin_gui.json")
    monkeypatch.setattr(admin_gui, "BACKGROUND_PATH", tmp_path / "admin_background.jpg")
    monkeypatch.setattr(backend.usage_store, "USAGE_PATH", tmp_path / "usage.json")
    monkeypatch.setattr(backend.content_guard, "_detector", lambda: Detector())
    admin_gui._sessions.clear()
    admin_gui._login_attempts.clear()
    return tmp_path


@pytest.fixture
def visitor():
    return TestClient(backend.app, raise_server_exceptions=False)


@pytest.fixture
def admin(visitor):
    admin_gui.set_password(USERNAME, PASSWORD)
    assert visitor.post("/api/admin/login", json={"username": USERNAME, "password": PASSWORD}).status_code == 200
    return visitor


def picture(fmt="PNG", size=(64, 32), color=(200, 30, 30), **options):
    output = io.BytesIO()
    Image.new("RGB", size, color).save(output, fmt, **options)
    return output.getvalue()


@pytest.mark.parametrize("method,path", PRIVATE)
def test_visitors_cannot_use_admin_endpoints(visitor, method, path):
    admin_gui.set_password(USERNAME, PASSWORD)
    for cookies in ({}, {admin_gui.COOKIE_NAME: "forged"}):
        client = TestClient(backend.app, cookies=cookies)
        # 本機連線也不例外：反向代理轉進來的外部使用者來源同樣是 127.0.0.1。
        assert client.request(method, f"/api/admin/{path}", json=SETTINGS).status_code == 401


def test_everything_stays_closed_without_a_password(visitor):
    assert visitor.get("/api/admin/session").json() == {"authenticated": False, "configured": False}
    assert visitor.post("/api/admin/login", json={"password": ""}).status_code == 503
    assert visitor.get("/api/admin/usage").status_code == 401


@pytest.mark.parametrize("content", ["", "[]", "{", '{"salt": "", "hash": ""}', '{"salt": 1, "hash": null}'])
def test_broken_password_file_stays_closed(visitor, content):
    admin_gui.AUTH_PATH.write_text(content, encoding="utf-8")
    assert visitor.post("/api/admin/login", json={"password": ""}).status_code == 503


def test_login_cookie_and_logout(admin):
    admin_gui._login_attempts.clear()
    cookie = admin.post("/api/admin/login", json={"username": USERNAME, "password": PASSWORD}).headers["set-cookie"]
    assert "HttpOnly" in cookie and "SameSite=strict" in cookie and "Secure" not in cookie
    https = TestClient(backend.app).post(
        "/api/admin/login", json={"username": USERNAME, "password": PASSWORD}, headers={"X-Forwarded-Proto": "https"})
    assert "Secure" in https.headers["set-cookie"]
    token = admin.cookies[admin_gui.COOKIE_NAME]
    assert admin.get("/api/admin/session").json()["authenticated"]
    admin.post("/api/admin/logout")
    # 登出要讓伺服器端的登入失效，不只是清掉瀏覽器 cookie。
    replay = TestClient(backend.app, cookies={admin_gui.COOKIE_NAME: token})
    assert replay.get("/api/admin/gui").status_code == 401


def test_session_ends_on_expiry_and_password_change(admin, monkeypatch):
    assert admin.get("/api/admin/gui").status_code == 200
    admin_gui.set_password(USERNAME, "another password")
    assert admin.get("/api/admin/gui").status_code == 401
    admin.post("/api/admin/login", json={"username": USERNAME, "password": "another password"})
    assert admin.get("/api/admin/gui").status_code == 200
    now = time.time()
    monkeypatch.setattr(admin_gui.time, "time", lambda: now + admin_gui.SESSION_SEC + 1)
    assert admin.get("/api/admin/gui").status_code == 401


def test_password_guessing_is_limited(visitor):
    admin_gui.set_password(USERNAME, PASSWORD)
    codes = [visitor.post("/api/admin/login", json={"username": USERNAME, "password": "wrong"}).status_code for _ in range(6)]
    assert codes == [401] * 5 + [429]
    assert visitor.post("/api/admin/login", json={"username": USERNAME, "password": PASSWORD}).status_code == 429


def test_login_needs_both_and_does_not_say_which_is_wrong(visitor):
    admin_gui.set_password(USERNAME, PASSWORD)
    replies = []
    for body in ({"username": "other", "password": PASSWORD}, {"username": USERNAME, "password": "wrong"},
                 {"password": PASSWORD}):
        reply = visitor.post("/api/admin/login", json=body)
        replies.append((reply.status_code, reply.text))
    assert replies[0][0] == 401 and replies == [replies[0]] * 3
    admin_gui._login_attempts.clear()
    assert visitor.post("/api/admin/login", json={"username": " ｒＯＹ管理 ", "password": PASSWORD}).status_code == 200
    assert visitor.get("/api/admin/session").json()["username"] == USERNAME
    assert "username" not in TestClient(backend.app).get("/api/admin/session").json()


def test_password_set_before_accounts_existed_still_works(visitor):
    admin_gui.set_password(USERNAME, PASSWORD)
    old = json.loads(admin_gui.AUTH_PATH.read_text(encoding="utf-8"))
    del old["username"]
    admin_gui.AUTH_PATH.write_text(json.dumps(old), encoding="utf-8")
    assert visitor.post("/api/admin/login", json={"password": "wrong"}).status_code == 401
    assert visitor.post("/api/admin/login", json={"password": PASSWORD}).status_code == 200
    assert visitor.get("/api/admin/session").json()["username"] is None

    admin_gui.set_username("roy")  # 密碼不變，但舊的登入失效
    assert visitor.get("/api/admin/gui").status_code == 401
    assert visitor.post("/api/admin/login", json={"password": PASSWORD}).status_code == 401
    assert visitor.post("/api/admin/login", json={"username": "roy", "password": PASSWORD}).status_code == 200


def test_bad_usernames_are_rejected(visitor):
    with pytest.raises(ValueError):
        admin_gui.set_username("roy")  # 還沒有密碼
    for bad in ("", "  ", "a\nb", "x" * 65):
        with pytest.raises(ValueError):
            admin_gui.set_password(bad, PASSWORD)
    assert not admin_gui.AUTH_PATH.exists()
    # 檔案裡的帳號壞掉時要關閉，不能退回只驗證密碼
    admin_gui.set_password(USERNAME, PASSWORD)
    data = json.loads(admin_gui.AUTH_PATH.read_text(encoding="utf-8"))
    for broken in (None, "", 1):
        admin_gui.AUTH_PATH.write_text(json.dumps({**data, "username": broken}), encoding="utf-8")
        assert visitor.post("/api/admin/login", json={"password": PASSWORD}).status_code == 503


def test_password_is_stored_hashed_and_length_checked():
    admin_gui.set_password(USERNAME, PASSWORD)
    assert PASSWORD not in admin_gui.AUTH_PATH.read_text(encoding="utf-8")
    for bad in ("short", "x" * 257):
        with pytest.raises(ValueError):
            admin_gui.set_password(USERNAME, bad)


def test_settings_round_trip(admin):
    assert admin.get("/api/admin/gui").json() == admin_gui.DEFAULT_SETTINGS
    saved = admin.put("/api/admin/gui", json={**SETTINGS, "show_usage": False}).json()
    assert saved == {**SETTINGS, "show_usage": False, "image_version": 0}
    assert admin.get("/api/admin/gui").json() == saved


@pytest.mark.parametrize("change", [
    {"color": "red;} body{display:none"}, {"color": "#141c2b\n"}, {"color": "#fff"}, {"color": None},
    {"background": "url(x)"}, {"dim": 0}, {"dim": 59}, {"dim": 96}, {"dim": 70.5}, {"dim": "75"}, {"dim": True},
    {"show_usage": "yes"},
])
def test_invalid_settings_are_rejected(admin, change):
    assert admin.put("/api/admin/gui", json={**SETTINGS, **change}).status_code == 422
    assert admin.get("/api/admin/gui").json() == admin_gui.DEFAULT_SETTINGS


def test_unreadable_colors_and_missing_image_are_explained(admin):
    bright = admin.put("/api/admin/gui", json={**SETTINGS, "color": "#ffffff"})
    assert bright.status_code == 400 and "太亮" in bright.json()["detail"]
    missing = admin.put("/api/admin/gui", json={**SETTINGS, "background": "image"})
    assert missing.status_code == 400 and "上傳" in missing.json()["detail"]


def test_text_stays_readable_on_every_allowed_background():
    css = (admin_gui.Path(backend.FRONTEND_DIR) / "style.css").read_text(encoding="utf-8")
    assert re.findall(r"--ink: (#\w{6})", css)[-1] == admin_gui.TEXT_COLOR
    worst = round(255 * (1 - admin_gui.MIN_DIM / 100))
    assert admin_gui.contrast(f"#{worst:02x}{worst:02x}{worst:02x}", admin_gui.TEXT_COLOR) >= admin_gui.MIN_CONTRAST
    source = (admin_gui.Path(backend.FRONTEND_DIR) / "ui_admin.py").read_text(encoding="utf-8")
    swatches = re.search(r"ADMIN_COLORS = \((.*?)\n\)", source, re.S).group(1)
    colors = re.findall(r"#[0-9a-f]{6}", swatches)
    assert colors and all(admin_gui.contrast(c, admin_gui.TEXT_COLOR) >= admin_gui.MIN_CONTRAST for c in colors)
    assert f'min="{admin_gui.MIN_DIM}", max="{admin_gui.MAX_DIM}"' in source


@pytest.mark.parametrize("content", ["", "{", "[]", '{"background": "evil"}',
                                     json.dumps({**SETTINGS, "background": "image", "image_version": 5}),
                                     json.dumps({**SETTINGS, "background": "image", "image_version": "x"})])
def test_broken_settings_file_falls_back(admin, content):
    admin_gui.SETTINGS_PATH.write_text(content, encoding="utf-8")
    response = admin.get("/api/admin/gui")
    assert response.status_code == 200 and response.json()["background"] == "default"


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
def test_image_upload_replace_and_delete(admin, fmt):
    gui = admin.put("/api/admin/background", content=picture(fmt)).json()
    assert gui["background"] == "image" and gui["image_version"] > 0
    served = admin.get("/api/admin/background")
    assert served.headers["content-type"] == "image/jpeg" and served.headers["cache-control"] == "no-store"
    assert Image.open(io.BytesIO(served.content)).size == (64, 32)
    time.sleep(0.002)
    assert admin.put("/api/admin/background", content=picture(color=(0, 0, 9))).json()["image_version"] > gui["image_version"]
    # 切到純色再切回圖片，不需要重新上傳。
    assert admin.put("/api/admin/gui", json=SETTINGS).json()["image_version"] > 0
    assert admin.put("/api/admin/gui", json={**SETTINGS, "background": "image"}).json()["background"] == "image"
    assert admin.delete("/api/admin/background").json()["background"] == "default"
    assert admin.get("/api/admin/background").status_code == 404


def test_uploaded_photo_is_resized_rotated_and_loses_metadata(admin):
    exif = Image.Exif()
    exif[0x0112] = 6  # 手機直拍：像素是橫的，靠 EXIF 轉正
    exif[0x010E] = "SECRET-LOCATION"
    admin.put("/api/admin/background", content=picture("JPEG", size=(4000, 3000), exif=exif))
    data = admin.get("/api/admin/background").content
    image = Image.open(io.BytesIO(data))
    assert image.size == (1920, 2560) and not image.getexif() and b"SECRET" not in data


def test_bad_uploads_keep_the_previous_image(admin, isolated):
    before = admin.put("/api/admin/background", content=picture()).json()
    svg = b'<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>'
    for data in (b"", b"not an image", svg, picture()[:60], picture("GIF")):
        assert admin.put("/api/admin/background", content=data).status_code == 400
    assert admin.put("/api/admin/background", content=b"x" * (admin_gui.MAX_IMAGE_BYTES + 1)).status_code == 413
    # 壓縮後很小、解開後很大的圖片。
    bomb = io.BytesIO()
    Image.new("1", (20000, 20000)).save(bomb, "PNG")
    assert len(bomb.getvalue()) < admin_gui.MAX_IMAGE_BYTES
    assert admin.put("/api/admin/background", content=bomb.getvalue()).status_code == 413
    assert admin.get("/api/admin/gui").json() == before
    assert not list(isolated.glob("*.tmp"))


def test_background_is_not_reachable_as_a_static_file(admin, visitor):
    admin.put("/api/admin/background", content=picture())
    for name in ("admin_background.jpg", "admin_auth.json", "admin_gui.json", "admin_gui.py"):
        assert visitor.get(f"/{name}").status_code == 404


def test_usage_summary(admin):
    now = time.time()
    backend.usage_store.USAGE_PATH.write_text(json.dumps({
        "10.0.0.1": [{"ts": now - 10, "chars": 100}, {"ts": now - 7300, "chars": 50}],
        "10.0.0.2": [{"ts": now - 86000, "chars": 900}, {"ts": now + 500, "chars": 7}],
        "10.0.0.3": [{"ts": now - 90000, "chars": 5000}],
    }), encoding="utf-8")
    usage = admin.get("/api/admin/usage").json()
    assert usage["total_chars"] == sum(usage["hours"]) == 1057 and usage["total_requests"] == 4
    assert len(usage["hours"]) == usage["window_hours"] == 24
    assert (usage["hours"][-1], usage["hours"][-3], usage["hours"][0]) == (107, 50, 900)
    assert [c["id"] for c in usage["clients"]] == ["10.0.0.2", "10.0.0.1"]


def test_usage_summary_when_empty_or_broken(admin):
    assert admin.get("/api/admin/usage").json()["clients"] == []
    backend.usage_store.USAGE_PATH.write_text("{", encoding="utf-8")
    assert admin.get("/api/admin/usage").json()["total_chars"] == 0


def test_admin_has_no_limits_but_visitors_do(admin, monkeypatch):
    """同一個來源 IP：管理員不受頻率與字數限制，用量也不能算到一般使用者頭上。"""
    monkeypatch.setattr(backend, "smart_reply_traced", lambda *a, **k: ("t", "好"))
    monkeypatch.setattr(backend.session_store, "record_turn", lambda *a, **k: None)
    monkeypatch.setattr(backend, "CHAT_RATE_LIMIT", 2)
    monkeypatch.setattr(backend.usage_store, "USAGE_CHAR_LIMIT", 10)
    backend._chat_request_log.clear()
    ask = lambda: admin.post("/api/chat", json={"message": "你好嗎今天"})
    assert [ask().status_code for _ in range(6)] == [200] * 6
    with admin.websocket_connect("/ws/live") as ws:
        for _ in range(4):
            ws.send_json({"type": "ask", "text": "你好"})
            while (event := ws.receive_json())["type"] not in ("answer", "error"):
                pass
            assert event["type"] == "answer"
    assert admin.get("/api/usage").json()["unlimited"] is True
    (row,) = admin.get("/api/admin/usage").json()["clients"]
    assert row["id"] == "管理員" and row["unlimited"] and row["chars"] == 6 * 6 + 4 * 3

    admin.post("/api/admin/logout")
    admin.post("/api/account/register", json={"username": "小明", "password": "password-1"})
    assert admin.get("/api/usage").json() == {"chars_used": 0, "unlimited": False, "char_limit": 10, "window_hours": 24}
    assert [ask().status_code for _ in range(3)] == [200, 200, 429]
    backend._chat_request_log.clear()
    assert "字數使用上限" in ask().json()["detail"]
    admin.cookies.set(admin_gui.COOKIE_NAME, "forged")
    assert ask().status_code == 429
    backend._chat_request_log.clear()


def test_private_files_are_ignored_by_git():
    root = Path(backend.PROJECT_ROOT_DIR)
    assert "memory/admin_*" in (root / ".gitignore").read_text(encoding="utf-8").splitlines()


@pytest.mark.parametrize("labels,blocked", [
    ([], False),
    (["MALE_BREAST_EXPOSED", "BELLY_EXPOSED", "FACE_MALE", "ARMPITS_EXPOSED"], False),  # 男性腹肌／赤膊
    (["FACE_FEMALE", "FEMALE_BREAST_COVERED", "BELLY_EXPOSED"], False),  # 一般穿著、泳裝
    (["FEMALE_BREAST_EXPOSED"], True), (["FEMALE_GENITALIA_EXPOSED"], True),
    (["BUTTOCKS_EXPOSED", "FACE_FEMALE"], True), (["BUTTOCKS_EXPOSED", "FACE_MALE"], False),
    (["FACE_MALE", "MALE_BREAST_EXPOSED", "FEMALE_BREAST_EXPOSED"], True),
])
def test_content_rule(labels, blocked):
    assert backend.content_guard.is_blocked(set(labels)) is blocked


def _see(client, path):
    return client.post("/api/chat", json={"message": f"/see {path}"}).json()["reply"]


@pytest.fixture
def photo(tmp_path, monkeypatch):
    monkeypatch.setattr(backend, "detect_photo", lambda image, conf: [{"label": "person"}])
    monkeypatch.setattr("lib.components.see_image.see_image", lambda arg: "辨識結果")
    backend._chat_request_log.clear()
    path = tmp_path / "photo.png"
    path.write_bytes(picture())
    return path


@pytest.mark.parametrize("broken", [False, True])
def test_admin_images_are_blocked_everywhere(admin, photo, monkeypatch, broken):
    def detector():
        if broken:
            raise ImportError("nudenet")
        return Detector("FEMALE_BREAST_EXPOSED")

    guard = backend.content_guard
    monkeypatch.setattr(guard, "_detector", detector)
    reason = guard.UNAVAILABLE_MESSAGE if broken else guard.BLOCKED_MESSAGE
    frame = {"frame": ("a.png", photo.read_bytes(), "image/png")}
    assert admin.post("/api/detect", files=frame).json() == {
        "detections": [], "width": 64, "height": 32, "error": reason}
    with admin.websocket_connect("/ws/detect") as ws:
        ws.send_bytes(photo.read_bytes())
        assert ws.receive_json()["error"] == reason
    assert _see(admin, photo) == _see(admin, f'"{photo}"') == reason
    upload = admin.put("/api/admin/background", content=photo.read_bytes())
    assert upload.status_code == 400 and upload.json()["detail"] == reason
    assert not admin_gui.BACKGROUND_PATH.exists()


def test_rule_only_applies_to_admins_and_lets_shirtless_men_through(admin, photo, monkeypatch):
    frame = {"frame": ("a.png", photo.read_bytes(), "image/png")}
    monkeypatch.setattr(backend.content_guard, "_detector", lambda: Detector("MALE_BREAST_EXPOSED", "BELLY_EXPOSED"))
    assert admin.post("/api/detect", files=frame).json()["detections"] and _see(admin, photo) == "辨識結果"
    monkeypatch.setattr(backend.content_guard, "_detector", lambda: Detector("FEMALE_BREAST_EXPOSED"))
    visitor = TestClient(backend.app)
    visitor.post("/api/account/register", json={"username": "小明", "password": "password-1"})
    assert visitor.post("/api/detect", files=frame).json()["detections"]


def test_real_detector_accepts_ordinary_photos(monkeypatch):
    nudenet = pytest.importorskip("nudenet")
    ultralytics = pytest.importorskip("ultralytics")
    detector, seen = nudenet.NudeDetector(), []

    class Recorder:
        def detect(self, image):
            seen.append(detector.detect(image))
            return seen[-1]

    monkeypatch.setattr(backend.content_guard, "_detector", Recorder)
    assets = Path(ultralytics.__file__).parent / "assets"
    street = backend.cv2.imread(str(assets / "bus.jpg"))
    # 穿西裝的男性近照：紅藍顛倒時會被誤判成女性裸露（見 content_guard.py）。
    man = backend.cv2.imread(str(assets / "zidane.jpg"))[:, 600:1200].copy()
    assert backend.content_guard.block_reason(street) is None
    assert backend.content_guard.block_reason(man) is None
    assert "FACE_MALE" in {item["class"] for item in seen[1]}  # 確認模型真的有在辨識
