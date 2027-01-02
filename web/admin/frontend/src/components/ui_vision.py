"""影像辨識：相機即時偵測與單張照片。"""
from pyscript import document, window
from js import console, WebSocket
from pyodide.ffi import create_once_callable, create_proxy
import asyncio
import json as _json
from typing import Any
from ui_config import (
    CAPTURE_WIDTH, DETECT_INTERVAL_MS, DETECT_URL, DETECT_WS_URL, PHOTO_MAX_SIDE, _dom, _state,
)
from ui_icons import ICONS
from ui_markdown import _escape
from ui_dom import _is_admin, _js_opts, _read_api, _why, el, icon_button, toast


def start_camera() -> None:
    video = _dom["video"]
    overlay = _dom["overlay"]
    stage_empty = _dom["stage_empty"]
    toggle_btn = _dom["toggle_btn"]
    results_el = _dom["results"]

    async def _go() -> None:
        try:
            # 跟 _js_opts() 同一個坑：pyodide 把 Python dict 轉成 JS Map，
            # getUserMedia() 是用 constraints.video/constraints.audio 這種
            # 一般物件屬性讀設定，Map 沒有這些屬性，讀出來全部是 undefined，
            # 瀏覽器就會丟 "At least one of audio and video must be
            # requested"——不是使用者真的沒開視訊權限，是這個型別轉換問題。
            stream = await window.navigator.mediaDevices.getUserMedia(_js_opts({
                "video": True, "audio": False,
            }))
        except Exception as exc:
            results_el.textContent = f"相機錯誤：{exc}" if _is_admin() else "打不開相機，請確認有允許這個網頁使用相機"
            return

        if _state["page"] != "vision" or _state["stream"]:
            # 等使用者允許相機的期間已經離開這一頁，或按了兩次：這一份不要用
            for track in stream.getTracks():
                track.stop()
            return
        _clear_photo()
        _state["stream"] = stream
        video.srcObject = stream
        await video.play()
        if _state["stream"] is not stream:
            return  # 畫面還沒開始就離開了，stop_camera() 已經收拾好
        overlay.width = video.videoWidth
        overlay.height = video.videoHeight
        stage_empty.style.display = "none"
        _dom["stage"].classList.add("is-live")
        toggle_btn.innerHTML = f'{ICONS["cameraOff"]}<span>關閉相機</span>'
        toggle_btn.classList.add("is-active")
        _dom["snap_btn"].hidden = False
        results_el.textContent = "準備中…"

        _state["ws_retries"] = 0
        _open_detect_socket(_dom["conf_slider"].value)

        # setInterval 是瀏覽器全域，pyscript 沒有把它塞進頂層命名空間，裸寫
        # `setInterval(...)` 會是 NameError；跟下面 stop_camera() 的
        # window.clearInterval(...) 對齊，一律走 window.。callback
        # capture_and_send 是 async function，JS 的 setInterval 直接呼叫
        # 它只會拿到一個「還沒開始跑」的 coroutine（呼叫 async function
        # 本身不會執行函式內容，要交給事件迴圈排程才會真的跑），所以包一層
        # asyncio.ensure_future() 才能讓它真的執行。
        # 這個 lambda 本身也要用 create_proxy() 包起來——傳給 setInterval 的
        # callback 會被重複呼叫很多次（每 500ms 一次），pyodide 只有在函式
        # 呼叫「當下同步結束前」才保證裸 Python callable 轉成的 borrowed
        # proxy 還活著；setInterval() 這個外層呼叫一返回，那個 borrowed
        # proxy 就被銷毀，之後每次計時器真正觸發都會撞上
        # 「This borrowed proxy was automatically destroyed at the end of a
        # function call」——偵測畫面看起來連上了（顯示「偵測中…」），實際上
        # capture_and_send() 從來沒有真的被呼叫過，物件偵測結果永遠不會更新。
        _state["loop_handle"] = window.setInterval(
            create_proxy(lambda: asyncio.ensure_future(capture_and_send())), DETECT_INTERVAL_MS
        )

    # _go() 是 async function：直接呼叫只會產生一個 coroutine 物件、不會
    # 執行任何內容（跟上面 setInterval 的 callback 是同一個道理）。這裡
    # 呼叫 start_camera() 的是同步的 toggle_camera()（再上一層是
    # addEventListener 的同步 lambda），沒有人會去 await 這個 coroutine，
    # 原本寫法會讓「開啟相機」按鈕點了完全沒反應（相機權限視窗都不會跳出來）
    # ——asyncio.ensure_future() 明確把它排進事件迴圈執行。
    asyncio.ensure_future(_go())


def _open_detect_socket(conf: str | float) -> None:
    """開一條 /ws/detect 連線，相機開著就一直用同一條連線送畫面、收偵測
    結果，取代原本「每一格畫面都重新 fetch 一次 /api/detect」的作法。

    conf 只在連線當下帶一次（見 _detect_ws_url() 的註解），中途拉動信心值
    滑桿不會立即生效，要關掉相機再重開才會用新的值——這是刻意的取捨，
    避免要另外設計一套「同一條連線裡混雜二進位畫面跟文字設定訊息」的協定。
    """
    _state["in_flight"] = False
    ws = WebSocket.new(f"{DETECT_WS_URL}?conf={conf}")
    ws.binaryType = "arraybuffer"

    def _on_open(_evt: Any) -> None:
        _state["ws_ready"] = True
        _dom["results"].textContent = "正在看…"

    def _on_message(evt: Any) -> None:
        if _state["stream"] is None:
            return  # 相機關掉後才到的結果
        _state["in_flight"] = False
        _state["ws_retries"] = 0
        try:
            data = _json.loads(str(evt.data))
        except Exception as exc:
            console.error(f"detect ws parse error: {exc}")
            return

        import time
        t0 = _state.get("last_send_ts")
        if t0 is not None and _is_admin():
            _dom["latency"].textContent = f"{round(time.time() * 1000 - t0)} ms"

        overlay = _dom["overlay"]
        _draw_detections(data, overlay.getContext("2d"), overlay, _dom["results"])

    def _on_close(_evt: Any) -> None:
        if _state["ws"] is not None and _state["ws"] is not ws:
            return  # 已經換成新的連線（例如調整信心值）
        _state["ws_ready"] = False
        _state["ws"] = None
        _state["in_flight"] = False
        if _state["stream"] is None:        # 使用者自己關掉相機
            return
        # 相機還開著但連線斷了（網路不穩、後端重開）：自己接回去，不然畫面會停在舊的框
        _state["ws_retries"] = retries = _state.get("ws_retries", 0) + 1
        if retries > 5:
            _dom["results"].textContent = "連線一直斷掉，請關閉相機再開一次"
            return
        _dom["results"].textContent = "連線中斷，正在重新連線…"
        window.setTimeout(create_once_callable(
            lambda: _open_detect_socket(_dom["conf_slider"].value) if _state["stream"] and _state["ws"] is None else None),
            1000 * retries)

    def _on_error(_evt: Any) -> None:
        console.error("detect ws error")
        _dom["results"].textContent = "偵測連線發生錯誤" if _is_admin() else "畫面中斷了，請關閉相機再開一次"

    ws.addEventListener("open", create_proxy(_on_open))
    ws.addEventListener("message", create_proxy(_on_message))
    ws.addEventListener("close", create_proxy(_on_close))
    ws.addEventListener("error", create_proxy(_on_error))

    _state["ws"] = ws
    _state["ws_ready"] = False


def stop_camera() -> None:
    handle = _state.get("loop_handle")
    if handle is not None:
        window.clearInterval(handle)
        _state["loop_handle"] = None

    ws = _state.get("ws")
    if ws is not None:
        ws.close()
        _state["ws"] = None
        _state["ws_ready"] = False

    stream = _state.get("stream")
    if stream is not None:
        for track in stream.getTracks():
            track.stop()
        _state["stream"] = None

    _dom["overlay"].getContext("2d").clearRect(0, 0, _dom["overlay"].width, _dom["overlay"].height)
    _dom["stage_empty"].style.display = "flex"
    _dom["stage"].classList.remove("is-live")
    _dom["toggle_btn"].innerHTML = f'{ICONS["camera"]}<span>開啟相機</span>'
    _dom["toggle_btn"].classList.remove("is-active")
    _dom["snap_btn"].hidden = True
    _dom["results"].textContent = ""
    _dom["latency"].textContent = ""


def toggle_camera() -> None:
    if _state["stream"]:
        stop_camera()
    else:
        start_camera()


async def _canvas_jpeg(canvas: Any, quality: float) -> Any:
    """把 canvas 編成 JPEG Blob。

    toBlob() 是 callback API，要包成 Promise（pyodide 建構 JS 物件用 `.new(...)`）。
    resolve 會在 executor 返回之後才被呼叫，一般借用代理那時已經銷毀，所以用
    create_once_callable() 讓它活到被呼叫一次為止。"""
    from js import Promise

    return await Promise.new(
        lambda resolve, _reject: canvas.toBlob(create_once_callable(resolve), "image/jpeg", quality))


async def snap_photo() -> None:
    """把相機目前這一格當成照片辨識：即時偵測求快，只認得 80 種東西，照片認得比較多。"""
    video = _dom["video"]
    if not _state["stream"] or not video.videoWidth:
        return
    canvas = document.createElement("canvas")
    canvas.width, canvas.height = video.videoWidth, video.videoHeight
    canvas.getContext("2d").drawImage(video, 0, 0)
    await open_photo(await _canvas_jpeg(canvas, 0.92))


async def capture_and_send() -> None:
    ws = _state.get("ws")
    if ws is None or not _state["ws_ready"] or _state["in_flight"]:
        return
    video = _dom["video"]
    if not video.videoWidth:
        return

    _state["in_flight"] = True
    try:
        cap_canvas = document.createElement("canvas")
        cap_ctx = cap_canvas.getContext("2d")
        scale = CAPTURE_WIDTH / video.videoWidth
        cap_canvas.width = CAPTURE_WIDTH
        cap_canvas.height = round(video.videoHeight * scale)
        cap_ctx.drawImage(video, 0, 0, cap_canvas.width, cap_canvas.height)

        buf = await (await _canvas_jpeg(cap_canvas, 0.7)).arrayBuffer()

        import time
        _state["last_send_ts"] = time.time() * 1000
        ws.send(buf)
    except Exception as exc:
        _state["in_flight"] = False
        _dom["results"].textContent = f"偵測錯誤：{_why(exc)}"


def _draw_detections(data: dict, ctx: Any, overlay: Any, results_el: Any) -> None:
    ctx.clearRect(0, 0, overlay.width, overlay.height)
    if data.get("error"):
        results_el.textContent = "讀不出這張圖片，請換一張" if data["error"] == "could not decode image" else data["error"]
        return
    if not data.get("width") or not data.get("height"):
        return

    sx = overlay.width / data["width"]
    sy = overlay.height / data["height"]
    # 照片的畫布比較大，字和框線跟著放大，縮到畫面上才看得清楚。
    size = max(14, round(overlay.width / 55))
    ctx.lineWidth = max(2, size / 7)
    ctx.font = f"600 {size}px system-ui, sans-serif"
    ctx.textBaseline = "top"

    counts = {}
    for det in data.get("detections", []):
        label = det.get("name") or det["label"]
        counts[label] = counts.get(label, 0) + 1
        x1, y1, x2, y2 = det["box"]
        x, y = x1 * sx, y1 * sy
        w, h = (x2 - x1) * sx, (y2 - y1) * sy

        ctx.strokeStyle = "#84c9f2"
        ctx.strokeRect(x, y, w, h)
        tag = f'{label} {det["confidence"] * 100:.0f}%' if _is_admin() else label
        tw = ctx.measureText(tag).width
        top = max(0, y - size - 6)
        ctx.fillStyle = "#84c9f2"
        ctx.fillRect(x, top, tw + 10, size + 6)
        ctx.fillStyle = "#0c1713"
        ctx.fillText(tag, x + 5, top + 3)

    results_el.innerHTML = ""
    for lbl, n in counts.items():
        chip = el("span", cls="chip", html=f'<span class="dot"></span>{_escape(str(lbl))} × {_escape(str(n))}')
        results_el.appendChild(chip)
    if not counts:
        tip = "，或把信心門檻調低再試。" if _is_admin() else "再試。"
        results_el.textContent = (f"沒有認出畫面裡的東西。換一張清楚、主體大一點的照片{tip}"
                                  if _state["photo"] is not None else "沒有偵測到物件")


def _clear_photo() -> None:
    _state["photo"] = None
    _state["photo_job"] += 1
    _dom["stage"].classList.remove("has-photo")
    _dom["results"].textContent = ""
    overlay = _dom["overlay"]
    overlay.getContext("2d").clearRect(0, 0, overlay.width, overlay.height)
    _dom["stage_empty"].style.display = "flex"


async def open_photo(file: Any) -> None:
    """顯示使用者選的、拖進來的或貼上的圖片，並開始辨識。"""
    if not str(file.type).startswith("image/"):
        toast("這不是圖片檔")
        return
    try:
        bitmap = await window.createImageBitmap(file)
    except Exception:
        toast("讀不出這張圖片，請換成 JPG、PNG 或 WebP")
        return
    if _state["stream"]:
        stop_camera()
    _clear_photo()
    job = _state["photo_job"]
    # 縮到 PHOTO_MAX_SIDE 再上傳：辨識模型本來就會縮圖，手機原圖直接傳只是比較慢。
    scale = min(1, PHOTO_MAX_SIDE / max(bitmap.width, bitmap.height))
    photo, overlay = _dom["photo"], _dom["overlay"]
    for canvas in (photo, overlay):
        canvas.width, canvas.height = max(1, round(bitmap.width * scale)), max(1, round(bitmap.height * scale))
    ctx = photo.getContext("2d")
    ctx.fillStyle = "#fff"  # JPEG 沒有透明，去背圖改用白底
    ctx.fillRect(0, 0, photo.width, photo.height)
    ctx.drawImage(bitmap, 0, 0, photo.width, photo.height)
    bitmap.close()
    _dom["stage"].classList.add("has-photo")
    _dom["stage_empty"].style.display = "none"
    blob = await _canvas_jpeg(photo, 0.92)
    if job == _state["photo_job"]:
        _state["photo"] = blob
        await detect_photo()


async def detect_photo() -> None:
    _state["photo_job"] += 1
    job, blob, stage = _state["photo_job"], _state["photo"], _dom["stage"]
    form = window.FormData.new()
    form.append("frame", blob, "photo.jpg")
    _dom["results"].textContent = "辨識中…（第一次使用要下載模型，會比較久）" if _is_admin() else "正在看這張照片…"
    stage.classList.add("is-busy")
    try:
        resp = await window.fetch(f"{DETECT_URL}?conf={_dom['conf_slider'].value}", _js_opts({"method": "POST", "body": form}))
        data = await _read_api(resp)
        if job == _state["photo_job"]:
            overlay = _dom["overlay"]
            _draw_detections(data, overlay.getContext("2d"), overlay, _dom["results"])
    except Exception as exc:
        if job == _state["photo_job"]:
            _dom["results"].textContent = f"辨識失敗：{_why(exc)}"
    finally:
        if job == _state["photo_job"] or _state["photo"] is None:
            stage.classList.remove("is-busy")


def _on_conf_change(event: Any) -> None:
    """放開滑桿後用新的信心值重新辨識。"""
    if _state["photo"] is not None:
        asyncio.ensure_future(detect_photo())
    elif _state["stream"] and _state["ws"] is not None:
        _state["ws"].close()
        _open_detect_socket(event.target.value)


def _build_vision_page() -> Any:
    """影像辨識：照片（選檔、拖放、貼上）走 POST /api/detect，相機走 /ws/detect 即時串流。"""
    page = el("section", cls="page vision-page", aria_label="影像辨識")
    head = el("div", cls="page-head rise")
    head.appendChild(el("h2", text="影像辨識"))
    head.appendChild(el("p", cls="dim", text="拖一張圖進來、按 Ctrl+V 貼上、選一個檔案，或打開相機"))
    page.appendChild(head)

    grid = el("div", cls="vision-grid rise")
    stage = el("div", id="stage")
    video = el("video", id="video", autoplay="", playsinline="", muted="")
    overlay = el("canvas", id="overlay")
    stage_empty = el("div", cls="stage-empty", id="stageEmpty", html=ICONS["image"])
    stage_empty.appendChild(el("strong", text="把圖片放到這裡"))
    for node in (video, el("canvas", id="photo"), overlay, stage_empty):
        stage.appendChild(node)
    grid.appendChild(stage)

    side = el("div", cls="vision-side")
    picker = el("input", id="photoFile", type="file", accept="image/*")
    picker.hidden = True

    def _on_pick(_event: Any) -> None:
        file = picker.files.item(0)
        if file is not None:
            asyncio.ensure_future(open_photo(file))
        picker.value = ""  # 清掉才能重選同一個檔案

    picker.addEventListener("change", create_proxy(_on_pick))
    side.appendChild(picker)
    side.appendChild(icon_button("image", "選擇圖片", on_click=lambda _: picker.click(), cls="btn-gel"))
    toggle_btn = icon_button("camera", "開啟相機", on_click=lambda _: toggle_camera(), cls="btn-soft", btn_id="toggleBtn")
    side.appendChild(toggle_btn)
    snap_btn = icon_button("image", "拍下來仔細辨識", on_click=lambda _: asyncio.ensure_future(snap_photo()), cls="btn-soft",
                           btn_id="snapBtn")
    snap_btn.hidden = True
    side.appendChild(snap_btn)

    slider = el("input", id="confSlider", type="range", min="0.1", max="0.9", step="0.05", value="0.25" if _is_admin() else "0.35")
    conf_val = el("span", cls="val", text="0.25")
    slider.addEventListener("input", create_proxy(lambda e: setattr(conf_val, "textContent", e.target.value)))
    slider.addEventListener("change", create_proxy(_on_conf_change))
    conf_row = el("label", cls="slider-field")
    conf_row.appendChild(el("span", text="信心門檻"))
    conf_row.appendChild(slider)
    conf_row.appendChild(conf_val)
    if _is_admin():  # 使用者版用固定門檻，不用自己調
        side.appendChild(conf_row)

    result_head = el("div", cls="card-head")
    result_head.appendChild(el("h3", text="辨識結果"))
    latency = el("span", cls="dim", id="latency")
    result_head.appendChild(latency)
    side.appendChild(result_head)
    results = el("div", id="results", aria_live="polite")
    side.appendChild(results)
    grid.appendChild(side)
    page.appendChild(grid)

    def _on_drag(event: Any) -> None:
        event.preventDefault()  # 沒擋掉的話，瀏覽器會直接打開那張圖、離開這個頁面
        stage.classList.toggle("is-drop", event.type == "dragover")

    def _on_drop(event: Any) -> None:
        _on_drag(event)
        file = event.dataTransfer.files.item(0) if event.dataTransfer else None
        if file is not None:
            asyncio.ensure_future(open_photo(file))

    page.addEventListener("dragover", create_proxy(_on_drag))
    page.addEventListener("dragleave", create_proxy(_on_drag))
    page.addEventListener("drop", create_proxy(_on_drop))

    def _on_paste(event: Any) -> None:
        files = event.clipboardData.files if event.clipboardData else None
        if _state["page"] == "vision" and files is not None and files.length:
            event.preventDefault()
            asyncio.ensure_future(open_photo(files.item(0)))

    document.addEventListener("paste", create_proxy(_on_paste))
    _dom.update(stage=stage, video=video, overlay=overlay, stage_empty=stage_empty, toggle_btn=toggle_btn, snap_btn=snap_btn,
                photo=stage.querySelector("#photo"), results=results, latency=latency, conf_slider=slider)
    return page
