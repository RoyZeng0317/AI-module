# pip install sounddevice
"""執行 python tranning/VoiceRecorder.py。空白鍵錄音，Enter 儲存並繼續。"""
import os, time, wave
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from tkinter import messagebox, ttk

import numpy as np
import sounddevice as sd

DATA = Path(__file__).resolve().parents[1] / "data"
RATE, SECONDS = 16000, 5
ROWS = Path(__file__).with_name("voice_prompts.txt").read_text(encoding="utf-8").splitlines()
QUESTIONS = dict(zip(("zh", "en"), zip(*(line.split("|") for line in ROWS), strict=True), strict=True))
SETS = {"languages": "訓練", "languages_val": "驗證", "languages_test": "測試"}


def destination(root, lang, number):
    # 每十題各留一題驗證與測試，避免整個主題只出現在某一組。
    folder = {9: "languages_val", 0: "languages_test"}.get(number % 10, "languages")
    return root / folder / lang / f"voice_{number:03}.wav"


def save_wav(path, samples):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        with wave.open(str(temp), "wb") as out:
            out.setparams((1, 2, RATE, 0, "NONE", ""))
            out.writeframes(samples.astype("<i2").tobytes())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def inputs():
    devices = {}
    apis = sd.query_hostapis()
    for i, dev in enumerate(sd.query_devices()):
        name = " ".join(dev["name"].split())
        api = apis[dev["hostapi"]]["name"]
        if not dev["max_input_channels"] or any(s in name.lower() for s in
                ("立體聲混音", "stereo mix", "音效對應", "音效映射器", "主要音效擷取", "sound mapper", "primary sound capture")):
            continue
        devices[f"{name}  [{api} #{i}]"] = i
    return devices


def audible(samples):
    return np.abs(samples.astype(np.int32)).max(initial=0) >= 100


def read_wav(path):
    with wave.open(str(path), "rb") as audio:
        return np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")


def completed(path):
    if not path.is_file():
        return False
    try:
        samples = read_wav(path)
    except (wave.Error, EOFError, OSError):
        return False
    return samples.size == RATE * SECONDS and audible(samples)


def capture(device):
    samples = sd.rec(RATE * SECONDS, samplerate=RATE, channels=1, dtype="int16",
                     device=device, blocking=True)
    if not audible(samples):
        raise ValueError("錄音接近靜音。請確認輸入裝置、麥克風開關與音量，再重新錄製。")
    return samples


def listen(samples, path):
    if samples is None:
        samples = read_wav(path)
    sd.play(samples, RATE, blocking=True)


class Recorder:
    def __init__(self, root, data=DATA):
        self.root, self.data = root, data
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.lang, self.samples, self.busy = "zh", None, False
        self.closing = False
        root.title("Sinco  |  語種錄音室")
        root.configure(bg="#f1f5fb")
        root.minsize(700, 510)
        root.option_add("*Font", "{Microsoft JhengHei UI} 11")
        panel = tk.Frame(root, bg="white", padx=30, pady=24)
        panel.pack(fill="both", expand=True, padx=20, pady=20)
        def label(size, color="#132742"):
            return tk.Label(panel, font=("Microsoft JhengHei UI", size, "bold"),
                            fg=color, bg="white")
        def button(parent, title, command, primary=False):
            b = tk.Button(parent, text=title, command=command, relief="flat", bd=0,
                          bg="#165bd7" if primary else "#edf3fc",
                          fg="white" if primary else "#143568", padx=14, pady=10,
                          activebackground="#c6dcff", cursor="hand2", takefocus=False)
            b.pack(side="left", padx=4, expand=True, fill="x")
            return b
        top = tk.Frame(panel, bg="white")
        top.pack(fill="x")
        self.progress = label(15)
        self.progress.pack(in_=top, side="left", padx=(0, 24))
        self.languages = [button(top, name, lambda l=lang: self.switch(l))
                          for lang, name in (("zh", "中文"), ("en", "English"))]
        self.bar = ttk.Progressbar(panel, maximum=100)
        self.bar.pack(fill="x", pady=16)
        self.devices = inputs()
        row = tk.Frame(panel, bg="white")
        row.pack(fill="x", pady=(0, 14))
        tk.Label(row, text="錄音來源", bg="white").pack(side="left", padx=6)
        self.source = ttk.Combobox(row, values=list(self.devices), state="readonly")
        self.source.pack(side="left", fill="x", expand=True)
        self.source.set("請選擇麥克風" if self.devices else "未找到輸入裝置，請連接後重開")
        self.source.bind("<<ComboboxSelected>>", lambda event: root.focus_set())
        self.info = label(11, "#165bd7")
        self.info.pack()
        self.prompt = label(22)
        self.prompt.configure(wraplength=590)
        self.prompt.pack(expand=True, pady=16)
        self.status = label(11, "#475d78")
        self.status.pack(pady=8)
        self.timer = ttk.Progressbar(panel, maximum=SECONDS)
        self.timer.pack(fill="x", pady=(0, 16))
        controls = tk.Frame(panel, bg="white")
        controls.pack(fill="x")
        self.prev = button(controls, "上一題", lambda: self.move(-1))
        self.record = button(controls, "開始錄音", self.start, True)
        self.play = button(controls, "試聽", self.preview)
        self.save = button(controls, "儲存並繼續", self.commit, True)
        self.next = button(controls, "下一題", lambda: self.move(1))
        hint = label(10, "#536985")
        hint.configure(text="空白鍵錄音   ·   Enter 儲存   ·   左右鍵換題   ·   5 秒自動停止")
        hint.pack(pady=(18, 0))
        for key, btn in (("space", self.record), ("Return", self.save),
                         ("Left", self.prev), ("Right", self.next)):
            root.bind(f"<{key}>", lambda event, b=btn: b.invoke())
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.switch("zh")

    def discard(self):
        return self.samples is None or messagebox.askyesno("尚未儲存", "放棄剛才錄製的音訊？")

    def switch(self, lang):
        if not self.discard():
            return
        self.lang, self.samples = lang, None
        self.paths = [destination(self.data, lang, i) for i in range(1, 101)]
        self.saved = {i for i, path in enumerate(self.paths) if completed(path)}
        self.index = next((i for i in range(100) if i not in self.saved), 0)
        self.refresh()

    def move(self, step):
        if self.discard():
            self.index += step
            self.samples = None
            self.refresh()

    def refresh(self):
        self.source.configure(state="disabled" if self.busy else "readonly")
        i = self.index
        self.path = self.paths[i]
        done = i in self.saved
        pending = self.samples is not None
        self.progress.configure(text=f"{'中文' if self.lang == 'zh' else '英文'}已錄製  {len(self.saved)} / 100")
        self.bar["value"] = len(self.saved)
        self.info.configure(text=f"第 {i + 1:03} 題   /   {SETS[self.path.parent.parent.name]}集   /   {self.path.name}")
        self.prompt.configure(text=QUESTIONS[self.lang][i])
        state = "尚未儲存，可試聽或重錄" if pending else "已儲存，可試聽或重錄" if done else "按空白鍵後，請自然朗讀上方句子"
        if not pending and not done and self.path.exists():
            state = "原檔音量過低或格式異常，請重錄。儲存前會先確認。"
        self.status.configure(text=state)
        self.record.configure(text="重新錄音" if pending or done else "開始錄音")
        for btn, enabled in zip([*self.languages, self.prev, self.record, self.play, self.save, self.next],
                                [self.lang != "zh", self.lang != "en", i > 0, True, pending or done, pending, i < 99]):
            btn.configure(state="normal" if enabled and not self.busy else "disabled")

    def start(self):
        if self.source.get() not in self.devices:
            messagebox.showwarning("錄音來源", "請先在上方選擇麥克風。")
            return
        if self.discard():
            self.run(capture, self.devices[self.source.get()])

    def preview(self):
        self.run(listen, self.samples, self.path)

    def run(self, operation, *args):
        self.busy = True
        self.refresh()
        future = self.pool.submit(operation, *args)
        start = time.monotonic()

        def poll():
            if self.closing:
                return
            if not future.done():
                elapsed = min(SECONDS, time.monotonic() - start)
                self.timer["value"] = elapsed
                action = "錄音中" if operation is capture else "播放中"
                self.status.configure(text=f"{action}   {elapsed:.1f} / {SECONDS} 秒")
                self.root.after(50, poll)
                return
            self.busy = False
            self.timer["value"] = 0
            try:
                result = future.result()
                if operation is capture:
                    self.samples = result
            except (sd.PortAudioError, OSError, ValueError, wave.Error, EOFError) as error:
                messagebox.showerror("音訊操作失敗", str(error))
            finally:
                self.refresh()
        poll()

    def commit(self):
        if self.path.exists() and not messagebox.askyesno("確認重錄", f"替換 {self.path.name} 的原錄音？"):
            return
        try:
            save_wav(self.path, self.samples)
        except OSError as error:
            messagebox.showerror("儲存失敗", str(error))
            return
        self.samples = None
        self.saved.add(self.index)
        for step in range(1, 101):
            candidate = (self.index + step) % 100
            if candidate not in self.saved:
                self.index = candidate
                break
        self.refresh()
        if len(self.saved) == 100:
            self.status.configure(text="本語種已完成 100 題，可以切換語言或回聽。")

    def close(self):
        if self.busy:
            if not messagebox.askyesno("關閉錄音室", "停止音訊並放棄未儲存的錄音？"):
                return
            self.closing = True
            sd.stop()
        elif not self.discard():
            return
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


if __name__ == "__main__":
    window = tk.Tk()
    Recorder(window)
    window.mainloop()
