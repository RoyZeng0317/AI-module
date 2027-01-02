"""台灣口音的離線語音 —— sinco 回覆預設用的聲音（中文＋英文）。

CLAUDE.md 規則 #06 的顯式例外（同 lib/KokoroTTS.py）：聲音是聯發科（MediaTek
Research）訓練好的開源模型 vits-mr（Apache 2.0），在本機用 CPU 執行，不呼叫雲端，
也不佔顯示卡。2027-01-02 Roy 反映 Kokoro 是中國大陸口音，所以換成這一個。

模型附的發音字典混有大陸讀音（研究 ㄐㄧㄡ、星期 ㄑㄧ、垃圾唸成 la ji），所以這裡
不用它查中文，改用小麥注音（McBopomofo，MIT）的台灣詞庫，再換成模型的音標。

    pip install onnxruntime pypinyin opencc-python-reimplemented
    python lib/TaiwanTTS.py --download                  # 約 145 MB，只需一次
    python lib/TaiwanTTS.py --say "你好，我是 sinco"
    python lib/TaiwanTTS.py --say "你好" --speed 0.9 --out hi.wav
"""

import argparse
import os
import re
import shutil
import sys
import threading
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.KokoroTTS import _spell_english, chunks, speakable  # noqa: E402

DEFAULT_CHECKPOINT_DIR = Path(__file__).resolve().parent / "taiwan_tts_checkpoints"
MODEL = "vits-mr-20250709.onnx"
_HF = "https://huggingface.co/MediaTek-Research/vits-mr-20250709/resolve/c5a575209fc8aff088d18e24c97f3110167f2fd7/"
_MCB = "https://raw.githubusercontent.com/openvanilla/McBopomofo/1a76b1976c68812dc641aa1d414138fc537f29d7/Source/Data/"
FILES = {MODEL: _HF + MODEL, "lexicon.txt": _HF + "lexicon.txt", "tokens.txt": _HF + "tokens.txt",
         "BPMFMappings.txt": _MCB + "BPMFMappings.txt", "BPMFBase.txt": _MCB + "BPMFBase.txt"}
SAMPLE_RATE = 22050
SPEED = 0.85             # 模型原本說得太快，放慢一點比較清楚
NOISE, NOISE_W = 0.2, 0.3  # 每次唸法的變化；越小越清楚

# 聯發科的模型是公開的，誰都能用同一個聲音，所以再調成 sinco 自己的音色。口音和唸法不變。
# (音高與共鳴倍率, 語速倍率, 低音增減 dB, 高音增減 dB, 疊音比例)
STYLES = {
    "original": (1.0, 1.0, 0, 0, 0.0),
    "bright": (1.08, 1.03, -1, 2, 0.0),      # 清亮活潑
    "calm": (0.92, 0.96, 2, -1, 0.0),        # 沉穩溫柔
    "sine": (0.86, 1.0, 1, 1, 0.22),         # 中性，帶一點像正弦波疊在一起的共鳴
}
STYLE = "sine"           # 2027-01-02 Roy 選定

_lock = threading.Lock()
_voice = None


def is_ready(checkpoint_dir: str | Path | None = None) -> bool:
    return all((Path(checkpoint_dir or DEFAULT_CHECKPOINT_DIR) / name).exists() for name in FILES)


def download(checkpoint_dir: str | Path | None = None) -> None:
    """先寫成 .part、大小核對無誤才改名，中斷後重跑只會下載缺少的檔案。"""
    root = Path(checkpoint_dir or DEFAULT_CHECKPOINT_DIR)
    root.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        if (root / name).exists():
            continue
        part = root / (name + ".part")
        with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:   # 沒有逾時的話，斷線會永遠卡住
            shutil.copyfileobj(r, f)
            size = int(r.headers.get("Content-Length") or 0)
        if size and not r.headers.get("Content-Encoding") and part.stat().st_size != size:
            raise RuntimeError(f"{name} 下載不完整，請重新執行 --download")
        part.replace(root / name)


# --- 文字 → 台灣讀音 → 模型的音標 ----------------------------------------------

# 從模型附的字典整理出來的注音 → 音標，規則完全一致
_INITIALS = {"ㄅ": "p⁼", "ㄆ": "pʰ", "ㄇ": "m", "ㄈ": "f", "ㄉ": "t⁼", "ㄊ": "tʰ", "ㄋ": "n", "ㄌ": "l", "ㄍ": "k⁼", "ㄎ": "kʰ",
             "ㄏ": "x", "ㄐ": "tʃ⁼", "ㄑ": "tʃʰ", "ㄒ": "ʃ", "ㄓ": "ts`⁼", "ㄔ": "ts`ʰ", "ㄕ": "s`", "ㄖ": "ɹ`", "ㄗ": "ts⁼",
             "ㄘ": "tsʰ", "ㄙ": "s"}
_FINALS = {"": "", "ㄚ": "a", "ㄛ": "wo", "ㄜ": "ə", "ㄝ": "ɛ", "ㄞ": "aɪ", "ㄟ": "eɪ", "ㄠ": "ɑʊ", "ㄡ": "oʊ", "ㄢ": "an",
           "ㄣ": "ən", "ㄤ": "ɑŋ", "ㄥ": "əŋ", "ㄦ": "əɹ`", "ㄧ": "i", "ㄨ": "u", "ㄩ": "ɥ", "ㄧㄚ": "ja", "ㄧㄛ": "jo",
           "ㄧㄜ": "iɛ", "ㄧㄝ": "iɛ", "ㄧㄞ": "ja", "ㄧㄠ": "iɑʊ", "ㄧㄡ": "joʊ", "ㄧㄢ": "jɛn", "ㄧㄣ": "in", "ㄧㄤ": "iɑŋ",
           "ㄧㄥ": "iŋ", "ㄨㄚ": "wa", "ㄨㄛ": "wo", "ㄨㄞ": "waɪ", "ㄨㄟ": "weɪ", "ㄨㄢ": "wan", "ㄨㄣ": "wən", "ㄨㄤ": "uɑŋ",
           "ㄨㄥ": "ʊŋ", "ㄩㄝ": "ɥɛ", "ㄩㄢ": "ɥæn", "ㄩㄣ": "ɥn", "ㄩㄥ": "jʊŋ"}
_TONES = {"ˊ": "↑", "ˇ": "↓↑", "ˋ": "↓", "˙": ""}
_PUNCTUATION = {**dict.fromkeys("，、：；,:;（）()「」《》", ","), **dict.fromkeys("。.\n", "."), "！": "!", "!": "!", "？": "?", "?": "?"}

# 詞庫沒有，或只收了平常沒人這樣唸的字典音
_READINGS = {"暴露": "ㄅㄠˋ ㄌㄨˋ"}
# 唸法由 Roy 指定：sinco ＝ 數學的 sin（同 sine）＋ cos 去掉字尾的 s
_WORDS = {"sinco": "sˈaɪnkoʊ", "cos": "kˈoʊsaɪn", "sin": "sˈaɪn"}

_SAY_AS = {"pytorch": "pie torch", "wifi": "why fie", "iphone": "eye phone"}


def _sounds(bopomofo: str) -> str:
    """ㄙㄜˋ → sə↓"""
    tone = _TONES.get(bopomofo[-1], "→")
    body = bopomofo.strip("ˊˇˋ˙")
    initial = body[0] if body[0] in _INITIALS else ""
    final = body[len(initial):]
    if not final:                                   # ㄓㄔㄕㄖ／ㄗㄘㄙ 單獨成音
        return _INITIALS[initial] + ("ɹ" if initial in "ㄗㄘㄙ" else "ɹ`") + tone
    if final == "ㄛ" and not initial:
        return "o" + tone
    return _INITIALS.get(initial, "") + _FINALS[final] + tone


def _plain(word: str, readings: list[str], i: int) -> bool:
    """台灣很少唸輕聲（東西、朋友都唸本調），除了詞尾和疊字。"""
    return readings[i][-1] != "˙" or word[i] in "子們的了嗎呢吧啊著麼" or (i > 0 and word[i] == word[i - 1])


def _shape(wave: np.ndarray, pitch: float, low: float, high: float, double: float) -> np.ndarray:
    """重新取樣讓音高和共鳴一起移動（長度由語速補回來），同時調整高低音。"""
    if (pitch, low, high, double) == (1.0, 0, 0, 0.0):
        return wave
    size = round(len(wave) / pitch)
    spectrum = np.fft.rfft(wave)
    bins = np.zeros(size // 2 + 1, complex)
    keep = min(len(bins), len(spectrum))
    octaves = np.log2(np.maximum(np.arange(keep) * SAMPLE_RATE / size, 20) / 1000)
    gain = np.where(octaves < 0, low * np.minimum(-octaves / 2, 1), high * np.minimum(octaves / 2, 1))
    bins[:keep] = spectrum[:keep] * 10 ** (gain / 20)
    wave = np.fft.irfft(bins, size)
    if double:                                                   # 疊上自己稍微晃動的影子，約慢 14 毫秒
        at = np.arange(size)
        delay = SAMPLE_RATE * (0.014 + 0.0015 * np.sin(2 * np.pi * 0.9 * at / SAMPLE_RATE))
        wave = wave + double * np.interp(at - delay, at, wave, left=0.0)
    return wave


class _Voice:
    def __init__(self, root: Path):
        try:
            import onnxruntime as ort
            from pypinyin import Style, pinyin
        except ImportError as exc:
            raise RuntimeError(f"缺少 {exc.name} 套件，請執行 `pip install onnxruntime pypinyin`。") from exc
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(4, os.cpu_count() or 1)
        self.session = ort.InferenceSession(str(root / MODEL), options, providers=["CPUExecutionProvider"])
        self.ids = {}
        for line in (root / "tokens.txt").read_text(encoding="utf-8").splitlines():
            token, _, number = line.rpartition(" ")
            self.ids[token] = int(number)
        self.english = dict(_WORDS)
        with open(root / "lexicon.txt", encoding="utf-8") as f:
            for line in f:
                if line[0].isascii() and line[0].isalpha():
                    word, _, tokens = line.rstrip().partition(" ")
                    if word.isascii() and not tokens.endswith("*"):      # * 是模型自己也不會唸的字
                        self.english.setdefault(word.lower(), tokens.replace(" ", ""))
        self.words: dict[str, list[list[str]]] = {}
        with open(root / "BPMFMappings.txt", encoding="utf-8") as f:
            for line in f:
                word, *readings = line.split()
                if len(word) == len(readings) > 1:
                    self.words.setdefault(word, []).append(readings)
        self.words.update({word: [text.split()] for word, text in _READINGS.items()})
        self.longest = max(map(len, self.words))
        self.characters: dict[str, list[str]] = {}
        with open(root / "BPMFBase.txt", encoding="utf-8") as f:
            for line in f:
                fields = line.split()
                if len(fields) > 3 and len(fields[0]) == 1:
                    self.characters.setdefault(fields[0], []).append(fields[1])
        self.guess = lambda run: [p[0] for p in pinyin(run, style=Style.BOPOMOFO, errors=lambda s: [[""] for _ in s])]

    def read(self, run: str) -> list[list[str]]:
        """一串中文字的台灣注音，一個詞一組。先切成最少的詞，同一個詞有幾種讀音時用前後文猜。"""
        best: list[tuple[int, int]] = [(0, 0)]                   # (用了幾個詞, 最後一個詞多長)
        for end in range(1, len(run) + 1):
            best.append(min((best[end - size][0] + 1, -size) for size in range(1, min(self.longest, end) + 1)
                            if size == 1 or run[end - size:end] in self.words))
        guess = [g[1:] + "˙" if g.startswith("˙") else g for g in self.guess(run)]
        out: list[str] = []
        starts = {0}
        end = len(run)
        while end:
            start = end + best[end][1]
            word, context = run[start:end], guess[start:end]
            if len(word) == 1:
                known = self.characters.get(word, [])
                if not known or context[0] in known:
                    reading = context
                else:                                            # 大陸讀音，例如「期」ㄑㄧ：找同音不同調的台灣讀音
                    same = [r for r in known if r.strip("ˊˇˋ˙") == context[0].strip("ˊˇˋ˙")]
                    reading = [(same or known)[0]]
            else:
                reading = max(self.words[word], key=lambda r: (sum(_plain(word, r, i) for i in range(len(r))),
                                                               sum(a == b for a, b in zip(r, context))))
            out[:0] = reading
            starts.add(start)
            end = start
        for i, char in enumerate(run[:-1]):                      # 一、不 的變調；數字串、第一 不變
            falling = out[i + 1].endswith("ˋ")
            if char == "不" and falling:
                out[i] = "ㄅㄨˊ"
            elif char == "一" and not (i and run[i - 1] in "第十百千萬零一二三四五六七八九") and run[i + 1] not in "零一二三四五六七八九十月":
                out[i] = "ㄧˊ" if falling or run[i + 1] == "個" else "ㄧˋ"
        words: list[list[str]] = []
        for i, reading in enumerate(out):
            if i in starts:
                words.append([])
            words[-1] += [reading] * bool(reading)
        return words

    def sounds(self, text: str) -> str:
        out = []
        for run in re.findall(r"[\u3400-\u9fff\uf900-\ufaff]+|[A-Za-z']+|[^\w\s]|\n", _spell_english(text, set(self.english), _SAY_AS)):
            if run in _PUNCTUATION:
                out.append(_PUNCTUATION[run])
            elif run[0].isascii():
                out.append(self.english.get(run.lower(), "") + " ")
            else:
                out += ["".join(map(_sounds, word)) + " " for word in self.read(run)]
        return re.sub(r" +([,.!?])", r"\1", "".join(out))       # 訓練時詞和詞之間有空格，唸起來才有停頓

    def say(self, text: str, speed: float, style: str | None = None) -> np.ndarray:
        pitch, pace, low, high, double = STYLES[style or STYLE]
        sounds = self.sounds(text).strip(" ,.")
        if not sounds:
            return np.zeros(0, np.float32)
        if sounds[-1] not in "?!":
            sounds += "."
        ids = [0]
        for token in sounds:
            if token in self.ids:
                ids += [self.ids[token], 0]                      # 訓練時每個音標之間都有空白
        one = lambda value: np.array([value], np.float32)
        wave = self.session.run(None, {
            "x": np.array([ids], np.int64), "x_length": np.array([len(ids)], np.int64), "noise_scale": one(NOISE),
            "length_scale": one(pitch / (speed * pace)), "noise_scale_w": one(NOISE_W), "sid": np.array([0], np.int64)})[0].reshape(-1)
        wave = _shape(wave, pitch, low, high, double)
        loud = np.sqrt(np.mean(wave ** 2)) or 1.0                # 模型的聲音很小，調到一般音量
        return np.clip(wave * (0.09 / loud), -0.98, 0.98).astype(np.float32)


def _get_voice(checkpoint_dir: str | Path | None = None) -> _Voice:
    global _voice
    with _lock:
        if _voice is None:
            if not is_ready(checkpoint_dir):
                raise RuntimeError("台灣口音的聲音尚未下載，請執行 `python lib/TaiwanTTS.py --download`。")
            _voice = _Voice(Path(checkpoint_dir or DEFAULT_CHECKPOINT_DIR))
    return _voice


def stream(text: str, speed: float = SPEED, style: str | None = None):
    """逐句產生 (波形, 取樣率)。"""
    voice = _get_voice()
    for part in chunks(speakable(text)):
        samples = voice.say(part, speed, style)
        if samples.size:
            yield samples, SAMPLE_RATE


def reply_stream(text: str, voice: int | None = None):
    """sinco 回覆用的聲音：台灣口音優先；還沒下載、或指定了 Kokoro 的聲音編號時才用 Kokoro。"""
    if voice is None and is_ready():
        return stream(text)
    from lib import KokoroTTS
    if voice is None and not KokoroTTS.is_ready():
        raise RuntimeError("語音回覆的聲音尚未下載，請執行 `python lib/TaiwanTTS.py --download`。")
    return KokoroTTS.stream(text, voice)


def main():
    ap = argparse.ArgumentParser(description="台灣口音的離線語音（中文＋英文）")
    ap.add_argument("--download", action="store_true", help="下載聲音（約 145 MB，只需一次）")
    ap.add_argument("--say", help="要唸的文字")
    ap.add_argument("--speed", type=float, default=SPEED, help=f"語速，預設 {SPEED}")
    ap.add_argument("--style", choices=STYLES, default=STYLE, help="音色")
    ap.add_argument("--out", type=Path, default=None, help="存成 WAV，不播放")
    args = ap.parse_args()
    if args.download:
        download()
        print(f"下載完成：{DEFAULT_CHECKPOINT_DIR}")
    if not args.say:
        return
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tranning"))
    from syllable_tts import play_stream, save_wav
    try:
        pieces = stream(args.say, args.speed, args.style)
        if args.out:
            pieces = list(pieces)
            if pieces:
                save_wav(np.concatenate([p for p, _ in pieces]), args.out, SAMPLE_RATE)
                print(f"已存成 {args.out}")
        else:
            play_stream(pieces)
    except RuntimeError as exc:
        print(exc)


if __name__ == "__main__":
    main()
