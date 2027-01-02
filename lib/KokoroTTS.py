"""Kokoro v1.1-zh —— sinco 語音回覆用的現成離線語音（中文＋英文）。

CLAUDE.md 規則 #06 的顯式例外（同 lib/IndexTTS2.py）：權重是別人訓練好的開源
模型（Apache 2.0，103 種聲音），在本機用 CPU 執行，不呼叫任何雲端 API，也不佔
RTX 4060 的顯存。2026-12-25 使用者表示從零製作聲音成本太高，改找現成方案。

只有自己動手下載後才會啟用；沒下載時 tranning/syllable_tts.py 照舊使用你自己
錄的音節。下載之後唸出回覆不需要網路。

    pip install sherpa-onnx sounddevice
    python lib/KokoroTTS.py --download                  # 約 410 MB，只需一次
    python lib/KokoroTTS.py --say "你好，我是 sinco"
    python lib/KokoroTTS.py --say "你好" --voice 58 --out hi.wav

換聲音：設定環境變數 SINCO_VOICE（0～102；3 起是中文女聲，58 起是中文男聲）。
"""

import argparse
import json
import os
import re
import shutil
import sys
import threading
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = "csukuangfj/kokoro-multi-lang-v1_1"
REVISION = "423bfb9ccd6a66115a76602a9630ffea265ae176"    # 固定版本，避免日後內容被換掉
DEFAULT_CHECKPOINT_DIR = Path(__file__).resolve().parent / "kokoro_checkpoints"
REQUIRED = ["model.onnx", "voices.bin", "tokens.txt", "lexicon-zh.txt", "lexicon-us-en.txt",
            "date-zh.fst", "number-zh.fst", "phone-zh.fst", "espeak-ng-data/phontab"]
DEFAULT_VOICE = 3
MAX_CHUNK = 60           # 一次合成的最多字數；先唸第一句，不用等整段回覆合成完

_model = None
_lock = threading.Lock()


def is_ready(checkpoint_dir: str | Path = DEFAULT_CHECKPOINT_DIR) -> bool:
    return all((Path(checkpoint_dir) / name).exists() for name in REQUIRED)


def download(checkpoint_dir: str | Path = DEFAULT_CHECKPOINT_DIR) -> None:
    """下載固定版本的權重。每個檔案先寫成 .part、大小核對無誤才改名，中斷後
    重跑會接著下載缺少的檔案，不會留下看似完整的壞檔。"""
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)   # 先建立再 resolve()：Windows 上資料夾存在前後結果可能不同
    root = Path(checkpoint_dir).resolve()
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true", timeout=30) as r:
        files = [(f["rfilename"], f["size"]) for f in json.load(r)["siblings"]]

    def fetch(item):
        name, size = item
        target = (root / name).resolve()
        if not target.is_relative_to(root):
            raise RuntimeError(f"不合理的檔案路徑：{name}")
        if target.exists() and target.stat().st_size == size:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{urllib.parse.quote(name)}"
        with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:   # 沒有逾時的話，斷線會永遠卡住
            shutil.copyfileobj(r, f)
        if part.stat().st_size != size:
            raise RuntimeError(f"{name} 下載不完整，請重新執行 --download")
        part.replace(target)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, files))


def _get_model(checkpoint_dir: str | Path = DEFAULT_CHECKPOINT_DIR):
    global _model
    with _lock:
        if _model is None:
            try:
                import sherpa_onnx as so
            except ImportError as exc:
                raise RuntimeError("缺少 sherpa-onnx 套件，請執行 `pip install sherpa-onnx`。") from exc
            if not is_ready(checkpoint_dir):
                raise RuntimeError("Kokoro 語音尚未下載，請執行 `python lib/KokoroTTS.py --download`。")

            def at(*names):
                return ",".join(str(Path(checkpoint_dir) / n) for n in names)

            kokoro = so.OfflineTtsKokoroModelConfig(
                model=at("model.onnx"), voices=at("voices.bin"), tokens=at("tokens.txt"),
                data_dir=at("espeak-ng-data"), lexicon=at("lexicon-us-en.txt", "lexicon-zh.txt"))
            _model = so.OfflineTts(so.OfflineTtsConfig(
                model=so.OfflineTtsModelConfig(kokoro=kokoro, num_threads=min(4, os.cpu_count() or 1)),
                rule_fsts=at("date-zh.fst", "number-zh.fst", "phone-zh.fst")))
    return _model


# --- 文字整理 ----------------------------------------------------------------

def _to_simplified(text: str) -> str:
    """發音字典是簡體的，繁體先轉換（只影響發音查詢，不影響畫面文字）。"""
    try:
        from opencc import OpenCC
    except ImportError:
        return text
    return OpenCC("t2s").convert(text)


_SAY_AS = {"sinco": "sine co", "pytorch": "pie torch", "wifi": "why fie", "iphone": "eye phone"}          # 字典沒有的名字，用唸起來相近的英文字代替
_english: set[str] | None = None


def _load_english(checkpoint_dir: str | Path) -> set[str]:
    global _english
    if _english is None:
        with open(Path(checkpoint_dir) / "lexicon-us-en.txt", encoding="utf-8") as f:
            _english = {line.split(" ", 1)[0].lower() for line in f}
    return _english


def _spell_english(text: str, known: set[str], say_as: dict[str, str] | None = None) -> str:
    """模型會直接跳過發音字典沒有的英文字（連「sinco」都不唸），所以先換成唸得
    出來的寫法：字典有的照唸；PyTorch 拆成 py torch；GUI、LED 等拆成字母。"""
    names = _SAY_AS if say_as is None else say_as

    def one(word: str) -> str:
        low = word.lower()
        if low in names:
            return names[low]
        if word.isupper() and 2 <= len(word) <= 3:
            return " ".join(low)
        if low in known:
            return low
        for i in range(len(low) - 2, 1, -1):
            if low[:i] in known and low[i:] in known:
                return f"{low[:i]} {low[i:]}"
        return " ".join(low)
    return re.sub(r"[A-Za-z]+(?:'[a-z]+)?", lambda m: f" {one(m.group())} ", text)


def _read_numbers(text: str) -> str:
    tranning = str(Path(__file__).resolve().parents[1] / "tranning")
    if tranning not in sys.path:
        sys.path.append(tranning)
    from pinyin_units import read_numbers
    return read_numbers(text)


def speakable(text: str) -> str:
    """把聊天回覆變成適合唸的文字：程式碼、網址、Markdown 符號、表情符號不唸；
    英文字的處理見 _spell_english()。"""
    text = re.sub(r"```.*?(```|$)", "。程式碼請看畫面。", text, flags=re.S)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://[^\s，。；、）)]+", "網址", text)
    text = re.sub(r"^\s*(?:[#>]+|[-*+])\s+", "", text, flags=re.M)
    text = re.sub(r"[*`~|]+", "", text)
    text = re.sub(r"(?<![A-Za-z])C\+\+", "C 加加", text)
    text = re.sub(r"(?<![A-Za-z])C#", "C sharp", text)
    text = _read_numbers(text)
    text = "".join(c for c in text if c.isalnum() or c.isspace() or c in "，。！？、；：,.!?;:'（）()「」《》")
    return re.sub(r"[ \t]+", " ", text).strip()


def chunks(text: str) -> list[str]:
    """依句子切開，過長的再依逗號、最後依字數切。沒有字可唸的段落丟掉。"""
    out = []
    for sentence in re.split(r"(?<=[。！？!?；;])|(?<=\.)\s+|\n+", text):
        while len(sentence) > MAX_CHUNK:
            cut = max(sentence.rfind(p, 0, MAX_CHUNK) for p in "，,、： ") + 1 or MAX_CHUNK
            out.append(sentence[:cut])
            sentence = sentence[cut:]
        out.append(sentence)
    return [s.strip() for s in out if any(c.isalnum() for c in s)]


def parts(text: str) -> list[str]:
    """把一篇回覆分成幾段，一段一段拿去 stream()，邊播邊準備下一段。第一段很短，
    馬上就能開始播；合成約是播放速度的兩倍，所以下一段最多比上一段長一半，
    播完前才來得及準備好。開頭短到要在逗號切開，之後都在句尾切。"""
    out: list[str] = []
    room, sentence_end = 20, True
    for chunk in chunks(speakable(text)):
        for piece in [chunk] if room >= MAX_CHUNK else re.findall(r"[^，,、：]+[，,、：]*|[，,、：]+", chunk):
            if out and len(out[-1]) + len(piece) <= room:
                out[-1] += ("\n" if sentence_end else "") + piece
            else:
                room = 20 if not out else min(MAX_CHUNK, max(room, len(out[-1]) * 3 // 2))
                out.append(piece)
            sentence_end = False
        sentence_end = True
    return [part for part in out if any(c.isalnum() for c in part)]


# --- 合成 -----------------------------------------------------------------------

def _default_voice() -> int:
    try:
        return int(os.environ.get("SINCO_VOICE", DEFAULT_VOICE))
    except ValueError:
        return DEFAULT_VOICE


def stream(text: str, voice: int | None = None, speed: float = 1.0,
           checkpoint_dir: str | Path = DEFAULT_CHECKPOINT_DIR):
    """逐句產生 (波形, 取樣率)。"""
    model = _get_model(checkpoint_dir)
    voice = _default_voice() if voice is None else voice
    if not 0 <= voice < model.num_speakers:
        voice = DEFAULT_VOICE
    for part in chunks(speakable(text)):
        part = _spell_english(part, _load_english(checkpoint_dir))
        audio = model.generate(_to_simplified(part), sid=voice, speed=speed)
        samples = np.asarray(audio.samples, dtype=np.float32)
        if samples.size:
            yield samples, audio.sample_rate


def main():
    ap = argparse.ArgumentParser(description="Kokoro 離線語音（中文＋英文）")
    ap.add_argument("--download", action="store_true", help="下載權重（約 410 MB，只需一次）")
    ap.add_argument("--say", help="要唸的文字")
    ap.add_argument("--voice", type=int, default=None, help="聲音編號 0～102")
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
        pieces = stream(args.say, args.voice)
        if args.out:
            pieces = list(pieces)
            if pieces:
                save_wav(np.concatenate([p for p, _ in pieces]), args.out, pieces[0][1])
                print(f"已存成 {args.out}")
        else:
            play_stream(pieces)
    except RuntimeError as exc:
        print(exc)


if __name__ == "__main__":
    main()
