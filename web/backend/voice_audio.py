"""語音：錄音轉文字、文字合成聲音、組成 WAV。頻率限制與排隊在 app.py 的路由處理。"""
import io, wave
import numpy as np
from fastapi import HTTPException

MAX_VOICE_SECONDS = 60                    # 檔案小不代表錄音短：取樣率寫很低的檔案，重新取樣後會吃光記憶體


def _transcribe(data: bytes) -> str:
    import speech_to_text as stt
    try:
        with wave.open(io.BytesIO(data)) as wf:
            rate, seconds = wf.getframerate(), wf.getnframes() / wf.getframerate()
        if not 8000 <= rate <= 192000:
            raise HTTPException(status_code=400, detail="錄音的取樣率要在 8000 到 192000 之間")
        if seconds > MAX_VOICE_SECONDS:
            raise HTTPException(status_code=413, detail=f"錄音太長，一次最多 {MAX_VOICE_SECONDS} 秒")
        waveform = stt.load_waveform(io.BytesIO(data))
    except (wave.Error, EOFError, ValueError, ZeroDivisionError) as exc:
        raise HTTPException(status_code=400, detail="只支援 16-bit PCM 的 WAV 音檔") from exc
    if stt._load(stt.DEFAULT_OUT_DIR) is None:
        raise HTTPException(status_code=503, detail="語音辨識模型尚未訓練")
    return stt.recognize_waveform(waveform)


def _synthesize(text: str, voice: int | None) -> list:
    from lib import TaiwanTTS
    try:
        return list(TaiwanTTS.reply_stream(text, voice))
    except RuntimeError as exc:           # 沒裝套件或沒下載聲音
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _wav_bytes(pieces: list) -> bytes:
    samples = np.concatenate([p for p, _ in pieces])
    out = io.BytesIO()
    with wave.open(out, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(pieces[0][1])
        wf.writeframes((np.clip(samples, -1, 1) * 32767).astype(np.int16).tobytes())
    return out.getvalue()
