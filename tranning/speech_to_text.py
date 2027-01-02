"""Speech recognition (STT) -- from-scratch syllable CTC model (no Whisper, no
cloud speech API -- Rule 06).

2026-10-29 rewrite. The first version predicted CHARACTERS from a linear
spectrogram cropped to max_frames=200 x 8ms = the FIRST 1.6 SECONDS of every
clip, while each Common Voice transcript describes a ~4-5 s sentence: the
model was asked to output a whole sentence from its first second and a half,
could not align the two, and collapsed into printing one character ("路",
see diagnose_stt.py). This version:

  1. keeps the WHOLE utterance (clips longer than --max-seconds are skipped,
     never cut), batches by length, and gives CTC each clip's REAL length,
     so padding is never mistaken for speech;
  2. uses 80-band log-mel features (filterbank computed here in numpy, no
     torchaudio/librosa) normalised per utterance -- loudness and
     microphone differences no longer look like different sounds;
  3. predicts ~400 toneless pinyin SYLLABLES instead of ~3000+ characters
     (pinyin_units.py), then syllable_lm.py -- a language model counted
     from the project's own Chinese text -- turns syllables into characters.

Manifest format (unchanged) -- a JSON list, audio relative to --audio-root
(default: the manifest's folder), 16-bit PCM WAV:

    [{"audio": "0001.wav", "text": "你好"}, {"audio": "0002.wav", "text": "今天天氣很好"}]

Model: 2 strided convolutions (time and frequency / 4, i.e. one output per
40 ms -- a syllable lasts ~150-300 ms) -> 3-layer bidirectional GRU ->
per-frame syllable logits -> CTC. ~4M parameters, comfortable on an RTX
4060. Overfitting guards: SpecAugment frequency/time masks (never time
reversal -- reversed speech is a different sound), dropout, AdamW weight
decay, ReduceLROnPlateau, early stopping on validation loss; the per-epoch
line also prints validation syllable error rate (SER).

Usage (on the machine with the data / GPU):
    python speech_to_text.py --train-manifest commonvoice_zhTW/train.json --val-manifest commonvoice_zhTW/val.json
    python speech_to_text.py --recognize clip.wav
    python syllable_lm.py --build --extra-text commonvoice_zhTW/train.json   # optional: LM also learns the transcripts
"""

import argparse
import json
import random
import re
import time
import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from OCR import char_error_rate
from pinyin_units import to_syllables
from train_utils import EarlyStopper, loss_gap_warning, plateau_scheduler, save_checkpoint, save_torch

HERE = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = HERE / "speech_syllable_runs"
SAMPLE_RATE = 16000

# linear STFT settings: still used by voice_clone.py (its Griffin-Lim vocoder
# inverts exactly this spectrogram), so they stay as they were
N_FFT = 254
HOP_LENGTH = 128
FREQ_BINS = N_FFT // 2 + 1

# recognizer features: 25 ms windows every 10 ms, 80 mel bands
MEL_N_FFT = 400
MEL_HOP = 160
N_MELS = 80
LM_WEIGHT = 0.45
LENGTH_BONUS = 2.0
SILENCE_DB = -55.0          # quieter than this (dBFS) is an empty room, not speech
MIN_CONFIDENCE = 0.5        # 99% of real clips score above 0.67, noise and hum far below 0.5 (some music still passes)
SECOND_MODEL = "second"     # optional second checkpoint, in this subfolder of the first one's
BLANK = 0


# --- audio i/o ----------------------------------------------------------------

def load_waveform(path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Read a 16-bit PCM WAV (a path, or an open binary file such as an HTTP
    upload) with the stdlib `wave` module, mono float32 in [-1, 1],
    linearly resampled to `sample_rate` if needed."""
    with wave.open(path if hasattr(path, "read") else str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        frame_rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sampwidth != 2:
        raise ValueError(f"{path}: only 16-bit PCM WAV is supported, got {sampwidth * 8}-bit")

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)

    if frame_rate != sample_rate:
        duration = len(samples) / frame_rate
        target_len = max(1, round(duration * sample_rate))
        old_idx = np.linspace(0, len(samples) - 1, num=len(samples))
        new_idx = np.linspace(0, len(samples) - 1, num=target_len)
        samples = np.interp(new_idx, old_idx, samples).astype(np.float32)

    return samples


def waveform_to_spectrogram(waveform: np.ndarray, n_fft: int = N_FFT, hop_length: int = HOP_LENGTH) -> torch.Tensor:
    """Log-magnitude linear STFT, (freq_bins, time_frames). Kept for
    voice_clone.py, whose Griffin-Lim vocoder inverts this exact transform."""
    tensor = torch.from_numpy(np.ascontiguousarray(waveform)).float()
    if tensor.numel() < n_fft:
        tensor = nn.functional.pad(tensor, (0, n_fft - tensor.numel()))
    spec = torch.stft(
        tensor, n_fft=n_fft, hop_length=hop_length, window=torch.hann_window(n_fft),
        return_complex=True, center=True,
    )
    return torch.log1p(spec.abs())


def _fit_time_frames(spec: torch.Tensor, max_frames: int) -> torch.Tensor:
    """Pad with silence or crop to a fixed number of frames (voice_clone.py)."""
    freq_bins, frames = spec.shape
    if frames >= max_frames:
        return spec[:, :max_frames]
    return torch.cat([spec, torch.zeros(freq_bins, max_frames - frames)], dim=1)


# --- recognizer features ---------------------------------------------------------

def _mel_filterbank(n_mels: int = N_MELS, n_fft: int = MEL_N_FFT, sample_rate: int = SAMPLE_RATE) -> torch.Tensor:
    """Triangular filters equally spaced on the mel scale (HTK formula),
    shape (n_mels, n_fft // 2 + 1)."""
    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10 ** (m / 2595.0) - 1.0)

    mel_points = np.linspace(hz_to_mel(20.0), hz_to_mel(sample_rate / 2), n_mels + 2)
    bins = np.floor((n_fft + 1) * mel_to_hz(mel_points) / sample_rate).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        for k in range(left, center):
            fb[m - 1, k] = (k - left) / max(center - left, 1)
        for k in range(center, right):
            fb[m - 1, k] = (right - k) / max(right - center, 1)
    return torch.from_numpy(fb)


_MEL_FB = _mel_filterbank()


def waveform_to_logmel(waveform: np.ndarray) -> torch.Tensor:
    """(time_frames, N_MELS) log-mel features, normalised per utterance
    (each band to zero mean / unit variance) so that a quiet laptop mic and
    a loud headset look alike to the model."""
    tensor = torch.from_numpy(np.ascontiguousarray(waveform, dtype=np.float32))
    if tensor.numel() < MEL_N_FFT:
        tensor = nn.functional.pad(tensor, (0, MEL_N_FFT - tensor.numel()))
    spec = torch.stft(tensor, n_fft=MEL_N_FFT, hop_length=MEL_HOP, window=torch.hann_window(MEL_N_FFT),
                      return_complex=True, center=True)
    mel = torch.log(_MEL_FB @ spec.abs().pow(2) + 1e-6).T          # (T, n_mels)
    return (mel - mel.mean(dim=0)) / (mel.std(dim=0) + 1e-5)


def _spec_augment(feats: torch.Tensor) -> torch.Tensor:
    """Two frequency masks (<= 15 bands) and two time masks (<= 5% of the
    clip). Never time reversal (see module docstring)."""
    feats = feats.clone()
    frames, bands = feats.shape
    for _ in range(2):
        width = random.randint(0, 15)
        f0 = random.randint(0, max(0, bands - width))
        feats[:, f0:f0 + width] = 0.0
        width = random.randint(0, max(1, frames // 20))
        t0 = random.randint(0, max(0, frames - width))
        feats[t0:t0 + width, :] = 0.0
    return feats


def augment_waveform(wave_: np.ndarray) -> np.ndarray:
    """What a real room does to a clean recording, a different draw every
    epoch: speaking 10% slower/faster, background noise (white to rumbling,
    5-30 dB below the voice) and silence before/after the sentence."""
    if random.random() < 0.5:
        n = int(len(wave_) / random.uniform(0.9, 1.1))
        wave_ = np.interp(np.linspace(0, len(wave_) - 1, n), np.arange(len(wave_)), wave_).astype(np.float32)
    if random.random() < 0.3:
        wave_ = np.pad(wave_, (random.randint(0, SAMPLE_RATE // 2), random.randint(0, SAMPLE_RATE // 2)))
    if random.random() < 0.5 and len(wave_) > 1:
        wave_ = add_noise(wave_, snr_db=random.uniform(5, 30), color=random.uniform(0, 1.5),
                          seed=random.randrange(2 ** 31))
    return wave_


def add_noise(wave_: np.ndarray, snr_db: float, color: float = 0.0, seed: int | None = None) -> np.ndarray:
    """Noise with a 1/f^color amplitude spectrum (0 = hiss, 1+ = fan/traffic
    rumble), scaled to snr_db below the clip's own level."""
    noise = np.random.default_rng(seed).standard_normal(len(wave_)).astype(np.float32)
    if color > 0:
        spec = np.fft.rfft(noise)
        spec /= np.maximum(np.arange(len(spec)), len(spec) / 200) ** color
        noise = np.fft.irfft(spec, n=len(wave_)).astype(np.float32)
    level = np.sqrt(np.mean(wave_ ** 2)) * 10 ** (-snr_db / 20)
    return (wave_ + noise * (level / (np.sqrt(np.mean(noise ** 2)) + 1e-9))).astype(np.float32)


def subsampled_length(frames: int) -> int:
    """Frames left after the model's two stride-2 convolutions (k=3, p=1)."""
    for _ in range(2):
        frames = (frames - 1) // 2 + 1
    return frames


# --- model ----------------------------------------------------------------------------

class SyllableCTC(nn.Module):
    def __init__(self, num_units: int, hidden_size: int = 256, num_layers: int = 3, dropout: float = 0.2,
                 n_mels: int = N_MELS):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
        )
        conv_bands = subsampled_length(n_mels)
        self.proj = nn.Linear(32 * conv_bands, hidden_size)
        self.rnn = nn.GRU(hidden_size, hidden_size, num_layers=num_layers, bidirectional=True,
                          batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, num_units + 1)          # +1 = CTC blank (index 0)

    def forward(self, feats: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """feats (N, T, n_mels) -> log-probs (T', N, units+1) in nn.CTCLoss
        layout, plus each clip's real output length T'_i."""
        x = self.conv(feats.unsqueeze(1))                             # (N, 32, T', F')
        n, c, t, f = x.shape
        x = self.proj(x.permute(0, 2, 1, 3).reshape(n, t, c * f))
        out_lengths = torch.tensor([subsampled_length(int(L)) for L in lengths], dtype=torch.long)
        if x.is_cuda:
            packed = nn.utils.rnn.pack_padded_sequence(x, out_lengths.clamp(max=t), batch_first=True,
                                                       enforce_sorted=False)
            x, _ = self.rnn(packed)
            x, _ = nn.utils.rnn.pad_packed_sequence(x, batch_first=True, total_length=t)
        else:
            # packing halves CPU speed; batches hold clips of similar length, so the
            # little padding left is just trailing silence (none at all for one clip)
            x, _ = self.rnn(x)
        logits = self.fc(self.drop(x)).float()
        return torch.log_softmax(logits, dim=2).permute(1, 0, 2), out_lengths


class _ConformerBlock(nn.Module):
    """Half feed-forward, self-attention (which sounds anywhere in the
    sentence matter here), depthwise convolution (the shape of the sound
    right here), half feed-forward; each added to its input."""

    def __init__(self, dim: int, heads: int = 4, kernel: int = 15, dropout: float = 0.1):
        super().__init__()

        def feed_forward():
            return nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 4 * dim), nn.SiLU(), nn.Dropout(dropout),
                                 nn.Linear(4 * dim, dim), nn.Dropout(dropout))
        self.ff1, self.ff2 = feed_forward(), feed_forward()
        self.heads, self.dropout = heads, dropout
        self.attn_norm, self.qkv, self.attn_out = nn.LayerNorm(dim), nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.conv_norm, self.conv_in = nn.LayerNorm(dim), nn.Linear(dim, 2 * dim)
        self.depthwise = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.conv_mid, self.conv_out = nn.LayerNorm(dim), nn.Linear(dim, dim)
        self.drop, self.out_norm = nn.Dropout(dropout), nn.LayerNorm(dim)

    def forward(self, x, keep, rotary):
        """keep (N, T): True where there is real audio, not padding."""
        n, t, d = x.shape
        x = x + 0.5 * self.ff1(x)
        q, k, v = self.qkv(self.attn_norm(x)).view(n, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        y = nn.functional.scaled_dot_product_attention(
            _rotate(q, rotary), _rotate(k, rotary), v, attn_mask=keep[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0)
        x = x + self.drop(self.attn_out(y.transpose(1, 2).reshape(n, t, d)))
        y = nn.functional.glu(self.conv_in(self.conv_norm(x)), dim=-1) * keep[:, :, None]
        y = self.depthwise(y.transpose(1, 2)).transpose(1, 2)
        x = x + self.drop(self.conv_out(nn.functional.silu(self.conv_mid(y))))
        return self.out_norm(x + 0.5 * self.ff2(x))


def _rotary(t: int, dim: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotary position embedding: attention sees how far apart two frames
    are, so a sentence length never met in training is no problem."""
    freq = 10000.0 ** (-torch.arange(0, dim, 2, device=device).float() / dim)
    angle = torch.arange(t, device=device).float()[:, None] * freq
    return angle.cos(), angle.sin()


def _rotate(x: torch.Tensor, rotary) -> torch.Tensor:
    cos, sin = (r.to(x.dtype) for r in rotary)
    a, b = x.chunk(2, dim=-1)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)


class ConformerCTC(nn.Module):
    """Same input/output as SyllableCTC with Conformer blocks instead of the
    GRU: learns much faster per epoch and runs faster on CPU and GPU."""

    def __init__(self, num_units: int, hidden_size: int = 192, num_layers: int = 6, dropout: float = 0.1,
                 n_mels: int = N_MELS):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.SiLU(),
                                  nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.SiLU())
        self.proj = nn.Linear(32 * subsampled_length(n_mels), hidden_size)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(_ConformerBlock(hidden_size, dropout=dropout) for _ in range(num_layers))
        self.fc = nn.Linear(hidden_size, num_units + 1)
        self.middle_log_probs = None          # training only: the middle block's own guess, see train()

    def forward(self, feats: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.conv(feats.unsqueeze(1))
        n, c, t, f = x.shape
        x = self.drop(self.proj(x.permute(0, 2, 1, 3).reshape(n, t, c * f)))
        out_lengths = torch.tensor([subsampled_length(int(L)) for L in lengths], dtype=torch.long)
        keep = torch.arange(t, device=x.device)[None] < out_lengths.to(x.device)[:, None]
        rotary = _rotary(t, x.shape[2] // self.blocks[0].heads, x.device)
        for i, block in enumerate(self.blocks, 1):
            x = block(x, keep, rotary)
            if self.training and i == len(self.blocks) // 2:
                self.middle_log_probs = torch.log_softmax(self.fc(x).float(), dim=2).permute(1, 0, 2)
        return torch.log_softmax(self.fc(x).float(), dim=2).permute(1, 0, 2), out_lengths


ARCHITECTURES = {"gru": SyllableCTC, "conformer": ConformerCTC}


def greedy_decode(log_probs: torch.Tensor, lengths: torch.Tensor, idx_to_unit: dict) -> list[list[str]]:
    """Standard CTC collapse: best unit per frame, merge repeats, drop blanks."""
    best = log_probs.argmax(2).T                                      # (N, T')
    results = []
    for seq, length in zip(best.tolist(), lengths.tolist()):
        units, prev = [], None
        for idx in seq[:length]:
            if idx != BLANK and idx != prev:
                units.append(idx_to_unit[idx])
            prev = idx
        results.append(units)
    return results


def beam_search(log_probs: np.ndarray, beam: int = 24, top_k: int = 8, min_logp: float = -7.0) -> list[tuple]:
    """CTC prefix beam search over one clip, log_probs (T', units+1).

    Greedy decoding commits to the loudest unit of every frame; this keeps
    the `beam` best syllable sequences instead, summing over all the ways
    CTC can spell each one. Returns [(unit indices, log-probability)], best
    first, for the language model to choose from."""
    beams = {(): (0.0, -np.inf)}                       # prefix -> (log p ending in blank, ... in its last unit)
    for frame in log_probs:
        units = [int(u) for u in np.argsort(-frame)[:top_k] if frame[u] > min_logp and u != BLANK]
        new: dict = {}

        def add(prefix, blank_p, unit_p):
            b, u = new.get(prefix, (-np.inf, -np.inf))
            new[prefix] = (np.logaddexp(b, blank_p), np.logaddexp(u, unit_p))

        for prefix, (p_b, p_u) in beams.items():
            total = np.logaddexp(p_b, p_u)
            last = prefix[-1] if prefix else None
            add(prefix, total + frame[BLANK], p_u + frame[last] if prefix else -np.inf)
            for unit in units:
                # the same syllable twice needs a blank in between
                add(prefix + (unit,), -np.inf, (p_b if unit == last else total) + frame[unit])
        beams = dict(sorted(new.items(), key=lambda kv: -np.logaddexp(*kv[1]))[:beam])
    return [(prefix, float(np.logaddexp(*p))) for prefix, p in beams.items()]


def score_sequences(log_probs: np.ndarray, sequences: list[tuple]) -> list[float]:
    """CTC log-probability of each unit sequence for one clip (T', units+1)."""
    frames, scores = len(log_probs), [-1e9] * len(sequences)
    keep = [i for i, seq in enumerate(sequences) if 0 < len(seq) <= frames]
    if keep:
        targets = [torch.tensor(sequences[i]) for i in keep]
        loss = nn.functional.ctc_loss(
            torch.from_numpy(np.asarray(log_probs))[:, None].expand(-1, len(keep), -1), torch.cat(targets),
            torch.full((len(keep),), frames), torch.tensor([len(t) for t in targets]), blank=BLANK, reduction="none")
        for i, value in zip(keep, loss.tolist()):
            scores[i] = -value if np.isfinite(value) else -1e9
    return scores


def pooled_beams(first: np.ndarray, second: np.ndarray) -> list[tuple]:
    """beam_search() of two models on the same clip, every candidate scored by
    both. They mishear different words, so what both find likely is right more
    often. (Averaging them frame by frame fails: CTC models put the same
    syllable on different frames.)"""
    sequences = list({seq for lp in (first, second) for seq, _ in beam_search(lp)})
    return [(seq, (a + b) / 2) for seq, a, b in
            zip(sequences, score_sequences(first, sequences), score_sequences(second, sequences))]


def lm_decode(log_probs: np.ndarray, idx_to_unit: dict, lm, lm_weight: float = LM_WEIGHT,
              length_bonus: float = LENGTH_BONUS, second: np.ndarray | None = None) -> tuple[str, list[str]]:
    """(characters, syllables): of everything beam_search() may have heard,
    the one with the best sound score + lm_weight x sentence plausibility.
    length_bonus offsets the language model's preference for short text.
    `second`: the same clip heard by another model, see pooled_beams()."""
    best = ("", [], -np.inf)
    for prefix, acoustic in (beam_search(log_probs) if second is None else pooled_beams(log_probs, second)):
        sylls = [idx_to_unit[i] for i in prefix]
        text, plausibility = lm.decode_scored(sylls) if sylls else ("", 0.0)
        score = acoustic + lm_weight * plausibility + length_bonus * len(sylls)
        if score > best[2]:
            best = (text, sylls, score)
    return best[0], best[1]


# --- data -------------------------------------------------------------------------------

def _usable_records(records: list[dict], audio_root: Path, max_seconds: float) -> list[dict]:
    """Attach syllable targets and drop clips that cannot be learned from:
    no Chinese text, longer than max_seconds, or too short for their text
    (CTC needs at least one output frame per syllable)."""
    kept = []
    for r in records:
        sylls = to_syllables(r["text"], tones=False)
        if not sylls:
            continue
        with wave.open(str(audio_root / r["audio"]), "rb") as wf:
            seconds = wf.getnframes() / wf.getframerate()
        frames = int(seconds * SAMPLE_RATE) // MEL_HOP + 1
        if seconds > max_seconds or subsampled_length(frames) < len(sylls):
            continue
        kept.append({**r, "syllables": sylls, "seconds": seconds})
    return kept


class SpeechDataset(Dataset):
    def __init__(self, records: list[dict], audio_root: Path, units: dict[str, int], train: bool,
                 augment: bool = True):
        self.records, self.audio_root, self.units, self.train = records, Path(audio_root), units, train
        self.augment = augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        wave_ = load_waveform(self.audio_root / r["audio"])
        if self.train and self.augment:
            wave_ = augment_waveform(wave_)
        feats = waveform_to_logmel(wave_)
        if self.train:
            feats = _spec_augment(feats)
        label = torch.tensor([self.units[s] for s in r["syllables"] if s in self.units], dtype=torch.long)
        return feats, label, r["syllables"]


def collate(batch):
    feats, labels, sylls = zip(*batch)
    lengths = torch.tensor([f.shape[0] for f in feats], dtype=torch.long)
    padded = nn.utils.rnn.pad_sequence(feats, batch_first=True)
    return padded, lengths, torch.cat(labels), torch.tensor([len(lb) for lb in labels]), list(sylls)


def _length_batches(records: list[dict], batch_size: int, shuffle: bool) -> list[list[int]]:
    """Batches of similar-length clips (less padding, faster epochs)."""
    order = sorted(range(len(records)), key=lambda i: records[i]["seconds"])
    batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    if shuffle:
        random.shuffle(batches)
    return batches


def syllable_error_rate(pred: list[str], target: list[str]) -> float:
    return char_error_rate(pred, target)       # edit distance works on any sequence


# --- training ------------------------------------------------------------------------------

def train(train_manifest: Path, val_manifest: Path, audio_root: Path | None, out_dir: Path,
          epochs: int = 60, batch_size: int = 16, lr: float = 1e-3, patience: int = 8,
          max_seconds: float = 12.0, hidden_size: int = 192, num_layers: int = 6, dropout: float = 0.1,
          weight_decay: float = 1e-4, device: str | None = None, augment: bool = True, schedule: str = "plateau",
          num_workers: int = 0, resume: bool = False, seed: int = 42, amp: bool = False,
          arch: str = "conformer", gpu_memory: float = 1.0, gpu_load: float = 1.0):
    """schedule="plateau" halves the rate when validation stalls; "onecycle"
    warms up and anneals to ~0 over exactly `epochs` (better when the number
    of epochs is fixed in advance). After every epoch the best weights and
    training_state.pt are written, so resume=True continues an interrupted
    run and an interruption never costs more than one epoch.

    gpu_memory: share of the card's memory this run may use. gpu_load: share
    of the time the card works (0.6 = rests 40%): slower but cooler and quieter."""
    if not (0 < gpu_memory <= 1 and 0 < gpu_load <= 1):
        raise ValueError("gpu_memory and gpu_load must be above 0 and at most 1")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device.startswith("cuda") and gpu_memory < 1:
        # CUDA itself takes about 0.5 GB that PyTorch's own limit does not count
        card = torch.device(device).index or 0            # some PyTorch versions refuse a bare "cuda"
        total = torch.cuda.get_device_properties(card).total_memory
        torch.cuda.set_per_process_memory_fraction(max(gpu_memory - 0.5 * 2 ** 30 / total, 0.05), card)
    audio_root = Path(audio_root) if audio_root else Path(train_manifest).resolve().parent
    train_raw = json.loads(Path(train_manifest).read_text(encoding="utf-8"))
    val_raw = json.loads(Path(val_manifest).read_text(encoding="utf-8"))
    train_records = _usable_records(train_raw, audio_root, max_seconds)
    val_records = _usable_records(val_raw, audio_root, max_seconds)
    print(f"usable clips: train {len(train_records)}/{len(train_raw)}, val {len(val_records)}/{len(val_raw)}"
          f" (skipped: no Chinese text, > {max_seconds}s, or too short for their text)", flush=True)
    if not train_records or not val_records:
        raise ValueError("no usable clips -- check the manifest paths / --audio-root / --max-seconds")

    inventory = sorted({s for r in train_records for s in r["syllables"]})
    units = {s: i + 1 for i, s in enumerate(inventory)}               # 0 = blank
    idx_to_unit = {i: s for s, i in units.items()}

    train_set = SpeechDataset(train_records, audio_root, units, train=True, augment=augment)
    val_set = SpeechDataset(val_records, audio_root, units, train=False)
    val_loader = DataLoader(val_set, batch_sampler=_length_batches(val_records, batch_size, False), collate_fn=collate,
                            num_workers=num_workers)

    model = ARCHITECTURES[arch](len(units), hidden_size, num_layers, dropout).to(device)
    criterion = nn.CTCLoss(blank=BLANK, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = -(-len(train_records) // batch_size)
    onecycle = schedule == "onecycle"
    scheduler = (torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=epochs * steps_per_epoch,
                                                     pct_start=0.15) if onecycle else plateau_scheduler(optimizer))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "training_state.pt"
    state = torch.load(state_path, map_location="cpu") if resume and state_path.exists() else None
    if state is not None and state["units"] != units:
        raise ValueError("cannot resume: the training data has different syllables than the interrupted run")
    (out_dir / "units.json").write_text(json.dumps(units, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps(
        {"kind": "syllable_ctc", "arch": arch, "hidden_size": hidden_size, "num_layers": num_layers, "n_mels": N_MELS}, indent=2), encoding="utf-8")

    stopper = EarlyStopper(patience)
    history = []
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history, stopper.best_state = state["history"], state["best_state"]
        if "best_ser" in state:
            stopper.best_loss, stopper.epochs_without_improvement = state["best_ser"], state["bad_epochs"]
        else:            # older runs kept the epoch with the lowest loss: go on from that epoch's error rate
            stopper.best_loss = min(history, key=lambda h: h["val_loss"])["val_ser"]
        print(f"resuming after epoch {len(history)}", flush=True)
    for epoch in range(len(history) + 1, epochs + 1):
        random.seed(seed + epoch)                 # a resumed run draws the same batches/augmentation
        model.train()
        loader = DataLoader(train_set, collate_fn=collate, num_workers=num_workers,
                            # first epoch from short to long clips: CTC finds out sooner which sound is which syllable
                            batch_sampler=_length_batches(train_records, batch_size, shuffle=epoch > 1))
        loss_sum, n_sum = 0.0, 0
        for feats, lengths, targets, target_lengths, _ in loader:
            started = time.monotonic()
            feats = feats.to(device)
            optimizer.zero_grad()
            with torch.autocast(device.split(":")[0], dtype=torch.bfloat16, enabled=amp):
                log_probs, out_lengths = model(feats, lengths)
            loss = criterion(log_probs, targets.to(device), out_lengths.to(device), target_lengths.to(device))
            middle = getattr(model, "middle_log_probs", None)
            if middle is not None:            # also grade the middle layer: gradients reach the early layers sooner
                loss = 0.7 * loss + 0.3 * criterion(middle, targets.to(device), out_lengths.to(device),
                                                    target_lengths.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            if onecycle:
                scheduler.step()
            loss_sum += loss.item() * feats.size(0)          # item() waits until the card is done
            if gpu_load < 1:
                time.sleep((time.monotonic() - started) * (1 / gpu_load - 1))
            n_sum += feats.size(0)
            if n_sum // batch_size % 500 == 0 and n_sum % batch_size == 0:
                print(f"  epoch {epoch}: {n_sum}/{len(train_records)} clips, train_loss={loss_sum / n_sum:.3f}", flush=True)
        train_loss = loss_sum / n_sum

        model.eval()
        val_sum, val_n, ser_sum = 0.0, 0, 0.0
        with torch.no_grad():
            for feats, lengths, targets, target_lengths, sylls in val_loader:
                log_probs, out_lengths = model(feats.to(device), lengths)
                loss = criterion(log_probs, targets.to(device), out_lengths.to(device), target_lengths.to(device))
                val_sum += loss.item() * feats.size(0)
                val_n += feats.size(0)
                preds = greedy_decode(log_probs.cpu(), out_lengths, idx_to_unit)
                ser_sum += sum(syllable_error_rate(p, t) for p, t in zip(preds, sylls))
        val_loss, val_ser = val_sum / val_n, ser_sum / val_n
        if not onecycle:
            scheduler.step(val_loss)
        warning = loss_gap_warning(train_loss, val_loss, epoch, epochs)
        print(f"epoch {epoch:3d}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  val_ser={val_ser:.3f}{warning}",
              flush=True)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_ser": val_ser})
        stop = stopper.step(val_ser, model, epoch)        # the loss can rise while fewer syllables are wrong
        save_torch(stopper.best_state, out_dir / "best_model.pt")
        save_torch({"units": units, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "history": history, "best_ser": stopper.best_loss,
                    "best_state": stopper.best_state, "bad_epochs": stopper.epochs_without_improvement}, state_path)
        if stop:
            break

    stopper.restore_best(model)
    save_checkpoint(model, out_dir, history)
    return model, units, history


# --- inference ---------------------------------------------------------------------------------

_loaded_models: dict = {}


def _load(out_dir: Path):
    """(model, idx_to_unit) for a trained syllable checkpoint, else None."""
    key = str(out_dir)
    if key in _loaded_models:
        return _loaded_models[key]
    units_path, config_path, model_path = out_dir / "units.json", out_dir / "config.json", out_dir / "best_model.pt"
    if not (units_path.exists() and config_path.exists() and model_path.exists()):
        return None
    units = json.loads(units_path.read_text(encoding="utf-8"))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    model = ARCHITECTURES[config.get("arch", "gru")](len(units), config["hidden_size"], config["num_layers"], 0.0, config.get("n_mels", N_MELS))
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    loaded = (model, {i: s for s, i in units.items()})
    _loaded_models[key] = loaded
    return loaded


# --- 去口語化：轉錄後的文字過濾（見 CLAUDE.md to-do，使用者要的是「轉錄後
# 文字過濾」而非模型本身學會跳過語助詞——後者需要語音資料集本身的文字標註
# 就先人工濾掉語助詞，例如語音說「嗯我覺得」但標註寫「我覺得」，目前完全沒有
# 真實語音資料集，做不到；文字過濾這條路不需要任何訓練資料就能先動起來）。
#
# 辨識結果（音節 CTC + syllable_lm.py 轉成的漢字）沒有詞邊界、沒有標點，
# 中文又沒有空白分詞，所以
# 這裡採用「這些字元幾乎只會單獨當語助詞/感嘆詞用、極少是正常詞彙的一部分」
# 的務實判斷（嗯/啊/呃/欸/誒/喔/齁/呦/噢/唉），不管它出現在句子的哪個位置都
# 直接濾掉——這是簡單的規則式過濾，不是語言理解，符合 Rule 06 的精神：判斷
# 「濾掉哪些字」的規則是 sinco 自己寫死的，不是叫另一個 AI 模型去理解語意再
# 決定要不要濾。已知的取捨：「太好了啊」這種語尾語氣詞也會被濾成「太好了」
# ——這正是「去口語化」要的效果（口語語氣詞本來就是要濾掉的東西），但如果
# 未來語料庫出現「呃逆」（打嗝的醫學名詞）這種罕見詞，會被誤濾成「逆」，這是
# 這個簡單規則的已知盲點，機率很低所以先不特別處理。
_FILLER_CHARS = "嗯啊呃欸誒喔齁呦噢唉"
_FILLER_CHAR_PATTERN = re.compile(f"[{_FILLER_CHARS}]+")
_FILLER_WORDS_EN = re.compile(r"\b(?:um+|uh+|erm+|hmm+)\b", re.IGNORECASE)


def remove_fillers(text: str) -> str:
    """濾掉「嗯」「啊」這類語助詞/感嘆詞（中英文都處理），回傳去口語化後的
    文字。純規則式字串處理，不呼叫任何模型。
    """
    text = _FILLER_WORDS_EN.sub("", text)
    text = _FILLER_CHAR_PATTERN.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def trim_silence(wave_: np.ndarray, threshold_db: float = -35.0, margin: float = 0.2) -> np.ndarray:
    """Cut the quiet parts before and after the sentence. Pressing the button
    early or releasing it late otherwise fills the features' mean/variance
    with silence, which makes the speech itself look different to the model.
    Empty when nothing in the clip rises above the background."""
    frame = SAMPLE_RATE // 50
    n = len(wave_) // frame
    if n < 5:
        return wave_[:0]
    level = 10 * np.log10(np.mean(wave_[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-10)
    floor, peak = np.percentile(level, 10), np.percentile(level, 98)
    if peak < SILENCE_DB:
        return wave_[:0]
    # above both the loudest speech - 35 dB and the room's own noise floor
    loud = np.nonzero(level > max(peak + threshold_db, min(floor + 6, peak - 10)))[0]
    pad = int(margin * SAMPLE_RATE)
    return wave_[max(0, loud[0] * frame - pad):(loud[-1] + 1) * frame + pad]


def _acoustic(waveform: np.ndarray, loaded) -> np.ndarray | None:
    """(T', units+1) log-probabilities, or None if the clip holds no speech."""
    waveform = np.nan_to_num(np.asarray(waveform, dtype=np.float32).reshape(-1))
    speech = trim_silence(waveform - waveform.mean() if waveform.size else waveform)
    if speech.size < SAMPLE_RATE * 0.15:
        return None
    feats = waveform_to_logmel(speech).unsqueeze(0)
    with torch.no_grad():
        log_probs, _ = loaded[0](feats, torch.tensor([feats.shape[1]]))
    return log_probs[:, 0].numpy()


def confidence(log_probs: np.ndarray) -> float:
    """How sure the model is of the units it heard: the mean probability of
    the winning unit over the frames that are not blank (0 if all are)."""
    best = log_probs.argmax(axis=1)
    heard = best != BLANK
    return float(np.exp(log_probs[heard].max(axis=1)).mean()) if heard.any() else 0.0


def recognize_syllables(waveform: np.ndarray, out_dir: Path = DEFAULT_OUT_DIR) -> list[str] | None:
    """Toneless syllables heard in `waveform`, or None without a checkpoint."""
    loaded = _load(Path(out_dir))
    if loaded is None:
        return None
    log_probs = _acoustic(waveform, loaded)
    if log_probs is None:
        return []
    return greedy_decode(torch.from_numpy(log_probs)[:, None], torch.tensor([len(log_probs)]), loaded[1])[0]


_loaded_lms: dict = {}


def _load_lm(lm_dir: Path | None):
    from syllable_lm import DEFAULT_LM_DIR, SyllableLM

    path = Path(lm_dir or DEFAULT_LM_DIR) / "lm.json.gz"
    key = (str(path), path.stat().st_mtime if path.exists() else None)
    if key not in _loaded_lms:                    # reading it takes about a second
        _loaded_lms.clear()
        _loaded_lms[key] = SyllableLM.load(path.parent)
    return _loaded_lms[key]


def recognize_waveform(waveform: np.ndarray, out_dir: Path = DEFAULT_OUT_DIR, lm_dir: Path | None = None) -> str:
    """Audio already in memory (e.g. a microphone capture) -> Chinese text:
    acoustic model -> beam search + syllable_lm -> characters -> remove_fillers().

    "" means "nothing understandable was said": silence, or noise the model is
    not confident about (callers ask the user to repeat instead of sending a
    made-up sentence to sinco). Returns a message containing 「尚未訓練」 (rather
    than crashing) when no checkpoint exists yet -- the GUI/CLI show it
    instead of sending it to sinco.
    """
    loaded = _load(Path(out_dir))
    if loaded is None:
        if (Path(out_dir) / "charset.json").exists():
            return "語音辨識模型尚未訓練（這是舊版字元模型，已停用），請用新版重新執行 `python speech_to_text.py --train-manifest ... --val-manifest ...`。"
        return "語音辨識模型尚未訓練，請先執行 `python speech_to_text.py --train-manifest ... --val-manifest ...` 進行訓練。"
    log_probs = _acoustic(waveform, loaded)
    if log_probs is None or confidence(log_probs) < MIN_CONFIDENCE:
        return ""
    lm = _load_lm(lm_dir)
    if lm is None:
        return " ".join(greedy_decode(torch.from_numpy(log_probs)[:, None], torch.tensor([len(log_probs)]),
                                      loaded[1])[0])
    other = _load(Path(out_dir) / SECOND_MODEL)
    second = _acoustic(waveform, other) if other and other[1] == loaded[1] else None
    return remove_fillers(lm_decode(log_probs, loaded[1], lm, second=second)[0])


def recognize(audio_path: Path, out_dir: Path = DEFAULT_OUT_DIR) -> str:
    """Same as recognize_waveform(), reading a WAV file first."""
    return recognize_waveform(load_waveform(Path(audio_path)), out_dir)


def evaluate(manifest: Path, audio_root: Path | None = None, out_dir: Path = DEFAULT_OUT_DIR,
             lm_dir: Path | None = None, limit: int | None = None, snr_db: float | None = None) -> dict:
    """Error rates of the whole recognize_waveform() path on labelled clips
    (use speakers and sentences the model was not trained on). Pooled over
    all clips, so long sentences count for more. snr_db adds background noise."""
    from pinyin_units import CJK_RE

    records = json.loads(Path(manifest).read_text(encoding="utf-8"))
    if limit and limit < len(records):
        records = random.Random(0).sample(records, limit)
    root = Path(audio_root) if audio_root else Path(manifest).resolve().parent
    totals = {"clips": 0, "chars": 0, "char_errors": 0.0, "syllable_errors": 0.0, "exact": 0, "empty": 0}
    for i, r in enumerate(records):
        target = "".join(CJK_RE.findall(remove_fillers(r["text"])))
        if not target:
            continue
        wave_ = load_waveform(root / r["audio"])
        if snr_db is not None:
            wave_ = add_noise(wave_, snr_db, color=1.0, seed=i)
        text = "".join(CJK_RE.findall(recognize_waveform(wave_, out_dir, lm_dir)))
        want, got = to_syllables(target, tones=False), to_syllables(text, tones=False)
        totals["clips"] += 1
        totals["chars"] += len(target)
        totals["char_errors"] += char_error_rate(text, target) * len(target)
        totals["syllable_errors"] += syllable_error_rate(got, want) * len(want)
        totals["exact"] += text == target
        totals["empty"] += not text
    n, chars = max(totals["clips"], 1), max(totals["chars"], 1)
    return {"clips": totals["clips"], "syllable_error_rate": totals["syllable_errors"] / chars,
            "char_error_rate": totals["char_errors"] / chars, "exact_sentences": totals["exact"] / n,
            "no_answer": totals["empty"] / n}


def main():
    parser = argparse.ArgumentParser(description="Train or run the from-scratch syllable CTC speech recognizer")
    parser.add_argument("--train-manifest", type=Path, help='JSON file of [{"audio": ..., "text": ...}, ...]')
    parser.add_argument("--val-manifest", type=Path)
    parser.add_argument("--audio-root", type=Path, default=None,
                        help="base dir audio paths are relative to (default: --train-manifest's own folder)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--max-seconds", type=float, default=12.0, help="skip (never cut) clips longer than this")
    parser.add_argument("--hidden-size", type=int, default=192)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--device", default=None)
    parser.add_argument("--arch", choices=sorted(ARCHITECTURES), default="conformer")
    parser.add_argument("--no-augment", action="store_true", help="train on the clean recordings only")
    parser.add_argument("--schedule", choices=["plateau", "onecycle"], default="plateau",
                        help="onecycle: warm up, then anneal over exactly --epochs")
    parser.add_argument("--num-workers", type=int, default=0, help="processes that load audio (0 = in the main one)")
    parser.add_argument("--amp", action="store_true", help="bfloat16 mixed precision: faster, less GPU memory")
    parser.add_argument("--gpu-memory", type=float, default=1.0, help="most of the card's memory to use, e.g. 0.5")
    parser.add_argument("--gpu-load", type=float, default=1.0, help="share of the time the card works, e.g. 0.6: "
                                                                    "slower but quieter")
    parser.add_argument("--resume", action="store_true", help="continue an interrupted run in --out-dir")
    parser.add_argument("--recognize", type=Path, default=None,
                        help="skip training; transcribe this WAV file with --out-dir's checkpoint")
    parser.add_argument("--evaluate", type=Path, default=None,
                        help="skip training; print the error rates on this manifest")
    parser.add_argument("--limit", type=int, default=None, help="with --evaluate: only this many clips")
    parser.add_argument("--noise-snr", type=float, default=None, help="with --evaluate: add noise this many dB below")
    args = parser.parse_args()

    if args.evaluate:
        for name, value in evaluate(args.evaluate, args.audio_root, args.out_dir, limit=args.limit,
                                    snr_db=args.noise_snr).items():
            print(f"{name}: {value:.3f}" if isinstance(value, float) else f"{name}: {value}")
        return
    if args.recognize:
        if not args.recognize.is_file():
            problem = "is a folder" if args.recognize.is_dir() else "does not exist"
            parser.error(f"{args.recognize} {problem}; give the full path of a real WAV file")
        print(recognize(args.recognize, out_dir=args.out_dir))
        return
    if not (args.train_manifest and args.val_manifest):
        parser.error("--train-manifest and --val-manifest are required unless --recognize is given")
    train(args.train_manifest, args.val_manifest, args.audio_root, args.out_dir, args.epochs, args.batch_size,
          args.lr, args.patience, args.max_seconds, args.hidden_size, args.num_layers, args.dropout,
          args.weight_decay, args.device, not args.no_augment, args.schedule, args.num_workers, args.resume,
          amp=args.amp, arch=args.arch, gpu_memory=args.gpu_memory, gpu_load=args.gpu_load)


if __name__ == "__main__":
    main()
