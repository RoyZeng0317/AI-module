"""Syllables -> Chinese characters: a self-trained statistical language model.

The speech recognizer (speech_to_text.py) only says WHICH SYLLABLES it heard
("ni hao"); many characters share each syllable, so this model picks the
characters, the way a pinyin input method does. It is trained by counting,
on the project's own Chinese text (data/corpus_zh_starter.txt, the chat
data in data/dialogue/pairs.json, and optionally the speech transcripts), nothing
downloaded or borrowed -- Rule 06.

    P(characters | syllables) ~ prod  P(c_i | c_{i-2} c_{i-1}) * P(syllable_i | c_i)

* trigram, smoothed with the bigram, smoothed with the unigram (Dirichlet
  smoothing: the more often a context was seen, the more its own counts are
  trusted over the shorter context), so unseen combinations stay possible
* P(syllable | c): how often this character is read as this syllable in
  the corpus (pypinyin's context-aware reading, see pinyin_units.py)
* beam search over the top CANDIDATES characters of every syllable.

Chat sentences (data/dialogue/pairs.json) are counted CHAT_WEIGHT times: they are what
people actually say to sinco, while the Wikipedia corpus mostly teaches
general word statistics.

Usage:
    python syllable_lm.py --build                          # ~2 min, writes syllable_lm_runs/lm.json.gz
    python syllable_lm.py --build --extra-text train.json  # also count speech transcripts
    python syllable_lm.py --decode "ni hao wo shi"
"""

import argparse
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from pinyin_units import char_syllables

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
DEFAULT_LM_DIR = HERE / "syllable_lm_runs"
DEFAULT_SOURCES = [DATA / "corpus_zh_starter.txt"]
CHAT_SOURCE = DATA / "dialogue" / "pairs.json"
CHAT_WEIGHT = 20
DISCOUNT, MAX_DISCOUNT = 0.4, 3.0     # chosen on 400 held-out spoken sentences (val, never test)
BEAM = 40
CANDIDATES = 40         # "zhi" alone has 30+ common characters; 12 cut out 智
MIN_BIGRAM = 2          # bigrams seen once are dropped from the saved model (size)
MIN_TRIGRAM = 4
UNKNOWN_LOGPROB = -15.0  # a syllable no known character has; about a very rare character
BOS = "<s>"


class SyllableLM:
    def __init__(self, unigram: dict, bigram: dict, emission: dict, trigram: dict | None = None):
        self.unigram = unigram                      # char -> count
        self.bigram = bigram                        # prev -> {char: count}
        self.emission = emission                    # syllable -> {char: count}
        self.trigram = trigram or {}                # prev two chars -> {char: count}
        self.trigram_totals = {p: sum(n.values()) for p, n in self.trigram.items()}
        self.total = sum(unigram.values()) or 1
        self.prev_totals = {p: sum(n.values()) for p, n in bigram.items()}
        self._freed: dict[str, tuple] = {}
        self.char_totals = Counter()
        for chars in emission.values():
            for c, n in chars.items():
                self.char_totals[c] += n
        self._candidates = {
            s: sorted(chars, key=lambda c: -chars[c])[:CANDIDATES] for s, chars in emission.items()
        }

    # -- training ---------------------------------------------------------
    @classmethod
    def train(cls, texts: list[tuple[str, int]], min_bigram: int = MIN_BIGRAM,
              min_trigram: int = MIN_TRIGRAM) -> "SyllableLM":
        """texts: (text, weight) pairs. Bigrams counted fewer than min_bigram
        times are dropped (keeps the saved model small on a big corpus)."""
        unigram, emission = Counter(), defaultdict(Counter)
        bigram, trigram = defaultdict(Counter), defaultdict(Counter)
        for text, weight in texts:
            for line in text.splitlines():
                pairs = char_syllables(line)
                before, prev = BOS, BOS
                for char, syl in pairs:
                    unigram[char] += weight
                    emission[syl][char] += weight
                    bigram[prev][char] += weight
                    trigram[before + prev][char] += weight
                    before, prev = prev, char

        def prune(counts, minimum):
            kept = ((p, {c: n for c, n in nxt.items() if n >= minimum}) for p, nxt in counts.items())
            return {p: nxt for p, nxt in kept if nxt}

        return cls(dict(unigram), prune(bigram, min_bigram), {s: dict(c) for s, c in emission.items()},
                   prune(trigram, min_trigram))

    def save(self, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "lm.json.gz"
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump({"unigram": self.unigram, "bigram": self.bigram, "emission": self.emission,
                       "trigram": self.trigram}, f,
                      ensure_ascii=False)
        return path

    @classmethod
    def load(cls, out_dir: Path = DEFAULT_LM_DIR) -> "SyllableLM | None":
        path = Path(out_dir) / "lm.json.gz"
        if not path.exists():
            return None
        with gzip.open(path, "rt", encoding="utf-8") as f:
            d = json.load(f)
        return cls(d["unigram"], d["bigram"], d["emission"], d.get("trigram"))

    # -- scoring ----------------------------------------------------------
    def _discounted(self, context: str, nxt: dict | None, total: int, char: str, shorter: float) -> float:
        """Absolute discounting: every character seen after this context gives
        up DISCOUNT x its count (at most MAX_DISCOUNT), and that probability is shared out
        according to the shorter context."""
        if not nxt:
            return shorter
        if context not in self._freed:            # rare characters have less than `cut` to give up
            cut = min(DISCOUNT * total / len(nxt), MAX_DISCOUNT)
            self._freed[context] = cut, sum(min(n, cut) for n in nxt.values()) / total
        cut, freed = self._freed[context]
        return max(nxt.get(char, 0) - cut, 0.0) / total + freed * shorter

    def _log_transition(self, before: str, prev: str, char: str) -> float:
        p = (self.unigram.get(char, 0) + 1) / (self.total + len(self.unigram) + 1)
        p = self._discounted(prev, self.bigram.get(prev), self.prev_totals.get(prev, 0), char, p)
        context = before + prev
        return math.log(self._discounted(context, self.trigram.get(context), self.trigram_totals.get(context, 0), char, p))

    def _log_emission(self, syllable: str, char: str) -> float:
        return math.log(self.emission[syllable][char] / self.char_totals[char])

    def decode(self, syllables: list[str]) -> str:
        """Most likely characters for toneless syllables. A syllable the
        model has never seen is kept as pinyin rather than guessed."""
        return self.decode_scored(syllables)[0]

    def decode_scored(self, syllables: list[str]) -> tuple[str, float]:
        """(characters, log-probability). The score lets the recognizer
        compare several things it may have heard: the one that makes a more
        plausible sentence wins."""
        # hypotheses are grouped by their last two characters: only those
        # influence what follows, so only the best one of each group survives
        beams = {(BOS, BOS): (0.0, "")}
        for syl in syllables:
            new = {}
            cands = [(c, self._log_emission(syl, c)) for c in self._candidates.get(syl, ())]
            for (before, prev), (score, text) in beams.items():
                if not cands:
                    new[(prev, syl)] = max(new.get((prev, syl), (-math.inf, "")),
                                           (score + UNKNOWN_LOGPROB, text + syl))
                for c, emit in cands:
                    total = score + emit + self._log_transition(before, prev, c)
                    if total > new.get((prev, c), (-math.inf, ""))[0]:
                        new[(prev, c)] = (total, text + c)
            beams = dict(sorted(new.items(), key=lambda kv: -kv[1][0])[:BEAM])
        score, text = max(beams.values())
        return text, score


def build(sources: list[Path] = DEFAULT_SOURCES, chat_path: Path = CHAT_SOURCE,
          extra_text: list[Path] = (), out_dir: Path = DEFAULT_LM_DIR, plain_text: list[Path] = ()) -> SyllableLM:
    texts = []
    for src in [*sources, *plain_text]:
        if Path(src).exists():
            texts.append((Path(src).read_text(encoding="utf-8"), 1))
    if Path(chat_path).exists():
        pairs = json.loads(Path(chat_path).read_text(encoding="utf-8"))
        texts.append(("\n".join(f'{p.get("prompt", "")}\n{p.get("reply", "")}' for p in pairs), CHAT_WEIGHT))
    for extra in extra_text:
        records = json.loads(Path(extra).read_text(encoding="utf-8"))
        # many people read the same sentence; count it once
        texts.append(("\n".join(dict.fromkeys(r["text"] for r in records)), CHAT_WEIGHT))
    lm = SyllableLM.train(texts)
    lm.save(Path(out_dir))
    return lm


def main():
    ap = argparse.ArgumentParser(description="Build / query the syllable -> character language model")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--extra-text", type=Path, nargs="*", default=[],
                    help='speech manifests [{"audio":..., "text":...}] whose transcripts are also counted')
    ap.add_argument("--plain-text", type=Path, nargs="*", default=[],
                    help="more UTF-8 text files (one sentence per line, Traditional Chinese)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_LM_DIR)
    ap.add_argument("--decode", help='space-separated toneless syllables, e.g. "ni hao"')
    args = ap.parse_args()
    if args.build:
        lm = build(extra_text=args.extra_text, out_dir=args.out_dir, plain_text=args.plain_text)
        print(f"built: {len(lm.unigram)} characters, {len(lm.emission)} syllables -> {args.out_dir}")
    if args.decode:
        lm = SyllableLM.load(args.out_dir)
        if lm is None:
            ap.error("no model yet: run --build first")
        print(lm.decode(args.decode.split()))


if __name__ == "__main__":
    main()
