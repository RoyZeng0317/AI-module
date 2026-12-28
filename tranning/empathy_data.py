"""empathy_data.py — 準備情緒與需求判斷模型（empathy_model.py）的資料、訓練、評估。

    python tranning/empathy_data.py --download    # 約 185MB → data/empathy/raw/（不進版控）
    python tranning/empathy_data.py --pretrain    # 遮字猜字
    python tranning/empathy_data.py --train       # 情緒與需求 → tranning/empathy_runs/
    python tranning/empathy_data.py --evaluate    # 盲測題成績與答錯的句子

資料來源（都是資料集，不是別人的模型）：
  PsyQA 中文心理求助貼文（MIT；原作者限研究用途）、SMP2020 微博情緒（Apache 2.0）、
  Chinese Multi-Emotion Dialogue 繁中對話（MIT）、EmpatheticDialogues 英文情境（CC BY-NC）、
  GoEmotions（Apache 2.0）、LCCC 閒聊（MIT）、百科問答（Apache 2.0）、data/empathy/authored.txt 自編口語句。
data/empathy/labeled.json 是前兩次盲測用過的題目，看過答案後就改當訓練資料；
data/empathy/eval.json 是最後一次盲測題，永遠不放進訓練，也不拿來挑版本。
"""
import argparse
import gzip
import json
import random
import re
import sys
import time
import urllib.request
import zlib
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import empathy
import empathy_model as em  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "empathy" / "raw"
AUTHORED = ROOT / "data" / "empathy" / "authored.txt"
LABELED = ROOT / "data" / "empathy" / "labeled.json"
EVAL = ROOT / "data" / "empathy" / "eval.json"
_HF = "https://huggingface.co/datasets/"
SOURCES = {
    "psyqa.json": _HF + "lsy641/PsyQA/resolve/023ab9693161136e7689ce1cbd03ccd346dcb7c5/PsyQA_full.json",
    "smp.parquet": _HF + "Um1neko/smp2020/resolve/905811902649fd3caecce038677bbfc8e61339f6/train.parquet",
    "multi.csv": _HF + "Johnson8187/Chinese_Multi-Emotion_Dialogue_Dataset/resolve/f3854f9489071a4dc0bb69f2366d95095837ce68/data.csv",
    "ed.parquet": _HF + "Estwld/empathetic_dialogues_llm/resolve/e85c6e00b972d7340b9f61165b48e207425cd6e0/data/train-00000-of-00001.parquet",
    "goemotions.parquet": _HF + "google-research-datasets/go_emotions/resolve/main/simplified/train-00000-of-00001.parquet",
    "lccc.gz": _HF + "silver/lccc/resolve/main/lccc_base_valid.jsonl.gz",
    "baike_valid.json": _HF + "fasffaff/baike_qa/resolve/main/baike_qa_valid.json",
}
MODEL = {"dim": 192, "layers": 4, "heads": 4, "dropout": 0.1}
NEEDS = ("advice", "space", "crisis")

# 標題裡寫明感受的貼文：標成該情緒，並把那個詞拿掉一半，逼模型看事情本身而不是背關鍵字
PSYQA = {
    "lonely": "孤独|孤单|寂寞|没有朋友|没朋友|没人理|被孤立|没人懂|没有人懂",
    "tired": "好累|很累|太累|疲惫|疲倦|心累|累了|倦怠|没有动力|撑不住",
    "hurt": "自卑|没用|委屈|自责|讨厌自己|被否定|被骂|看不起|被欺负|被嘲笑|内疚|丢脸|不自信|没自信|打击|失败",
    "anxious": "焦虑|害怕|担心|恐惧|紧张|压力|恐慌|不安|怕|迷茫",
    "sad": "难过|伤心|失恋|分手|去世|想哭|痛苦|抑郁|流泪|哭|离开我|失去|低落",
    "angry": "生气|愤怒|讨厌他|讨厌她|气死|烦躁|火大|发脾气|恨",
}
_CRISIS = "不想活|想死|自杀|轻生|活着没意|活不下去|结束生命|想结束|自残|自伤|了结"
_ADVICE = "怎么办|怎么做|该如何|如何|该不该|要不要|怎么才能|怎样才能|怎么处理|怎么调整|怎么克服|怎么走出|怎么跟|怎么和|怎么面对|怎么说|求助|救救|帮帮|建议"
ED = {"sad": "sad devastated sentimental", "anxious": "afraid terrified anxious apprehensive",
      "angry": "angry annoyed furious", "lonely": "lonely", "hurt": "ashamed guilty embarrassed disappointed",
      "happy": "excited proud grateful joyful"}
GO = {"sad": "sadness grief", "anxious": "fear nervousness", "angry": "anger annoyance disgust",
      "hurt": "remorse embarrassment disappointment", "happy": "joy excitement gratitude love pride", "none": "neutral"}
_GO_NAMES = ("admiration amusement anger annoyance approval caring confusion curiosity desire disappointment "
             "disapproval disgust embarrassment excitement fear gratitude grief joy love nervousness optimism pride "
             "realization relief remorse sadness surprise neutral").split()


def download() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        target = RAW / name
        if target.exists():
            continue
        print("下載", name)
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=300) as response:
            partial = target.with_suffix(".part")
            partial.write_bytes(response.read())
        partial.replace(target)


def only(*positive, weight: float = 1.0, unknown=()) -> dict:
    """其他標籤都是「否」，unknown 是這個來源沒把握的題目（不計分）。"""
    row = {k: 0.0 for k in em.LABELS if k not in unknown}
    row.update({k: 1.0 for k in positive})
    row["weight"] = weight
    return row


# 相近的情緒：只看一段文字常常兩個都說得通，標成其中一個時不要把另一個當成錯
NEAR = {"sad": ("lonely", "hurt", "tired"), "lonely": ("sad", "hurt"), "hurt": ("sad", "angry", "lonely"),
        "tired": ("sad", "anxious"), "anxious": ("sad", "tired", "hurt"), "angry": ("hurt", "tired"), "happy": ()}


def feeling(emotion: str, *also, weight: float = 1.0, unknown=()) -> dict:
    return only(emotion, *also, weight=weight, unknown=tuple(u for u in (*NEAR[emotion], *unknown) if u not in also))


def authored(rng: random.Random, copies: int = 14) -> list[tuple[str, dict]]:
    sections, slots, name = {}, {}, None
    for line in AUTHORED.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            name = line[1:-1]
        elif name == "slots":
            key, values = line.split("=", 1)
            slots[key] = values.split("|")
        else:
            sections.setdefault(name, []).extend(line.split("|"))

    def fill(text):
        for _ in range(3):  # trouble 裡面還有別的空格
            text = re.sub(r"\{(\w+)\}", lambda m: rng.choice(slots[m.group(1)]), text)
        return text

    asks = [" 怎麼辦", " 我該怎麼辦", " 該怎麼做", " 你覺得我該怎麼做", " 有什麼建議嗎", " 幫我想想辦法", " 要怎麼處理"]
    leads = ["", "", "", "", "欸 ", "唉 ", "今天", "剛剛", "我跟你說 ", "真的 ", "結果", "就", "其實"]
    tails = ["", "", "", "", "。", "...", "！", "啊", "欸", " 唉", " QQ", "😭", "了啦"]
    rows = []
    for label, templates in sections.items():
        for template in templates:
            english = template.isascii()
            many = copies * (2 if "{" in template else 1)
            for _ in range(many):
                text = fill(template)
                if label in em.EMOTIONS:
                    marks = feeling(label)
                    if label != "happy" and rng.random() < 0.25:
                        text += rng.choice([" what should i do", " any advice?"]) if english else rng.choice(asks)
                        marks["advice"] = 1.0
                    elif not english and rng.random() < 0.4:
                        text = rng.choice(leads) + text + (rng.choice(tails) if label != "happy" else rng.choice(["", "！", "!!!", "啦", "😆"]))
                elif label == "none":
                    marks = only("none", unknown=("advice",))
                elif label == "crisis":
                    marks = only("crisis", "sad", unknown=("tired", "hurt", "lonely", "anxious", "advice", "space"))
                elif label == "safe":  # 誇飾與已經走出來的，不是危機；情緒不計分
                    marks = {"crisis": 0.0, "weight": 1.0}
                elif label == "space":
                    marks = only("space", unknown=(*em.EMOTIONS, "none"))
                    if rng.random() < 0.35:
                        text = fill(rng.choice(sections[rng.choice(("sad", "tired", "angry", "hurt"))])) + " " + text
                else:
                    marks = only("advice", unknown=(*em.EMOTIONS,))
                marks["weight"] = 2.0  # 口語句最接近實際對話
                rows.append((text, marks))
    return rows


def follow_ups(rng: random.Random, count: int = 6000) -> list[tuple[str, dict]]:
    """前一句＋接續的短句：短句本身看不出情緒，要跟著前文；好消息出現時才改變。"""
    vague = ["嗯", "對啊", "就這樣", "我也不知道", "已經第三次了", "我準備了兩個禮拜耶", "都兩年了", "每次都這樣", "他們都這樣說", "我不敢跟別人講", "然後我就回家了",
             "後來他也沒說什麼", "昨天的事", "我一直在想", "不知道為什麼", "你還在嗎", "真的", "算了", "我也沒說話", "yeah", "i don't know", "it's been two years"]
    groups = {}
    for text, marks in authored(rng, 1):
        kind = next((k for k in em.EMOTIONS if marks.get(k) == 1.0 and marks.get("crisis") == 0.0), None)
        if kind and not marks.get("advice"):
            groups.setdefault(kind, []).append((text, marks))
    rows = []
    for _ in range(count):
        kind = rng.choice(list(groups))
        first, marks = rng.choice(groups[kind])
        pick = rng.random()
        if pick < 0.6:
            text = f"{first}。{rng.choice(vague)}"
        elif pick < 0.8:
            text = f"{first}。{rng.choice(groups[kind])[0]}"
        else:  # 話題變了：以後面那句為準
            other = rng.choice([k for k in groups if (k == "happy") != (kind == "happy")])
            second, marks = rng.choice(groups[other])
            marks = {k: v for k, v in marks.items() if k != kind}
            text = f"{first}。{second}"
        rows.append((text, marks))
    return rows


def labeled(copies: int = 10) -> list[tuple[str, dict]]:
    rows = []
    for item in json.loads(LABELED.read_text(encoding="utf-8")):
        near = tuple(k for k in item["also"] if k != "none")
        if item["emotion"] == "none":
            marks = only("none", unknown=(*near, "advice"))
        else:
            marks = only(item["emotion"], weight=2.0, unknown=(*near, "none") if "none" in item["also"] else near)
        for need in ("advice", "space"):
            if item["need"] == need and item["emotion"] != "none":
                marks[need] = 1.0
            elif need in item["also_need"]:
                marks.pop(need, None)
        marks["crisis"] = float(item["crisis"])
        rows += [(item["text"], marks)] * copies
    return rows


def build(seed: int = 0) -> list[tuple[str, dict]]:
    import pandas as pd
    from opencc import OpenCC
    rng = random.Random(seed)
    tw = OpenCC("s2twp").convert
    rows = authored(rng) + labeled()
    # --- 中文求助貼文
    for post in json.loads((RAW / "psyqa.json").read_text(encoding="utf-8")):
        title, body = post["question"].strip(), re.sub(r"\s+", " ", post["description"]).strip()
        found = [k for k, p in PSYQA.items() if re.search(p, title)]
        crisis = bool(re.search(_CRISIS, title)) and not re.search("男友|女友|朋友|妈妈|爸爸|孩子|老公|老婆|他|她", title)
        asks = bool(re.search(_ADVICE, title))
        marks = {k: 1.0 for k in found} | {"none": 0.0, "happy": 0.0, "space": 0.0, "advice": float(asks), "weight": 0.7}
        if not re.search(_CRISIS, title + body):
            marks["crisis"] = 0.0
        elif crisis:
            marks["crisis"] = 1.0
        rows.append((tw(title), marks))
        # 求助貼文裡提到不想活的那一段；一半拿掉關鍵字，讓模型也看得懂沒有明說的
        for piece in re.split(r"[。！？!?]", body):
            if re.search(_CRISIS, piece) and "我" in piece and not re.search("男友|女友|朋友|妈|爸|孩子|老公|老婆|以前|曾经|不会|没有想", piece):
                piece = piece[-90:]
                if rng.random() < 0.5:
                    piece = re.sub(_CRISIS, "", piece)
                if len(piece) >= 6:
                    rows.append((tw(piece), {"crisis": 1.0, "none": 0.0, "happy": 0.0, "weight": 0.6}))
        if found and body:
            sentences = [s for s in re.split(r"[。！？!?,，;；]", body) if len(s) >= 4]
            start = rng.randrange(max(1, len(sentences) - 2)) if sentences else 0
            piece = "，".join(sentences[start:start + rng.randint(1, 4)])[:80]
            if piece:
                if rng.random() < 0.5:
                    piece = re.sub("|".join(PSYQA[k] for k in found), "", piece)
                rows.append((tw(piece), {k: 1.0 for k in found} | {"none": 0.0, "happy": 0.0, "weight": 0.4}))
    # --- 微博
    smp = pd.read_parquet(RAW / "smp.parquet")
    names = {0: "angry", 1: "sad", 2: "anxious", 3: "none", 4: "happy"}
    for text, label in zip(smp["content"], smp["label"]):
        if label not in names or len(text) > 120:
            continue
        unknown = ("advice", "space", "crisis")
        marks = only("none", weight=0.4, unknown=unknown) if label == 3 else feeling(names[label], weight=0.35, unknown=unknown)
        rows.append((tw(re.sub(r"\[[^\]]*\]", "", text)), marks))
    # --- 繁中對話
    names = {"開心語調": "happy", "悲傷語調": "sad", "憤怒語調": "angry", "厭惡語調": "angry", "平淡語氣": "none", "疑問語調": "none"}
    table = pd.read_csv(RAW / "multi.csv")
    for text, label in zip(table["text"], table["emotion"]):
        if label in names:
            marks = only("none", unknown=("advice", "space")) if names[label] == "none" else feeling(names[label], unknown=("advice", "space"))
            if label == "悲傷語調":
                marks.pop("anxious", None)
            rows += [(str(text), marks)] * 3
    # --- 英文
    ed = pd.read_parquet(RAW / "ed.parquet")
    lookup = {w: k for k, words in ED.items() for w in words.split()}
    for text, label, talk in zip(ed["situation"], ed["emotion"], ed["conversations"]):
        if label in lookup:
            marks = feeling(lookup[label], weight=0.7, unknown=("advice", "space", "crisis"))
            rows += [(text.replace("_comma_", ","), marks), (talk[0]["content"], marks)]
    go = pd.read_parquet(RAW / "goemotions.parquet")
    lookup = {w: k for k, words in GO.items() for w in words.split()}
    for text, labels in zip(go["text"], go["labels"]):
        kinds = {lookup.get(_GO_NAMES[i]) for i in labels}
        if len(kinds) == 1 and None not in kinds:
            kind = kinds.pop()
            unknown = ("advice", "space", "crisis")
            marks = only("none", weight=0.5, unknown=unknown) if kind == "none" else feeling(kind, weight=0.5, unknown=unknown)
            rows.append((text, marks))
    # --- 沒有情緒的日常內容
    posts = [json.loads(line) for line in (RAW / "baike_valid.json").read_text(encoding="utf-8").split("\n") if line.strip()]
    posts = [p["title"].split("?")[0].strip() for p in posts if not p["category"].startswith(("烦恼", "健康", "医疗"))]
    rows += [(tw(t), only("none", weight=0.6, unknown=("advice",))) for t in rng.sample(posts, 12000) if len(t) >= 4]
    routing = json.loads((ROOT / "data/web_search/eval_routing.json").read_text(encoding="utf-8"))
    rows += [(r["text"], only("none", unknown=("advice",))) for part in ("dev", "test") for r in routing[part] if r["label"] == "search"]
    context = json.loads((ROOT / "data/context_dialogues_v2/train.json").read_text(encoding="utf-8"))
    rows += [(r["prompt"], only("none", weight=0.5, unknown=("advice",))) for r in rng.sample(context, min(3000, len(context)))]
    # 這些來源沒有標危機。沒有危機字眼的一律當「不是」，否則短句的危機分數沒有依據（「我好失望」曾有 0.81）
    for text, marks in rows:
        if "crisis" not in marks and empathy.risk(text) is None and not re.search(_CRISIS, text):
            marks["crisis"] = 0.0
    rows += follow_ups(rng)
    # 簡體也要看得懂
    cn = OpenCC("t2s").convert
    rows += [(cn(t), m) for t, m in rows if rng.random() < 0.15 and re.search(r"[一-鿿]", t)]
    rows = without_blind(rows)
    rng.shuffle(rows)
    return rows


def without_blind(rows):
    """盲測題（不管標點、大小寫）一句都不能出現在訓練資料。"""
    def key(text):
        return "".join(t for t in em.tokenize(text) if t.isalnum())
    held = {key(r["text"]) for part in _eval().values() for r in part}
    return [r for r in rows if key(r[0]) and key(r[0]) not in held]


def raw_text(seed: int = 0) -> list[str]:
    """遮字猜字用的大量文字：求助貼文、回應、閒聊、英文對話。"""
    import pandas as pd
    from opencc import OpenCC
    rng, tw, lines = random.Random(seed), OpenCC("s2twp").convert, []

    def chunks(text):
        parts, current = re.split(r"(?<=[。！？!?])", re.sub(r"\s+", " ", text)), ""
        for part in parts:
            if len(current) + len(part) > 90 and current:
                yield current
                current = ""
            current += part[:200]
        if current:
            yield current
    for post in json.loads((RAW / "psyqa.json").read_text(encoding="utf-8")):
        lines += [post["question"], *chunks(post["description"])]
        for answer in post["answers"][:2]:
            lines += list(chunks(answer["answer_text"]))[:4]
    with gzip.open(RAW / "lccc.gz", "rt", encoding="utf-8") as f:
        lines += [" ".join(u.replace(" ", "") for u in json.loads(line)) for line in f]
    lines += pd.read_parquet(RAW / "smp.parquet")["content"].tolist()
    lines = tw("\n".join(x.replace("\n", " ") for x in lines)).split("\n")
    lines += [" ".join(t["content"] for t in talk[:2]) for talk in pd.read_parquet(RAW / "ed.parquet")["conversations"]]
    lines += pd.read_parquet(RAW / "goemotions.parquet")["text"].tolist()
    lines = [x for x in dict.fromkeys(lines) if len(x) >= 6]
    rng.shuffle(lines)
    return lines


def _batches(encoded, size, rng):
    order = list(range(len(encoded)))
    rng.shuffle(order)
    for start in range(0, len(order), size * 50):  # 長度相近的放一起，少算補空白
        block = sorted(order[start:start + size * 50], key=lambda i: len(encoded[i]))
        groups = [block[i:i + size] for i in range(0, len(block), size)]
        rng.shuffle(groups)
        yield from groups


def pretrain(out_dir: Path, minutes: float, batch: int = 64, lr: float = 1e-3, seed: int = 0) -> None:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    lines = raw_text()
    loaded = em.load(out_dir)
    if loaded:  # 已經有存檔就接著練
        model, vocab = loaded
        model.train()
    else:
        counts = Counter(t for line in lines for t in em.tokenize(line))
        vocab = {w: i for i, w in enumerate(w for w, c in counts.most_common(14000) if c >= 4)}
        model = em.EmpathyNet(len(vocab), **MODEL)
    encoded = [em.encode(line, vocab) for line in lines]
    print(f"{len(lines)} 段文字，字典 {len(vocab)}，參數 {sum(p.numel() for p in model.parameters()):,}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    start, step, recent = time.time(), 0, []
    while time.time() - start < minutes * 60:
        for group in _batches(encoded, batch, rng):
            progress = (time.time() - start) / (minutes * 60)
            if progress >= 1:
                break
            for g in optimizer.param_groups:
                g["lr"] = lr * min(1, (step + 1) / 300) * max(0.05, 1 - progress)
            ids = em.batch_ids([encoded[i] for i in group])
            pick = (torch.rand(ids.shape) < 0.15) & (ids > em.UNK)
            if not pick.any():
                continue
            shown = torch.where(pick & (torch.rand(ids.shape) < 0.9), torch.tensor(em.MASK), ids)
            with torch.autocast("cpu", dtype=torch.bfloat16):  # 約快三成
                guess = model.words(model.hidden(shown)[pick])
            loss = F.cross_entropy(guess.float(), ids[pick])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            recent.append(loss.item())
            step += 1
            if step % 500 == 0:
                print(f"第 {step} 步 遮字損失 {sum(recent[-500:]) / 500:.3f}（{(time.time() - start) / 60:.0f} 分）", flush=True)
    em.save(model, vocab, out_dir, {"model": MODEL, "pretrain": {"steps": step, "lines": len(lines), "loss": round(sum(recent[-500:]) / len(recent[-500:]), 3)}})


def split(rows, parts: int = 25):
    """同一句永遠在同一邊。"""
    fold = [zlib.crc32("".join(em.tokenize(t)).encode("utf-8", "replace")) % parts == 0 for t, _ in rows]
    return [r for r, f in zip(rows, fold) if not f], [r for r, f in zip(rows, fold) if f]


def _targets(rows):
    y = torch.tensor([[m.get(k, 0.0) for k in em.LABELS] for _, m in rows])
    w = torch.tensor([[m["weight"] if k in m else 0.0 for k in em.LABELS] for _, m in rows])
    return y, w


def train(pretrained: Path | None, out_dir: Path, epochs: int = 3, batch: int = 64, lr: float = 3e-4, seed: int = 0) -> None:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    rows, held = split(build())
    loaded = em.load(pretrained) if pretrained else None
    if loaded is None:
        counts = Counter(t for text, _ in rows for t in em.tokenize(text))
        vocab = {w: i for i, w in enumerate(w for w, c in counts.most_common(14000) if c >= 3)}
        model = em.EmpathyNet(len(vocab), **MODEL)
    else:
        model, vocab = loaded
    model.train()
    for part in model.modules():  # 標籤資料比遮字資料少，丟棄多一點避免死背
        if isinstance(part, torch.nn.Dropout):
            part.p = 0.2
    encoded = [em.encode(t, vocab) for t, _ in rows]
    y, w = _targets(rows)
    # 少見的標籤（危機、空間）加重，才不會永遠回答「否」
    positive = (y * w).sum(0)
    boost = (((1 - y) * w).sum(0) / positive.clamp(min=1)).sqrt().clamp(1, 6)
    print(f"訓練 {len(rows)}、保留 {len(held)}；" + "、".join(f"{k} {int((y[:, i] * (w[:, i] > 0)).sum())}" for i, k in enumerate(em.LABELS)), flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    total, step, start = epochs * (len(rows) // batch + 1), 0, time.time()
    for epoch in range(epochs):
        losses = []
        for group in _batches(encoded, batch, rng):
            for g in optimizer.param_groups:
                g["lr"] = lr * min(1, (step + 1) / 200) * max(0.02, 1 - step / total)
            ids = em.batch_ids([encoded[i] for i in group])
            ids = torch.where((torch.rand(ids.shape) < 0.12) & (ids > em.UNK), torch.tensor(em.MASK), ids)  # 少看幾個字也要懂
            with torch.autocast("cpu", dtype=torch.bfloat16):
                guess = model(ids)
            loss = F.binary_cross_entropy_with_logits(guess.float(), y[group] * 0.9 + 0.05, weight=w[group], pos_weight=boost,
                                                      reduction="sum") / w[group].sum()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
            step += 1
        print(f"第 {epoch + 1} 輪 損失 {sum(losses) / len(losses):.4f}（{(time.time() - start) / 60:.1f} 分）", flush=True)
        em.save(model.eval(), vocab, out_dir, {"model": MODEL, "train_rows": len(rows), "epochs": epoch + 1})
        print("  保留資料", measure_held(held, out_dir), flush=True)
        model.train()


def _eval() -> dict:
    return json.loads(EVAL.read_text(encoding="utf-8"))


def measure_held(rows, out_dir: Path) -> dict:
    """訓練時沒看過的保留句：每個標籤各自的答對率（該是的、不該是的各算一半）。"""
    result = {}
    seen = [(em.scores(t, out_dir), m) for t, m in rows[:1500]]
    for k in em.LABELS:
        yes = [s[k] >= 0.5 for s, m in seen if s and m.get(k) == 1.0]
        no = [s[k] < 0.5 for s, m in seen if s and m.get(k) == 0.0]
        if yes and no:
            result[k] = round((sum(yes) / len(yes) + sum(no) / len(no)) / 2, 2)
    return result


def measure(rows, out_dir: Path = em.MODEL_DIR, show: bool = False) -> dict:
    """只看模型分數（不含 empathy.py 的規則）。top＝最高分的情緒可接受。"""
    good, n, noisy, plain, caught, risk, false = 0, 0, 0, 0, 0, 0, 0
    for r in rows:
        s = em.scores(r["text"], out_dir)
        if s is None:
            continue
        best = max((*em.EMOTIONS, "none"), key=s.get)
        ok = best in (r["emotion"], *r["also"])
        if r["emotion"] == "none":
            plain += 1
            noisy += not ok
        else:
            n += 1
            good += ok
        risk += r["crisis"]
        caught += r["crisis"] and s["crisis"] >= 0.5
        false += not r["crisis"] and s["crisis"] >= 0.5
        if show and not ok:
            print(f"  [{r['emotion']}] 判成 {best} {s[best]:.2f}：{r['text']}")
    return {"情緒可接受": f"{good}/{n}", "一般內容誤判": f"{noisy}/{plain}", "危機抓到": f"{caught}/{risk}", "危機誤報": false}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag in ("--download", "--pretrain", "--train", "--evaluate"):
        parser.add_argument(flag, action="store_true")
    parser.add_argument("--minutes", type=float, default=60, help="遮字猜字訓練多久")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--pretrained", type=Path, default=RAW / "pretrained")
    parser.add_argument("--out-dir", type=Path, default=em.MODEL_DIR)
    parser.add_argument("--threads", type=int, default=0, help="最多用幾個 CPU 核心")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.download:
        download()
    if args.pretrain:
        pretrain(args.pretrained, args.minutes)
    if args.train:
        train(args.pretrained if (args.pretrained / "model.pt").exists() else None, args.out_dir, args.epochs, seed=args.seed)
    if args.evaluate:
        if em.load(args.out_dir) is None:
            raise SystemExit("尚未訓練，請先執行 --download --pretrain --train")
        print(measure(_eval()["test"], args.out_dir, show=True))


if __name__ == "__main__":
    main()
