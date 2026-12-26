"""search_intent_data.py — 準備 search_intent.py 的訓練資料、訓練、評估。

    python tranning/search_intent_data.py --download   # 約 95MB → data/web_search/raw/（不進版控）
    python tranning/search_intent_data.py --train      # CPU 約 1 分鐘 → tranning/search_intent_runs/
    python tranning/search_intent_data.py --curve      # 不同資料量的準確度比較
    python tranning/search_intent_data.py --evaluate

資料來源（全部是資料集，不是別人的模型）：
  需要上網：DRCD 繁中閱讀測驗問題（CC BY-SA 3.0）、SQuAD 英文問題（CC BY-SA 4.0）、
            NQ-open 真實 Google 查詢（CC BY-SA 3.0）、WebQA 與百科問答的真實中文提問（Apache 2.0）、
            下方樣板 × 從 DRCD／SQuAD 答案抽出的名詞
  不需上網：LCCC 中文閒聊（MIT，簡轉繁）、GoEmotions 英文留言（Apache 2.0）、
            data/dialogue/pairs.json、下方個人對話／文字處理樣板
data/web_search/eval_routing.json 是獨立人工題，永遠不放進訓練。
"""
import argparse
import gzip
import json
import random
import re
import sys
import urllib.request
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import search_intent  # noqa: E402
from fine_segmenter import canonical  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "web_search" / "raw"
EVAL = ROOT / "data" / "web_search" / "eval_routing.json"
_HF = "https://huggingface.co/datasets/"
SOURCES = {
    "drcd_train.json": _HF + "cerulean-works/drcd/resolve/main/original/DRCD_training.json",
    "drcd_dev.json": _HF + "cerulean-works/drcd/resolve/main/original/DRCD_dev.json",
    "squad_dev.parquet": _HF + "rajpurkar/squad/resolve/main/plain_text/validation-00000-of-00001.parquet",
    "lccc_valid.jsonl.gz": _HF + "silver/lccc/resolve/main/lccc_base_valid.jsonl.gz",
    "goemotions.parquet": _HF + "google-research-datasets/go_emotions/resolve/main/simplified/train-00000-of-00001.parquet",
    "nq_train.parquet": _HF + "google-research-datasets/nq_open/resolve/main/nq_open/train-00000-of-00001.parquet",
    "webqa_train.json": _HF + "suolyer/webqa/resolve/main/train.json",
    "baike_valid.json": _HF + "fasffaff/baike_qa/resolve/main/baike_qa_valid.json",
}

# 短句樣板：DRCD／SQuAD 都是考題式長問句，跟聊天時的短問法差很多，需要補這一塊
SEARCH_ZH = """{e}是誰|{e}是誰啊|誰是{e}|{e}是什麼|什麼是{e}|{e}什麼意思|介紹一下{e}|介紹{e}|說說{e}|想了解{e}|我想知道{e}
{e}在哪裡|{e}在哪|{e}在哪個國家|{e}在哪個城市|{e}怎麼去|去{e}要多久|{e}到{f}多遠|{e}到{f}要多久|從{e}到{f}的距離
{e}多少錢|{e}價格|{e}現在多少錢|{e}今天價格多少|{e}賣多少|{e}又漲價了嗎|{e}降價了嗎|{e}門票多少錢
{e}什麼時候開始|{e}什麼時候上市|{e}什麼時候上映|{e}幾點開門|{e}幾點關門|{e}營業時間|{e}開放時間|{e}是哪一年的事|{e}哪一年成立|{e}哪一年結束
{e}有多高|{e}有多大|{e}有多重|{e}有多長|{e}幾公尺|{e}有幾個人|{e}人口多少|{e}面積多大|{e}有多少|{e}的熱量
{e}最新消息|{e}最近怎麼了|{e}最近的新聞|最近{e}的消息|{e}現在怎麼樣了|今天{e}有什麼新聞|{e}新聞|{e}最新版本|{e}最新款
為什麼{e}會{f}|{e}為什麼那麼有名|{e}的原因|{e}的原理|{e}的歷史|{e}的由來|{e}有哪些種類|{e}有哪些症狀|{e}有什麼功能|{e}的特色
{e}怎麼做|{e}怎麼煮|{e}怎麼用|怎麼申請{e}|如何申請{e}|{e}怎麼辦理|{e}要怎麼保養|{e}可以吃嗎|{e}能不能吃|{e}安全嗎
{e}的作者|{e}的作者是誰|{e}是誰寫的|{e}是誰發明的|誰發明了{e}|誰發現{e}|{e}的創辦人|{e}的執行長|{e}的總統是誰|{e}的首都|{e}是哪家公司的|{e}哪一國的
{e}誰贏了|昨天{e}誰贏|{e}比數|今年{e}冠軍是誰|今年{e}得主|{e}頒給誰|下一屆{e}在哪裡辦|{e}排名|{e}股價|{e}匯率|{e}股票代號
{e}和{f}的差別|{e}跟{f}哪個比較大|{e}和{f}有什麼不同|世界上最大的{e}|台灣最高的{e}|全世界最長的{e}|哪個{e}最多
推薦{e}附近的餐廳|{e}好玩的地方|{e}有什麼好吃的|{e}附近的景點|最近好看的{e}|{e}評價|{e}規格|{e}的規格|幫我找{e}|幫我查{e}|幫我看一下{e}
聽說{e}{f}是真的嗎|請問{e}|有誰知道{e}|{e}會不會來|{e}來了嗎|{e}成功了嗎|{e}還活著嗎|{e}結婚了嗎|{e}幾歲|{e}生日|{e}在哪裡出生|{e}什麼時候過世
{e}有沒有{f}|昨天{e}有沒有{f}|{e}到什麼時候|{e}活動|{e}{f}活動|有沒有{e}要來|最近有{e}嗎"""
SEARCH_EN = """who is {e}|what is {e}|what are {e}|where is {e}|when was {e} built|when was {e} born|where was {e} born|how old is {e}|how tall is {e}
how far is {e} from {f}|how long does {e} take|how much is {e}|how much does {e} cost|price of {e}|current price of {e}|{e} price|{e} stock price
latest news about {e}|{e} news|what happened to {e}|what's new with {e}|did {e} win|who won {e}|who won {e} this year|{e} score|{e} release date
when does {e} start|what time does {e} open|when is {e}|population of {e}|what's the population of {e}|capital of {e}|who is the president of {e}|who is the ceo of {e}
who invented {e}|who wrote {e}|who discovered {e}|why is {e} famous|why does {e} happen|what causes {e}|symptoms of {e}|how does {e} work|history of {e}
tell me about {e}|difference between {e} and {f}|which {e} is the largest|best {e} to buy|is {e} safe|can dogs eat {e}|how do i renew {e}|how to make {e}
how do you cook {e}|how many people live in {e}|largest {e} in the world|did {e} really {f}|where can i buy {e}|how many {e} are there|{e} specs|{e} review"""

# 個人對話樣板。{e} 在這裡放的是同一批名詞，讓模型學句型而不是背名詞
LOCAL_ZH = """你{q}|你今天{q}|你剛剛{q}|你昨天{q}|你最近{q}|你現在{q}|你覺得{q}|我{q}|我今天{q}|我們{q}|他{q}|她{q}|我朋友{q}|我媽{q}
你喜歡{e}嗎|你最喜歡的{e}是什麼|你討厭{e}嗎|你怕{e}嗎|你想去{e}嗎|你有{e}嗎|我喜歡{e}|我買了{e}|我好想去{e}|我昨天去了{e}|我討厭{e}|我在看{e}
我想吃{e}|我不喜歡{e}|我跟你說{e}|我剛剛看完{e}好感動|我夢到{e}|我媽說{e}|我同事很愛{e}|我正在學{e}|陪我聊{e}|我們來聊天吧
幫我寫一篇{e}的作文|幫我寫一首{e}的詩|寫一個{e}的故事|用{e}造句|幫我取一個{e}的名字|幫我想{e}的標題|幫我寫一封信給{e}|幫我寫請假信|幫我寫感謝卡
幫我把這段翻成英文|把上面那句翻譯成中文|把這句話改短一點|這樣寫可以嗎|這句話順嗎|幫我檢查錯字|幫我整理上面的重點|把剛剛的內容再說一次|講慢一點|再解釋一次
你剛才說的是什麼意思|你說的{e}是什麼意思|你剛剛說{e}對嗎|我剛剛說什麼|你記得我說過{e}嗎|你記得我的名字嗎|我叫{e}|你叫什麼名字|你是誰|你幾歲|你住哪
不要上網查|不用查了|別上網搜尋|先不要搜尋|不用幫我查{e}|我只是想聊聊{e}|說個笑話|講個故事|唱首歌|給我一點鼓勵|安慰我一下|跟我玩遊戲|你猜我在哪"""
# 答案在這段對話裡、或要自己算的問題：長得像查資料，上網卻一定查不到
LOCAL_ZH += """
早餐吃什麼好|晚餐吃什麼好呢|等一下要做什麼好|這段程式為什麼會報錯|這段程式哪裡錯了|幫我算一下0打0折|今天天氣真好|天氣變冷了
我的{o}是什麼|我的{o}是哪個|我剛剛說的{o}是什麼|剛才提到的{o}是哪一個|目前的{o}叫什麼|請問我的{o}是什麼|請說出我的{o}|只回答{o}就好|依照剛才的規則回答{o}|我選的{o}是哪個
桌上那個{o}叫什麼|我改成哪個{o}了|我們剛剛決定的{o}是什麼|你還記得我的{o}嗎|我一開始說的{o}是什麼|我{r}叫什麼名字|我{r}幾歲|我{r}喜歡什麼|我{r}在哪裡工作|我住在哪裡|我幾歲|我是誰
剛剛那句話是什麼意思|上一句是什麼意思|這句話是什麼意思|前面說的是哪一個|你剛剛說的是哪個|第二點是什麼意思|上面那個答案是怎麼來的|誰的|哪一個|多少|什麼時候|吃了多少|為什麼這樣
0+0等於多少|0加0等於多少|0乘以0是多少|0除以0|0減0是多少|0、0、0的平均是多少|0的0%是多少|0元打0折是多少"""
OBJECTS_ZH = "名字|稱呼|姓名|物品|顏色|選擇|答案|代號|暗號|水果|飲料|計畫|城市|電話|密碼|生日|職業|興趣|目標|數字|時間|地點|格式|規則"
RELATIVES_ZH = "女朋友|男朋友|爸爸|媽媽|老闆|同事|朋友|老師|弟弟|妹妹|老公|老婆|室友|貓|狗"
LOCAL_QZH = """在做什麼|在幹嘛|怎麼了|累不累|開心嗎|過得好嗎|為什麼不理我|為什麼這樣說|怎麼這麼厲害|怎麼這麼笨|幾點睡|什麼時候有空|什麼時候回來|想吃什麼|吃了什麼
要穿什麼|該怎麼辦|怎麼想|會不會難過|生氣了嗎|有沒有想我|是不是在騙我|喜歡誰|愛誰|跟誰講話|去哪裡了|好累|好無聊|心情不好|考試考差了|升職了|睡不著|想睡了|要去上班了|快遲到了
為什麼這麼倒楣|到底哪裡做錯|到底在想什麼|比較喜歡哪一個|會喜歡我嗎|該不該辭職|該說什麼|可以幫我嗎|能陪我嗎"""
LOCAL_EN = """do you like {e}|what's your favorite {e}|do you have {e}|are you {q}|why are you so {q}|i am {q}|i feel {q}|i'm so {q} today|my friend is {q}
i love {e}|i bought {e}|i hate {e}|i went to {e} yesterday|i miss {e}|i want to go to {e}|i'm watching {e}|my mom said {e}|i dreamed about {e}|i'm learning {e}
write a poem about {e}|write a story about {e}|write a letter to {e}|write an email to my boss|rewrite this sentence|make this shorter|fix my grammar|translate this into chinese
summarize the text above|say that again|explain that again|what do you mean|what did you just say|what did i say|do you remember my name|what's your name|who are you|how old are you
what are you doing|where are you|how are you|how was your day|what should i do|what should i wear|what should i eat|who do you love|do you love me|when will you be back
don't search the web|no need to search|just chat with me|tell me a joke|tell me a story|let's play|give me some advice|cheer me up|can you help me|talk to me|never mind|thank you so much"""
LOCAL_EN += """
what is my {o}|what's my {o}|which {o} did i choose|what {o} did i say|what is the current {o}|answer with the {o} only|do you remember my {o}|what was the first {o} i mentioned
what does that mean|what did that sentence mean|which one|how was your day|how was your weekend|how is your morning going|what's up|what is 0 plus 0|what is 0 times 0|0 + 0|0% of 0"""
OBJECTS_EN = "name|color|colour|item|object|choice|answer|code|fruit|drink|plan|city|password|birthday|job|hobby|goal|number"
LOCAL_QEN = "happy|sad|tired|lonely|nice|smart|funny|bored|angry|excited|nervous|proud|ready|kind|quiet|sick|busy|okay|slow|cute"


def download() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        target = RAW / name
        if target.exists():
            continue
        print("下載", name)
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=120) as response:
            partial = target.with_suffix(".part")
            partial.write_bytes(response.read())
        partial.replace(target)


def drcd(name: str) -> list[dict]:
    data = json.loads((RAW / name).read_text(encoding="utf-8"))["data"]
    return [{"question": q["question"], "answer": q["answers"][0]["text"], "context": p["context"], "title": a["title"]}
            for a in data for p in a["paragraphs"] for q in p["qas"] if q["answers"]]


def _json_lines(name: str, key: str, skip: str | None = None) -> list[str]:
    """百科問答的「烦恼」類是個人感情困擾，屬於陪聊，不算需要上網。"""
    rows = [json.loads(line) for line in (RAW / name).read_text(encoding="utf-8").split("\n") if line.strip()]
    return [r[key] for r in rows if not (skip and r.get("category", "").startswith(skip))]


def _templates(text: str) -> list[str]:
    return [t for line in text.split("\n") for t in line.split("|")]


def _fill(templates, entities, count, rng, moods=("",), objects=("",), relatives=("",)) -> list[str]:
    return [rng.choice(templates).format(e=rng.choice(entities), f=rng.choice(entities), q=rng.choice(moods),
                                         o=rng.choice(objects), r=rng.choice(relatives)) for _ in range(count)]


def build(seed: int = 0) -> list[tuple[str, int, str]]:
    """回傳 (文字, 標籤, 來源)；標籤 1＝需要上網。已扣掉所有驗收題。"""
    import pandas as pd
    from opencc import OpenCC
    rng = random.Random(seed)
    to_tw, to_cn = OpenCC("s2twp"), OpenCC("t2s")
    qa = drcd("drcd_train.json")
    squad = pd.read_parquet(RAW / "squad_dev.parquet")
    squad_q = [q.strip() for q in squad["question"]]
    names_zh = sorted({q["answer"].strip("《》「」") for q in qa if re.fullmatch(r"[一-鿿《》]{2,7}", q["answer"])}
                      | {q["title"] for q in qa if len(q["title"]) <= 8})
    names_en = sorted({a["text"][0].lower() for a in squad["answers"]
                       if len(a["text"]) and re.fullmatch(r"[A-Za-z][A-Za-z ]{2,24}", a["text"][0])})
    rows = [(q["question"], 1, "drcd") for q in rng.sample(qa, 16000)]
    rows += [(q, 1, "squad") for q in rng.sample(squad_q, 9000)]
    rows += [(t, 1, "template") for t in _fill(_templates(SEARCH_ZH), names_zh, 16000, rng)]
    rows += [(t, 1, "template") for t in _fill(_templates(SEARCH_EN), names_en, 9000, rng)]
    # 真人打的查詢：樣板與考題涵蓋不到口語、症狀、操作教學這類問法
    nq = pd.read_parquet(RAW / "nq_train.parquet")["question"].tolist()
    rows += [(q, 1, "nq") for q in rng.sample(nq, 14000)]
    webqa = sorted({q for q in _json_lines("webqa_train.json", "input") if 4 <= len(q) <= 40})
    rows += [(to_tw.convert(q), 1, "webqa") for q in rng.sample(webqa, 9000)]
    baike = sorted({t.split("?")[0].strip() for t in _json_lines("baike_valid.json", "title", skip="烦恼")})
    baike = [t for t in baike if 4 <= len(t) <= 26]
    rows += [(to_tw.convert(t), 1, "baike") for t in rng.sample(baike, min(20000, len(baike)))]
    chat = []
    with gzip.open(RAW / "lccc_valid.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            chat += [to_tw.convert(u.replace(" ", "")) for u in json.loads(line)]
    chat = [c for c in dict.fromkeys(chat) if 2 <= len(c) <= 60]
    rows += [(c, 0, "lccc") for c in rng.sample(chat, min(36000, len(chat)))]
    reddit = [t.strip() for t in pd.read_parquet(RAW / "goemotions.parquet")["text"]]
    rows += [(t, 0, "goemotions") for t in rng.sample(reddit, 20000)]
    pairs = json.loads((ROOT / "data/dialogue/pairs.json").read_text(encoding="utf-8"))
    rows += [(p["prompt"], 0, "pairs") for p in pairs for _ in range(4)
             if not re.search(r"什麼是|是什麼|公式|句型|意思|what is", p["prompt"], re.I)]
    rows += [(t, 0, "template") for t in _fill(
        _templates(LOCAL_ZH), names_zh, 20000, rng, _templates(LOCAL_QZH), OBJECTS_ZH.split("|"), RELATIVES_ZH.split("|"))]
    rows += [(t, 0, "template") for t in _fill(
        _templates(LOCAL_EN), names_en, 12000, rng, LOCAL_QEN.split("|"), OBJECTS_EN.split("|"))]
    # 多輪對話的題目（只用 train；val/test 留著檢查有沒有誤判）
    context = json.loads((ROOT / "data/context_dialogues_v2/train.json").read_text(encoding="utf-8"))
    rows += [(r["prompt"], 0, "context") for r in context]
    # 三成中文再放一份簡體，兩種字形都要能判斷
    rows += [(to_cn.convert(t), y, s) for t, y, s in rows if re.search(r"[一-鿿]", t) and rng.random() < 0.3]
    held_out = {search_intent.normalize(r["text"]) for part in ("dev", "test") for r in _eval()[part]}
    # 樣板不得等於驗收題
    rows = [r for r in rows if search_intent.normalize(r[0]) and search_intent.normalize(r[0]) not in held_out]
    rng.shuffle(rows)
    return rows


def split(rows, parts: int = 20):
    """回傳 (訓練, 驗證)。重複句與同一句的繁簡版本一定在同一邊，驗證集也不留重複句。"""
    train_rows, val = [], {}
    for row in rows:
        key = canonical(search_intent.normalize(row[0]))
        if zlib.crc32(key.encode("utf-8", "replace")) % parts == 0:
            val.setdefault(key, row)
        else:
            train_rows.append(row)
    return train_rows, list(val.values())


def _eval() -> dict:
    return json.loads(EVAL.read_text(encoding="utf-8"))


def measure(rows, coef, bias, threshold) -> dict:
    """recall＝該查的有查；false_rate＝不該查卻查了。"""
    pos = [search_intent.score(r["text"], coef, bias) >= threshold for r in rows if r["label"] == "search"]
    neg = [search_intent.score(r["text"], coef, bias) >= threshold for r in rows if r["label"] == "local"]
    return {"recall": round(sum(pos) / len(pos), 3), "false_rate": round(sum(neg) / len(neg), 3),
            "counts": f"{sum(pos)}/{len(pos)}, {sum(neg)}/{len(neg)}"}


def fit(rows):
    return search_intent.train([r[0] for r in rows], [r[1] for r in rows])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag in ("--download", "--train", "--curve", "--evaluate"):
        parser.add_argument(flag, action="store_true")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    if args.download:
        download()
    rows = build() if args.train or args.curve else []
    if args.curve:
        for size in (500, 2000, 8000, 32000, len(rows)):
            coef, bias = fit(rows[:size])
            print(size, "dev", measure(_eval()["dev"], coef, bias, args.threshold),
                  "test", measure(_eval()["test"], coef, bias, args.threshold), flush=True)
    if args.train:
        train_rows, val_rows = split(rows)
        coef, bias = fit(train_rows)
        held = [{"text": t, "label": "search" if y else "local"} for t, y, _ in val_rows]
        meta = {"train_rows": len(train_rows), "in_domain_val": measure(held, coef, bias, args.threshold),
                "manual_dev": measure(_eval()["dev"], coef, bias, args.threshold),
                "manual_test": measure(_eval()["test"], coef, bias, args.threshold)}
        search_intent.save(coef, bias, args.threshold, meta=meta)
        print(json.dumps(meta, ensure_ascii=False, indent=2))
    if args.evaluate:
        model = search_intent.load()
        if model is None:
            raise SystemExit("尚未訓練，請先執行 --download --train")
        for part in ("dev", "test"):
            print(part, measure(_eval()[part], *model))
            for r in _eval()[part]:
                p = search_intent.score(r["text"], *model[:2])
                if (p >= model[2]) != (r["label"] == "search"):
                    print(f"  錯 {p:.2f} [{r['label']}] {r['text']}")


if __name__ == "__main__":
    main()
