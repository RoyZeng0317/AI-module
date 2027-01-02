"""Chat model — from-scratch sequence-to-sequence scaffold (no external AI API).

Point this at a JSON file of [{"prompt": ..., "reply": ...}, ...] pairs once a
real conversation dataset is available. Right now, with no data provided yet,
this only defines the architecture (GRU encoder-decoder) and training loop;
it is smoke-tested against a handful of synthetic pairs in test_chats.py (no
reply-quality claims — just "the pipeline runs").

Architecture: a character-level tokenizer + vocab built from the training
pairs (character-level rather than whitespace-split so it works for Chinese,
which has no spaces between words, as well as English), a GRU encoder that
reads the prompt into a per-position sequence of hidden states, and a GRU
decoder with Luong-style attention over those encoder states that generates
the reply character-by-character (teacher forcing during training, greedy
decoding at inference). This mirrors the classic "seq2seq chatbot from
scratch" design — no pretrained weights, no calls to any cloud LLM API.
Attention was added after a plain (no-attention) GRU decoder reliably
memorized short chat replies but collapsed to a single answer for every
prompt once targets got long (100-200+ character code snippets) — squeezing
a whole reply through one fixed hidden vector doesn't scale, attention lets
the decoder look back at specific source positions each step instead. Swap
the tokenizer for something smarter (jieba for Chinese, BPE, ...) once real
data is in and the language mix is known.

2026-07-28 Bayesian upgrade (MC Dropout, Gal & Ghahramani 2016): the encoder
and decoder each gained a real nn.Dropout layer (--dropout), and training
moved from plain Adam to AdamW (--weight-decay) — under a Bayesian reading,
weight decay is a Gaussian prior on the weights, so "dropout + weight decay"
together are the standard cheap stand-in for a fully variational network
(which would need every weight replaced by its own mean+variance and cost
far more compute than an RTX 4060 8GB budget wants to spend on a chat
model). The training loop itself did NOT change — still ordinary gradient
descent on the same cross-entropy loss, no ELBO, no extra loss term. What
changed is inference: chat_reply()/mc_chat_reply() now run mc_samples
independent greedy decodes with dropout deliberately left ON (see
bayesian_utils.mc_dropout_mode) instead of a single deterministic pass, and
report the majority-vote reply plus a confidence score (how many of those
samples agreed). Honest caveat: this is not a way to need less training
data — the data requirement is unchanged — it's a way to get an honest "how
sure is the model" number instead of a single greedy decode that looks
equally confident whether the model actually learned the answer or is
guessing; with very little training data the confidence number can still
look artificially high if the model simply memorized that exact prompt.

2026-09-08 typo-robustness augmentation (--typo-noise-prob, default 0.4): each
training example, on every epoch, has a chance of having its *prompt only*
(never the reply target) run through inject_typos() — random char-level
substitute/delete/insert/adjacent-swap noise drawn from the training vocab
itself. Reason: this is still a character-level exact-match memorizer (see
above), so a single mistyped character used to turn a known prompt into an
unseen one and produce a wrong/garbled reply. Applied inside
ChatPairsDataset.__getitem__ rather than by writing extra rows into
pairs.json, so the same 297 pairs get a different noisy variant each epoch
for free — no bigger dataset file, no extra epochs, one training run.

Usage:
    python chats.py --data path/to/pairs.json --epochs 50
    python chats.py --chat                      # REPL against the last checkpoint
"""

import argparse
import re
import sys
from pathlib import Path

import torch

import code_retrieval
import empathy
from emotion_response import explicit_emotion
import persona_chat
import transformer_chat
import chat_quality
from bayesian_utils import low_confidence_warning, majority_vote, mc_dropout_mode
from tools import route_reply, web_fallback

if getattr(sys, "frozen", False):
    # PyInstaller onefile (nova.exe, built to live at the project root):
    # __file__ resolves inside the temp extraction dir at runtime, which has
    # none of the actual checkpoints — use the running exe's own directory
    # instead, same fix as lib/components/cli.py.
    _TRANNING_DIR = Path(sys.executable).resolve().parent / "tranning"
    _LIB_DIR = str(Path(sys.executable).resolve().parent / "lib")
else:
    _TRANNING_DIR = Path(__file__).resolve().parent
    # lib/NVIDIA.py 所在資料夾：跟 conversation.py 把 tranning/ 加進 sys.path
    # 是同一種寫法，只是這裡指向專案根目錄底下的 lib/。只有 force_mode="nvidia"
    # 真的被呼叫到時才會 import（見 _nvidia_reply()），sinco/sinco-code 這兩個
    # 從零訓練的預設模型完全不依賴這個資料夾或 openai 套件。
    _LIB_DIR = str(Path(__file__).resolve().parent.parent / "lib")

# tranning/MentalHealth/action.py 的情緒傾向分數模型（0~5 有界迴歸，見該檔案
# docstring）——跟這裡的 sinco 聊天模型是兩個獨立訓練、獨立 checkpoint 的
# 東西，這裡只是借用它的 predict_emotion() 在 trace 裡多報一行「使用者這句話
# 的情緒判斷」，不影響 sinco 的回覆內容。沒有 __init__.py，用跟 action.py
# 自己 import train_utils 同一種手動加 sys.path 的寫法。
_MENTAL_HEALTH_DIR = str(_TRANNING_DIR / "MentalHealth")
if _MENTAL_HEALTH_DIR not in sys.path:
    sys.path.insert(0, _MENTAL_HEALTH_DIR)
import action as emotion_action  # noqa: E402
from seq2seq_model import (  # noqa: F401
    Attention, ChatPairsDataset, DEFAULT_GPU_MEM_FRACTION, Encoder, SPECIAL_TOKENS, _greedy_decode,
    _load, build_vocab, encode, inject_typos, tokenize, train, truncation_warning,
)


DEFAULT_OUT_DIR = _TRANNING_DIR / "chat_runs"
# Code snippets ("寫一個氣泡排序法" -> a real function body) run 100-200+
# characters, ~5x longer than a casual chat reply. Mixing both lengths into
# one checkpoint made every reply collapse to the same garbage output (the
# few long code examples dominated the loss and overwhelmed the short chat
# examples in the same 128-dim hidden state) — so code gets its own
# checkpoint, trained with a longer --max-len, and smart_reply() below picks
# which checkpoint to use per message.
CODE_OUT_DIR = _TRANNING_DIR / "code_runs"
MAX_LEN = 40

_CODE_PREFIXES = ("寫一個", "寫一段", "寫個")


def is_code_request(message: str) -> bool:
    """Heuristic: does this look like "write me a snippet that does X"
    (routes to CODE_OUT_DIR) rather than a general chat/capability question
    like "你能幫我寫程式嗎" (routes to the normal chat checkpoint)?
    """
    text = message.strip()
    code_terms = r"(?i)(?<![a-z])(?:python|javascript|typescript|java|c\+\+|c#|sql|html|css|rust|golang)(?![a-z])|程式|函式|函數|演算法|排序法|迴圈|陣列|類別|正規表示式"
    has_code = bool(re.search(code_terms, text))
    if text.startswith(_CODE_PREFIXES) and has_code:
        return True
    if text.lower().startswith("python") and "寫" in text:
        return True
    # code_snippet_import.py 的 build_prompt() 產生的多語言 prompt 模板是
    # 「用 <語言> 寫一個/寫一段/寫個 ...」（例如「用 C++ 寫一個氣泡排序法」），
    # 開頭是語言字樣而不是「寫一個」，原本單純 startswith(_CODE_PREFIXES)
    # 比對不到，會讓這批多語言程式碼訓練資料在實際聊天路由時被誤判成一般
    # 聊天請求——這裡額外比對「用...寫」這個形狀。
    if text.startswith("用") and has_code and any(prefix in text for prefix in _CODE_PREFIXES):
        return True
    if re.match(r"(?i)^(?:please\s+)?(?:write|create|implement)\b", text) and has_code:
        return True
    return False


_NOT_TRAINED_MESSAGE = "模型尚未訓練，請先提供對話資料集並執行 `python chats.py --data <pairs.json>` 進行訓練。"
DEFAULT_MC_SAMPLES = 20


def mc_chat_reply(message: str, out_dir: Path = DEFAULT_OUT_DIR,
                   mc_samples: int = DEFAULT_MC_SAMPLES, temperature: float = 0.0) -> tuple[str, float]:
    """Bayesian (MC Dropout) reply generation: greedy-decodes `mc_samples`
    times with dropout deliberately left on (bayesian_utils.mc_dropout_mode),
    then majority-votes across the resulting replies. Returns
    (reply, confidence), where confidence is the fraction of samples that
    landed on that exact reply — 1.0 means every sample agreed, low values
    mean the model produced several different guesses for this prompt.

    temperature is forwarded to _greedy_decode() unchanged (0.0 = greedy,
    same behaviour as before this parameter existed); raising it makes the
    per-sample decodes more varied, so confidence should be expected to drop
    as temperature rises even for prompts the model knows well.

    Returns (placeholder_message, 0.0) rather than crashing if no checkpoint
    has been trained yet at out_dir.
    """
    loaded = _load(Path(out_dir))
    if loaded is None:
        return _NOT_TRAINED_MESSAGE, 0.0

    encoder, decoder, vocab, idx2word, max_len = loaded
    src = torch.tensor([encode(message, vocab, max_len)])

    with mc_dropout_mode(encoder), mc_dropout_mode(decoder):
        samples = [_greedy_decode(encoder, decoder, src, max_len, idx2word, temperature)
                   for _ in range(mc_samples)]

    reply, confidence = majority_vote(samples)
    return (reply or "..."), confidence


def chat_reply(message: str, out_dir: Path = DEFAULT_OUT_DIR,
               mc_samples: int = DEFAULT_MC_SAMPLES, temperature: float = 0.0) -> str:
    """Generate a reply from the self-trained seq2seq model.

    Kept as a plain str-returning function (smart_reply(), web/backend/app.py
    and app/components/conversation.py all depend on that shape) — internally
    this is now mc_chat_reply()'s majority-vote reply; use mc_chat_reply()
    directly when the confidence score is also needed.
    """
    reply, _confidence = mc_chat_reply(message, out_dir=out_dir, mc_samples=mc_samples, temperature=temperature)
    return reply


def _nvidia_reply(message: str, history: list[tuple[str, str]] | None = None) -> tuple[str, str]:
    """/model nvidia 專用：呼叫 lib/NVIDIA.py 的 NVIDIA 雲端 API（外部模型，
    非本專案自訓練——CLAUDE.md 規則 #06 預設仍是 sinco/sinco-code，這個模式
    要使用者透過 /model nvidia 明確選用才會走到這裡）。openai 套件與對外
    網路請求都只在這個分支才會發生，不影響其餘模式。

    `history` 原樣轉交給 nvidia_reply() 組成多輪 messages（見該函式說明）——
    這裡不額外處理，只是單純傳遞，避免呼叫端跟實際組 messages 的邏輯分散
    在兩個檔案。

    回傳 (思考過程, 正式回覆)——nvidia_reply() 已經把 NVIDIA API 串流回應
    裡的 reasoning_content（思考過程）跟 content（正式回覆）分開收集。
    """
    if _LIB_DIR not in sys.path:
        sys.path.insert(0, _LIB_DIR)
    from NVIDIA import nvidia_reply

    try:
        return nvidia_reply(message, history=history)
    except Exception as exc:
        return "", f"NVIDIA API 呼叫失敗：{exc}"


def _emotion_trace_suffix(message: str) -> str:
    """Detection-only add-on for the trace string: explicit phrases use
    reviewed local phrase labels; other messages report what
    tranning/MentalHealth/action.py's predict_emotion() thinks `message`'s
    emotional valence is (0~5 score + label) plus its MC Dropout confidence,
    or "" if that checkpoint hasn't been trained yet — never raises, never
    changes the actual sinco reply. mc_confidence is agreement across
    stochastic dropout passes, not correctness — a wrong prediction can
    still land at 100% if the model is *consistently* wrong about it.
    """
    kind = explicit_emotion(message)
    if kind is not None:
        labels = {"negative": "負向感受", "positive": "正向感受",
                  "relief": "否定負向感受／表示緩解", "boundary": "希望暫時不談"}
        return f"\n情緒表達：{labels[kind]}（依明確句型，非模型判斷）"
    reading = empathy.read(message)
    if reading.scores:
        return f"\n{empathy.describe(reading)}"
    result = emotion_action.predict_emotion(message)
    if result["status"] is not None:
        return ""
    return (f"\n情緒判斷：{result['label_name']}（分數 {result['score']:.1f}/5，"
            f"MC Dropout 信心度 {result['mc_confidence']:.0%}）")


def smart_reply_traced(message: str, out_dir: Path = DEFAULT_OUT_DIR,
                        force_mode: str = "auto", temperature: float = 0.0,
                        history: list[tuple[str, str]] | None = None,
                        character: str | None = None, public: bool = False) -> tuple[str, str]:
    """Like smart_reply(), but also returns *why* that path answered the
    message — the actual rule/pattern that fired, not a decorative label and
    not a fabricated reasoning chain (sinco is a small memorization model,
    it has no real step-by-step reasoning to show; this reports the real
    routing decision instead, which is the honest version of "thinking").

    force_mode overrides the automatic chat/code routing (CLAUDE.md 需求
    #01 的 /model 指令): "auto" (default, existing behaviour, unchanged) =
    decide via is_code_request(); "sinco" = always answer with the general
    chat checkpoint at out_dir even if the message looks code-shaped;
    "code" = always answer with the code checkpoint even if it doesn't;
    "nvidia" = 明確選用外部 NVIDIA 雲端模型（見 _nvidia_reply()），是唯一
    會離開本機、呼叫外部 API 的模式，其餘模式維持 Rule 06「全部自建」。
    route_reply()（天氣/搜尋等即時查詢）一律優先，不受 force_mode 影響——
    那是誠實資料查詢，跟「要用哪個聊天 checkpoint 回答」是兩件事。

    temperature 轉呼叫 mc_chat_reply()（見該函式說明），0.0（預設）等同原本
    行為不變；只影響 sinco/sinco-code 兩個生成分支，不影響 route_reply() 或
    code_retrieval 命中既有範例原文那兩條路徑（沒有「生成」這回事可調）。

    history交給一般Transformer，及force_mode="nvidia"時的_nvidia_reply()。
    本地多輪格式由checkpoint metadata啟用；舊單輪權重明確提示未啟用。
    程式碼、工具與角色分支維持原路由，不把聊天歷史當成新的任務訊息。

    character（2026-09-30，to_do_list.md #45）：/character 選到的角色名字，
    None 或 "sinco" = 一般模式。有值且找得到角色卡時，一般聊天分支改走
    persona_chat.persona_reply()（角色範例 → 依性格挑選改寫 sinco 候選）。
    public=True（對外公開的使用者版）：不執行指令、不讀這台電腦上的檔案、不寫入候選訓練資料。

    修的是 2026-09-10 換成 Transformer 後一般聊天分支忽略 out_dir、導致選了
    角色回覆仍是 sinco 本人的 bug；程式碼/nvidia/即時查詢分支不受角色影響。
    """
    # Empty input never reaches a tool, checkpoint or external API.
    if not message.strip():
        return "輸入檢查：空白訊息", chat_quality.dialogue_reply(message)
    # 可能傷害自己或正被傷害時，任何模式都先關心人，不查資料、不交給模型生成（to-do #67）
    urgent = empathy.respond(message, history, safety_only=True)
    if urgent is not None:
        return urgent
    routed = route_reply(message, public=True) if public else route_reply(message)
    if routed is not None:
        return routed
    # 資料分析／拆分（to-do #53）：提到存在的資料檔＋分析/拆分字眼才觸發，數字由程式計算
    import data_analysis
    routed = None if public else data_analysis.route_data_request(message)
    if routed is not None:
        return routed
    if force_mode == "nvidia":
        reasoning, reply = _nvidia_reply(message, history=history)
        trace = "已手動切換為 NVIDIA 雲端模型（nemotron-3-ultra，外部 API，非本專案自訓練）"
        if reasoning:
            trace += f"\n思考過程：\n{reasoning}"
        return trace, reply
    use_code = force_mode == "code" or (force_mode == "auto" and is_code_request(message))
    if use_code:
        reason_prefix = "已手動切換為程式碼模式" if force_mode == "code" else \
            '訊息包含撰寫要求與程式語言／程式術語，判斷為程式碼請求'
        # 先試檢索式：data/code_pairs.json 裡有夠相似的既有範例就直接回傳
        # 原文，不經過模型生成——比 sinco-code 生成可靠得多（見
        # code_retrieval.py 開頭說明），資料庫沒覆蓋到才退回模型生成。
        retrieved = code_retrieval.retrieve(message)
        if retrieved is not None:
            reply, score, matched_prompt = retrieved
            return (
                f'{reason_prefix} → 檢索式命中既有訓練範例「{matched_prompt}」'
                f'（字元相似度 {score:.0%}，直接回傳訓練資料原文，非模型生成）',
                reply,
            )
        reply, confidence = mc_chat_reply(message, out_dir=CODE_OUT_DIR, temperature=temperature)
        warning = low_confidence_warning(confidence)
        return (
            f'{reason_prefix} → 資料庫沒有夠相似的既有範例，改用 sinco-code 模型生成'
            f'（貝氏 MC Dropout 信心度 {confidence:.0%}）{warning}' + _emotion_trace_suffix(message),
            reply,
        )
    # 2026-09-10：一般聊天分支正式從 chats.py 自己的字元級 GRU（chat_runs）
    # 切換成 transformer_chat.py 的 Transformer checkpoint（gpt_pretrain_runs
    # + gpt_chat_runs）——這是 transformer_chat.py 模組docstring 一開始就說
    # 「等實際驗證比 GRU 好才切換」的那一步，今天用同一批情緒陪伴測試句反覆
    # 比較過（repetition penalty 修生成迴圈、調低 lr/加大 weight decay 修過
    # 擬合、原始問答 oversample 3 倍找回身份/能力問答）確認 Transformer 版本
    # 明顯更好才換。GRU 的 mc_chat_reply()/chat_reply() 函式本身保留不刪，
    # 只是不再是 smart_reply_traced() 預設路徑，仍可用 chats.py --chat 直接
    # 呼叫。沒有 MC Dropout 信心度這個機制可以沿用（Transformer 走取樣式
    # 生成，不是 GRU 的多次 dropout forward 投票），trace 改成誠實地只說明
    # 是哪個模型在回覆，不硬套一個不適用的信心度數字。
    # 帶著情緒的話先回應人的感受與需求（empathy.py），不要拿去上網查或交給模型亂接。
    # 角色模式由 persona_reply() 處理：使用者自己寫的角色範例優先。
    if not (character and character != "sinco"):
        felt = empathy.respond(message, history)
        if felt is not None:
            return felt
    # 自然問法的事實問題（to_do_list #55）：先上網查，不讓聊天模型憑印象亂答。
    # 角色模式維持角色口吻，不走這條；明確說「搜尋 X」仍由上面的 route_reply() 處理。
    if not (character and character != "sinco") and chat_quality.dialogue_reply(message) is None:
        looked_up = web_fallback(message, history)
        if looked_up is not None:
            return looked_up
    if character and character != "sinco":
        card = persona_chat.load_card(character)
        if card is not None:
            trace, reply = persona_chat.persona_reply(message, card, history=history)
            return trace + _emotion_trace_suffix(message), reply
    use_context = bool(history) and transformer_chat.context_enabled()
    known_reply = chat_quality.dialogue_reply(message) if not use_context else None
    if known_reply is not None:
        return "一般對話：精確比對已審核句型（非模型生成）", known_reply
    try:
        reply = transformer_chat.reply(message, history=history) if history else transformer_chat.reply(message)
    except ValueError as exc:
        return "一般聊天上下文輸入檢查", f"無法處理這段上下文：{exc}"
    issue = chat_quality.output_issue(message, reply)
    if issue:
        return f"一般聊天模型輸出檢查：{issue}；請使用者補充內容", chat_quality.clarification(message)
    reason = ("已手動切換為一般聊天模式" if force_mode == "sinco" else
              "沒有比對到即時查詢或程式碼請求的句型")
    if history and not transformer_chat.context_enabled():
        reason += "；歷史已轉交，但現行舊權重尚未啟用多輪格式"
    return (
        f"{reason} → 交給 sinco 一般聊天模型（Transformer，2026-09-10 上線）" + _emotion_trace_suffix(message),
        reply,
    )


def smart_reply(message: str, out_dir: Path = DEFAULT_OUT_DIR) -> str:
    """Reply to `message`, checking a live data lookup (tools.route_reply)
    before falling back to the trained seq2seq model.

    Weather/search-shaped messages ("台北天氣", "搜尋 X", "你認識 X 嗎", ...)
    get answered with real data pulled at call time — sinco's own model
    never has to memorize (and can't be wrong about) live facts. Everything
    else goes to chat_reply() as before.
    """
    _, reply = smart_reply_traced(message, out_dir=out_dir)
    return reply


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or chat with a from-scratch seq2seq chat model")
    parser.add_argument("--data", type=Path, help='JSON file of [{"prompt": ..., "reply": ...}, ...] pairs')
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--embed-size", type=int, default=64)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-len", type=int, default=MAX_LEN)
    parser.add_argument("--teacher-forcing-ratio", type=float, default=0.5)
    parser.add_argument("--dropout", type=float, default=0.3,
                         help="also the MC Dropout probability used at chat-time inference")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gpu-mem-fraction", type=float, default=DEFAULT_GPU_MEM_FRACTION,
                         help="cap CUDA memory to this fraction of the GPU (Rule 06: RTX 4060 8G, must not exceed half)")
    parser.add_argument("--typo-noise-prob", type=float, default=0.4,
                         help="probability a training prompt gets random char-level typo noise injected "
                              "each epoch (0 disables); reply targets are never touched")
    parser.add_argument("--chat", action="store_true",
                         help="skip training; start an interactive REPL against --out-dir's checkpoint")
    parser.add_argument("--temperature", type=float, default=0.0,
                         help="--chat only: 0.0 (default) = greedy decode, same as before this flag existed; "
                              ">0 scales logits by 1/temperature and samples instead of always taking the top "
                              "character (<1 mostly-greedy, >1 more varied/riskier wording)")
    args = parser.parse_args()

    if args.chat:
        print(f"Chat with your self-trained model (type 'exit' to quit, temperature={args.temperature})")
        while True:
            text = input("You: ")
            if text.strip().lower() in {"exit", "quit"}:
                break
            trace, reply = smart_reply_traced(text, out_dir=args.out_dir, temperature=args.temperature)
            print(f"[{trace}]")
            print(f"Model: {reply}")
        return

    if not args.data:
        parser.error("--data is required unless --chat is given")

    train(args.data, args.out_dir, args.epochs, args.batch_size, args.embed_size,
          args.hidden_size, args.lr, args.max_len, args.teacher_forcing_ratio,
          args.dropout, args.weight_decay, gpu_mem_fraction=args.gpu_mem_fraction,
          typo_noise_prob=args.typo_noise_prob)


if __name__ == "__main__":
    main()
