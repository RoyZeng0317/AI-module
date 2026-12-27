"""`/image [code|model] <描述>`：不用躁點的生圖，GUI 與 CLI 共用。

code（預設）：寫一支 Pillow 程式再執行，不需訓練（tranning/imagegen/code_draw.py）。
model：自己訓練的直接生圖模型（tranning/imagegen/direct_draw.py）；還沒訓練時直接說明，
不會偷偷改用程式畫圖來頂替。它只學過白底、單一顏色的一個圖形，其他要求會說明做不到。
"""
import random
import re
import sys
from pathlib import Path

if getattr(sys, "frozen", False):
    _ROOT = Path(sys.executable).resolve().parent
else:
    _ROOT = Path(__file__).resolve().parents[2]
USAGE = ("用法：\n  /image <描述>        寫 Python 程式畫圖，例如：/image 藍色背景，左上角黃色太陽，中間房子\n"
         "  /image model <描述>  用自己訓練的直接生圖模型，例如：/image model 藍色星形")
_SHAPES = {"正方形": "正方形|方形|方塊|square", "圓形": "圓形|圓圈|圓|circle", "三角形": "三角形|三角|triangle",
           "菱形": "菱形|diamond", "星形": "五角星形|五角星|星形|星星|星|star", "愛心": "愛心|心形|心|heart",
           "十字": "十字形|十字架|十字|cross", "六邊形": "六邊形|六角形|hexagon"}
_COLORS = {"粉色": "粉紅|粉|pink", "紅色": "紅|(?<![a-z])red(?![a-z])", "橙色": "橙|橘|orange", "黃色": "黃|yellow", "綠色": "綠|green",
           "藍色": "藍|blue", "紫色": "紫|purple", "棕色": "棕|咖啡|褐|brown", "灰色": "灰|gr[ae]y", "黑色": "黑|black"}
# 只有「白色背景」可以忽略，因為本來就是白底；其他背景會留下來被拒絕
_FILLER = re.compile(r"背景是白色?|白色?的?(?:背景|底)(?:上|裡)?|on (?:a )?white(?: background)?|white background|"
                     r"我想要|我想看|我要|麻煩|謝謝|可以|請|幫我|給我|畫出|畫|生成|產生|來|一下|一?[個顆張塊]|圖片|圖案|圖形|圖|"
                     r"形狀|顏色|色|的|嗎|喔|"
                     r"\b(?:i want|can you|please|thanks|draw|give|me|the|an?|one|with|picture|image|of|shaped?|colou?r(?:ed)?)\b|"
                     r"[\s,，.。!！?？~～…:：、「」\-]")
_CAN_DRAW = (f"目前只會在白底上畫一個單色圖形。\n顏色：{'、'.join(_COLORS)}\n圖形：{'、'.join(_SHAPES)}\n"
             "例如：/image model 藍色星形。要指定位置、大小、數量或多個圖形，請用 /image <描述>，由程式畫圖。")


def model_prompt(prompt: str) -> str:
    """把使用者的說法換成模型學過的「顏色＋圖形」；有任何做不到的要求就說明，不會忽略後照畫。"""
    from tranning.imagegen import code_draw
    rest, found = prompt.lower().translate(code_draw._SIMPLIFIED).replace("块", "塊"), []
    rest = re.sub("(?<=[圓方星心角菱邊字])型", "形", rest)
    for table in (_SHAPES, _COLORS):
        names = []
        for name, words in table.items():
            rest, count = re.subn(words, " ", rest)
            names += [name] * count
        found.append(names)
    (shapes, colors), rest = found, _FILLER.sub("", rest)
    if rest:
        raise ValueError(f"模型不會畫「{rest}」。{_CAN_DRAW}")
    if len(shapes) != 1 or len(colors) > 1:
        raise ValueError(_CAN_DRAW)
    return "".join(colors + shapes)


def run_image(arg: str) -> tuple[str, Path | None]:
    """回傳 (要顯示的文字, 圖片路徑或 None)。"""
    mode, prompt = (re.split(r"[\s:：]+", arg.strip(), maxsplit=1) + [""])[:2]
    if mode.lower() not in ("code", "model"):
        mode, prompt = "code", arg
    mode, prompt = mode.lower(), prompt.strip()
    if not prompt:
        return USAGE, None
    if str(_ROOT) not in sys.path:
        sys.path.append(str(_ROOT))
    try:
        from tranning.imagegen import code_draw
        if mode == "code":
            picture, script, notes = code_draw.draw(prompt)
            text = f"已用 Python 程式畫好：{picture}\n程式（可以自己改）：{script}"
            return "\n".join([text, *notes]), picture
        from tranning.imagegen import direct_draw
        if not direct_draw.is_trained():
            return "直接生圖模型還沒有訓練好的版本。可以先用 /image <描述>，由程式畫圖。", None
        wanted = model_prompt(prompt)
        # 每次換 seed，同一句話才會畫出不同的圖；CPU 約 1.3 秒，跟顯示卡一樣快，就不佔顯存
        picture = direct_draw.generate([wanted], save_to=code_draw.new_folder(), seed=random.randrange(2**31),
                                       device="cpu")[0]
        return f"已由直接生圖模型畫好「{wanted}」：{picture}", picture
    except Exception as exc:  # 看不懂描述、缺套件等，回報而不是讓 UI 崩潰
        return f"生圖失敗：{exc}", None
