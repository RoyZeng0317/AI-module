"""`/image [code|model] <描述>`：不用躁點的生圖，GUI 與 CLI 共用。

code（預設）：寫一支 Pillow 程式再執行，不需訓練（tranning/imagegen/code_draw.py）。
model：自己訓練的直接生圖模型（tranning/imagegen/direct_draw.py）；還沒訓練時直接說明，
不會偷偷改用程式畫圖來頂替。
"""
import sys
from pathlib import Path

if getattr(sys, "frozen", False):
    _ROOT = Path(sys.executable).resolve().parent
else:
    _ROOT = Path(__file__).resolve().parents[2]
USAGE = ("用法：\n  /image <描述>        寫 Python 程式畫圖，例如：/image 藍色背景，左上角黃色太陽，中間房子\n"
         "  /image model <描述>  用自己訓練的直接生圖模型")


def run_image(arg: str) -> tuple[str, Path | None]:
    """回傳 (要顯示的文字, 圖片路徑或 None)。"""
    mode, _, prompt = arg.strip().partition(" ")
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
            picture, script, unknown = code_draw.draw(prompt)
            text = f"已用 Python 程式畫好：{picture}\n程式（可以自己改）：{script}"
            return text + (f"\n沒看懂、已略過：{'、'.join(unknown)}" if unknown else ""), picture
        from tranning.imagegen import direct_draw
        if not direct_draw.is_trained():
            return "直接生圖模型還沒有訓練好的版本。可以先用 /image <描述>，由程式畫圖。", None
        picture = direct_draw.generate([prompt], save_to=code_draw.new_folder())[0]
        return f"已由直接生圖模型畫好：{picture}", picture
    except Exception as exc:  # 看不懂描述、缺套件等，回報而不是讓 UI 崩潰
        return f"生圖失敗：{exc}", None
