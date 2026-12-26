"""Swin Transformer 入口。模型與訓練程式在 tranning/，這裡只轉交指令。

    python lib/swin-transformer.py detect --detect photo.jpg      # 圖裡有什麼、在哪裡
    python lib/swin-transformer.py read --read page.jpg           # 讀手寫段落（中英文）
    python lib/swin-transformer.py read --train train.json --val val.json   # 訓練手寫辨識
    python lib/swin-transformer.py detect --train data.yaml                  # 訓練偵測
    python lib/swin-transformer.py data --download iam casia --out data/handwriting
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tranning"))


def main():
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "detect":
        from swin_detect import main as run
    elif command == "read":
        from swin_handwriting import main as run
    elif command == "data":
        from handwriting_data import main as run
    else:
        raise SystemExit(__doc__)
    sys.argv[:2] = [f"{sys.argv[0]} {command}"]
    from train_utils import run_cli
    run_cli(run)


if __name__ == "__main__":
    main()
