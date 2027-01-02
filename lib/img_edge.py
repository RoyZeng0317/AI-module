"""舊的執行位置；程式在 lib/Image/img_edge.py，這裡只轉過去。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.Image.img_edge import main  # noqa: E402

if __name__ == '__main__':
    main()
