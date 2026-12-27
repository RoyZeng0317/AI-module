"""直接生圖第五輪：從第四輪的模型繼續練，加強畫得最不準的四種形狀。

第四輪教過的搭配 255/320，失敗的 65 張有 61 張是星形、十字、愛心、正方形，多半是輪廓或長寬不準。
這一輪每輪張數不變，把這四種的比例提高；形狀的圖也增加，練顏色用的隨機圖案減少（顏色已經學會）。

需要第三輪（direct_runs/round3）與第四輪（direct_runs/round4/stage2_80）。在專案根目錄執行：
    python -m tranning.imagegen.round5

每輪都存進度，關機後再執行同一行就會接續。沒教過的搭配用 10 個 seed 評分（80 張），成績比較穩定。
"""

import argparse
from pathlib import Path

from tranning.imagegen import round3 as r3
from tranning.imagegen import round4 as r4

RUN_DIR = Path(__file__).resolve().parent / "direct_runs" / "round5"
# 依第四輪教過的搭配的失敗數（各 40 張）：星形 28、愛心 15、十字 12、正方形 6，其餘 0～2
SHAPE_WEIGHTS = {"星形": 3, "愛心": 2, "十字": 2, "正方形": 1.5}
VARIANTS, FIGURES = 190, 1440  # 64 × 190 + 1440 = 13600，跟第三輪的教材張數相同
FINAL_SEEDS, HELD_SEEDS = tuple(range(501, 506)), tuple(range(501, 511))


def run(run_dir=RUN_DIR, painter_from=r4.RUN_DIR / "stage2_80", variants=VARIANTS, figures=FIGURES,
        final_seeds=FINAL_SEEDS, held_seeds=HELD_SEEDS, **options):
    if not (Path(painter_from) / "config.json").exists():
        raise ValueError(f"找不到第四輪的模型：{painter_from}。請先執行 python -m tranning.imagegen.round4")
    return r4.run(run_dir, painter_from=painter_from, variants=variants, figures=figures, final_seeds=final_seeds,
                  held_seeds=held_seeds, shape_weights=SHAPE_WEIGHTS, **{"lr": 3e-4, **options})


def main():
    parser = argparse.ArgumentParser(description="直接生圖第五輪：從第四輪的模型繼續練，加強四種形狀")
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--source", type=Path, default=r3.RUN_DIR, help="第三輪的資料夾")
    parser.add_argument("--painter-from", type=Path, default=r4.RUN_DIR / "stage2_80", help="第四輪的模型資料夾")
    parser.add_argument("--epochs", type=int, default=80)
    r3.add_limits(parser)
    args = parser.parse_args()
    r3.run_limited(parser, args, lambda: run(args.run_dir, args.painter_from, source=args.source, epochs=args.epochs,
                                             batch_size=args.batch_size, pace=args.pace))


if __name__ == "__main__":
    main()
