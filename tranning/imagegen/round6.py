"""直接生圖第六輪：形狀和顏色分開學。

第五輪教過的搭配 88%，沒教過的 63%：模型沒看過藍色星形，就偏向畫藍色看過的形狀。這一輪把教材拆成
「不分顏色的形狀圖」與「顏色」：第二階段只畫形狀，顏色由另一個小模型看文字決定，最後再上色。
小模型同時學到哪些字在講顏色，畫形狀時不看那些字，所以顏色不會影響形狀；代價是只適用白底單色圖形。

形狀的部分從第五輪的權重開始練，第一階段沿用第三輪。需要 direct_runs/round3 與 direct_runs/round5/stage2_80。
在專案根目錄執行，關機後再執行同一行會接續：
    python -m tranning.imagegen.round6

沒教過的搭配用 25 個全新的 seed 評分（200 張）；兩項都達標才會打開 test。
"""

import argparse
from pathlib import Path

from tranning.imagegen import round3 as r3
from tranning.imagegen import round4 as r4
from tranning.imagegen import round5 as r5

RUN_DIR = Path(__file__).resolve().parent / "direct_runs" / "round6"
FINAL_SEEDS, HELD_SEEDS = tuple(range(701, 706)), tuple(range(701, 726))


def run(run_dir=RUN_DIR, painter_from=r5.RUN_DIR / "stage2_80", variants=r5.VARIANTS, figures=r5.FIGURES,
        final_seeds=FINAL_SEEDS, held_seeds=HELD_SEEDS, **options):
    if not (Path(painter_from) / "config.json").exists():
        raise ValueError(f"找不到第五輪的模型：{painter_from}。請先執行 python -m tranning.imagegen.round5")
    return r4.run(run_dir, painter_from=painter_from, variants=variants, figures=figures, final_seeds=final_seeds,
                  held_seeds=held_seeds, shape_weights=r5.SHAPE_WEIGHTS, split_color=True, **{"lr": 3e-4, **options})


def main():
    parser = argparse.ArgumentParser(description="直接生圖第六輪：形狀和顏色分開學")
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--source", type=Path, default=r3.RUN_DIR, help="第三輪的資料夾")
    parser.add_argument("--painter-from", type=Path, default=r5.RUN_DIR / "stage2_80", help="第五輪的模型資料夾")
    parser.add_argument("--epochs", type=int, default=80)
    r3.add_limits(parser)
    args = parser.parse_args()
    r3.run_limited(parser, args, lambda: run(args.run_dir, args.painter_from, source=args.source, epochs=args.epochs,
                                             batch_size=args.batch_size, pace=args.pace))


if __name__ == "__main__":
    main()
