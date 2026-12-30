"""Summary figure from benchmark.csv and the per-image error-analysis CSVs.

Usage:
    python -m evaluation.plot_results --benchmark experiments/v2_evaluation/gpu/benchmark.csv
"""

from __future__ import annotations

import argparse
import csv
import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
FILE_NAMES = {"u-net": "U-Net", "attention_u-net": "Attention U-Net",
              "residual_attention_u-net": "Residual Attention U-Net", "u-netpp": "U-Net++"}


def _mpl_version() -> tuple[int, int]:
    major, minor = matplotlib.__version__.split(".")[:2]
    return int(major), int(minor)


def read_benchmark(path: Path) -> dict[str, dict[str, dict]]:
    """{model: {dtype: row}} with numeric values."""
    out: dict[str, dict[str, dict]] = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for k, v in row.items():
                try:
                    row[k] = float(v)
                except (TypeError, ValueError):
                    pass
            out.setdefault(row["model"], {})[row["dtype"]] = row
    return out


def read_per_image(folder: Path) -> dict[str, list[float]]:
    dice = {}
    for path in glob.glob(str(folder / "*_val_per_image.csv")):
        key = Path(path).name.replace("_val_per_image.csv", "")
        with open(path, encoding="utf-8") as f:
            dice[FILE_NAMES.get(key, key)] = [float(r["dice"]) for r in csv.DictReader(f)]
    return dice


def style(ax, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=TEXT, pad=10)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot(bench: dict, dice: dict, out: Path) -> None:
    models = sorted(bench, key=lambda m: bench[m]["fp32"]["dice"])
    y = range(len(models))
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), gridspec_kw={"width_ratios": [1, 1.3, 1.3]})

    ax = axes[0]
    vals = [bench[m]["fp32"]["dice"] for m in models]
    ax.hlines(y, 0.765, vals, color=GRID, linewidth=2)
    ax.scatter(vals, y, s=70, color=BLUE, zorder=3, edgecolor="white", linewidth=2)
    for i, v in enumerate(vals):
        ax.text(v + 0.0006, i, f"{v:.4f}", va="center", fontsize=9, color=TEXT)
    ax.set_xlim(0.765, 0.786)
    ax.set_xticks([0.77, 0.775, 0.78, 0.785])
    ax.set_yticks(list(y), models, color=TEXT)
    style(ax, "Mean Dice (val, 440 images)")

    ax = axes[1]
    h = 0.36
    fp32 = [bench[m]["fp32"]["latency_ms"] for m in models]
    fp16 = [bench[m]["fp16"]["latency_ms"] for m in models]
    ax.barh([i + h / 2 for i in y], fp32, h - 0.04, color=BLUE, label="FP32")
    ax.barh([i - h / 2 for i in y], fp16, h - 0.04, color=ORANGE, label="FP16")
    for i, m in enumerate(models):
        ax.text(fp32[i] + 0.3, i + h / 2, f"{fp32[i]:.1f} ms", va="center", fontsize=8.5, color=MUTED)
        ax.text(fp16[i] + 0.3, i - h / 2, f"{fp16[i]:.1f} ms  ({bench[m]['fp16']['speedup']:.2f}x)",
                va="center", fontsize=8.5, color=TEXT)
    ax.set_xlim(0, max(fp32) * 1.35)
    ax.set_yticks(list(y), [""] * len(models))
    ax.legend(frameon=False, fontsize=9, loc="lower right", labelcolor=TEXT)
    style(ax, "Latency per image, Tesla T4 (lower is better)")

    ax = axes[2]
    data = [dice.get(m, []) for m in models]
    # "orientation" replaced "vert" in matplotlib 3.10
    horizontal = {"orientation": "horizontal"} if _mpl_version() >= (3, 10) else {"vert": False}
    box = ax.boxplot(data, **horizontal, widths=0.5, patch_artist=True, showfliers=True,
                     medianprops={"color": TEXT, "linewidth": 1.5},
                     flierprops={"marker": "o", "markersize": 3, "markerfacecolor": BLUE,
                                 "markeredgecolor": "none", "alpha": 0.5},
                     whiskerprops={"color": MUTED}, capprops={"color": MUTED})
    for patch in box["boxes"]:
        patch.set(facecolor="#d6e6f9", edgecolor=BLUE)
    ax.set_yticks([i + 1 for i in y], [""] * len(models))
    ax.set_xlim(-0.02, 1.02)
    style(ax, "Per-image Dice distribution")

    fig.tight_layout(w_pad=2)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Summary figure for the model comparison.")
    p.add_argument("--benchmark", default="experiments/v2_evaluation/gpu/benchmark.csv")
    p.add_argument("--per-image", default="experiments/v2_evaluation/error_analysis")
    p.add_argument("--out", default="experiments/v2_evaluation/model_comparison.png")
    args = p.parse_args()
    plot(read_benchmark(Path(args.benchmark)), read_per_image(Path(args.per_image)), Path(args.out))
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
