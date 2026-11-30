"""Final comparison of all evaluated ThyroVision-AI models."""

import csv
from pathlib import Path


RESULTS_DIR = Path("evaluation/results")
ERROR_FILE = RESULTS_DIR / "error_analysis.csv"

MODELS = {
    "Baseline U-Net": {
        "dice": 0.817312,
        "iou": 0.728594,
        "params": 7_762_465,
        "time_ms": 117.22,
        "fps": 8.53,
    },
    "Attention U-Net": {
        "dice": 0.806690,
        "iou": 0.716068,
        "params": 7_850_713,
        "time_ms": 125.64,
        "fps": 7.96,
    },
    "Residual Attention U-Net": {
        "dice": 0.807916,
        "iou": 0.715984,
        "params": 8_201_849,
        "time_ms": 163.78,
        "fps": 6.11,
    },
    "U-Net++": {
        "dice": 0.823616,
        "iou": 0.731499,
        "params": 9_159_105,
        "time_ms": 406.27,
        "fps": 2.46,
    },
}


def load_error_analysis():
    """Load per-image error analysis results."""
    if not ERROR_FILE.exists():
        return []

    with ERROR_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        return list(csv.DictReader(file))


def calculate_ranking():
    """Rank models using Dice, IoU, speed, and parameter count."""
    ranking = sorted(
        MODELS.items(),
        key=lambda item: (
            item[1]["dice"],
            item[1]["iou"],
        ),
        reverse=True,
    )

    return ranking


def print_comparison():
    print()
    print("=" * 80)
    print("ThyroVision-AI - FINAL MODEL COMPARISON")
    print("=" * 80)

    print()
    print(
        f"{'Model':<25}"
        f"{'Dice':>10}"
        f"{'IoU':>10}"
        f"{'Params':>14}"
        f"{'Time(ms)':>12}"
        f"{'FPS':>10}"
    )

    print("-" * 80)

    for name, values in MODELS.items():
        print(
            f"{name:<25}"
            f"{values['dice']:>10.6f}"
            f"{values['iou']:>10.6f}"
            f"{values['params']:>14,}"
            f"{values['time_ms']:>12.2f}"
            f"{values['fps']:>10.2f}"
        )

    print("-" * 80)

    ranking = calculate_ranking()

    print()
    print("Ranking by segmentation performance:")
    for index, (name, values) in enumerate(ranking, start=1):
        print(
            f"{index}. {name} "
            f"(Dice={values['dice']:.6f}, "
            f"IoU={values['iou']:.6f})"
        )

    best_name, best_values = ranking[0]

    fastest_name = max(
        MODELS,
        key=lambda name: MODELS[name]["fps"],
    )

    smallest_name = min(
        MODELS,
        key=lambda name: MODELS[name]["params"],
    )

    print()
    print("Best segmentation performance:")
    print(
        f"  {best_name} "
        f"(Dice={best_values['dice']:.6f}, "
        f"IoU={best_values['iou']:.6f})"
    )

    print("Fastest model:")
    print(
        f"  {fastest_name} "
        f"({MODELS[fastest_name]['fps']:.2f} FPS)"
    )

    print("Smallest model:")
    print(
        f"  {smallest_name} "
        f"({MODELS[smallest_name]['params']:,} parameters)"
    )

    print()
    print("Recommendation:")
    print(
        f"  {best_name} provides the best segmentation performance "
        f"among the evaluated models."
    )

    print(
        "  However, U-Net++ has substantially higher inference cost "
        "than the other models."
    )

    print()
    print("Important benchmark note:")
    print(
        "  Inference benchmark measures architecture forward-pass speed "
        "on CPU. It was not a trained-checkpoint speed benchmark."
    )


def print_error_summary():
    """Print worst-case counts from the per-image analysis."""
    rows = load_error_analysis()

    if not rows:
        print()
        print("No error_analysis.csv found.")
        return

    print()
    print("=" * 80)
    print("ERROR ANALYSIS SUMMARY")
    print("=" * 80)

    for model_name in MODELS:
        model_rows = [
            row
            for row in rows
            if row["model"] == model_name
        ]

        zero_dice = sum(
            float(row["dice"]) == 0.0
            for row in model_rows
        )

        worst = sorted(
            model_rows,
            key=lambda row: float(row["dice"]),
        )[:5]

        print()
        print(model_name)
        print(f"  Zero-Dice cases: {zero_dice}")

        print("  Worst cases:")
        for row in worst:
            print(
                f"    {row['image_id']}: "
                f"Dice={float(row['dice']):.4f}, "
                f"IoU={float(row['iou']):.4f}"
            )


def save_summary():
    """Save consolidated comparison to CSV."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_file = RESULTS_DIR / "model_comparison.csv"

    fieldnames = [
        "model",
        "dice",
        "iou",
        "parameters",
        "inference_time_ms",
        "fps",
    ]

    with output_file.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for name, values in MODELS.items():
            writer.writerow(
                {
                    "model": name,
                    "dice": values["dice"],
                    "iou": values["iou"],
                    "parameters": values["params"],
                    "inference_time_ms": values["time_ms"],
                    "fps": values["fps"],
                }
            )

    print()
    print(f"Comparison saved to: {output_file}")


def main():
    print_comparison()
    print_error_summary()
    save_summary()


if __name__ == "__main__":
    main()