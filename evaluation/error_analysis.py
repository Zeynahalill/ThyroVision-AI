"""Per-image error analysis: automatic selection of failed masks and error maps.

Usage:
    python -m evaluation.error_analysis --checkpoint training/checkpoints/baseline_unet_v1/best_model.pth
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from data_engineering import denormalize, get_datasets
from evaluation.benchmark import pick_device
from evaluation.metrics import binarize, segmentation_metrics
from evaluation.model_loader import display_name, load_model

TILE = 256
COLORS = {"tp": (0, 200, 0), "fp": (40, 40, 230), "fn": (230, 120, 0)}


def error_type(m: dict) -> str:
    """Simple label for the dominant mistake in one image."""
    if m["pred_area"] == 0 or m["recall"] < 0.3:
        return "missed"
    if m["fp_pixels"] > 2 * m["fn_pixels"]:
        return "over_segmentation"
    if m["fn_pixels"] > 2 * m["fp_pixels"]:
        return "under_segmentation"
    return "boundary"


@torch.no_grad()
def per_image_results(model, dataset, device, batch_size: int = 8, threshold: float = 0.5) -> list[dict]:
    """Metrics for every image of the dataset, in dataset order."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    rows, index = [], 0
    for batch in loader:
        pred = binarize(model(batch["image"].to(device)), threshold).cpu()
        m = segmentation_metrics(pred, batch["mask"])
        for i in range(pred.shape[0]):
            row = {"index": index, "id": batch["id"][i]}
            row.update({k: float(v[i]) for k, v in m.items()})
            row["gt_area"] = float(batch["mask"][i].sum())
            row["pred_area"] = float(pred[i].sum())
            row["error_type"] = error_type(row)
            rows.append(row)
            index += 1
    return rows


def error_map(image: np.ndarray, pred: np.ndarray, gt: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """Colour TP green, FP red, FN blue on top of the grayscale image."""
    base = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    color = base.copy()
    pred, gt = pred.astype(bool), gt.astype(bool)
    color[pred & gt] = COLORS["tp"]
    color[pred & ~gt] = COLORS["fp"]
    color[~pred & gt] = COLORS["fn"]
    return cv2.addWeighted(color, alpha, base, 1 - alpha, 0)


def label(img: np.ndarray, text: str) -> np.ndarray:
    img = cv2.resize(img, (TILE, TILE), interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(img, (0, 0), (TILE, 22), (0, 0, 0), -1)
    cv2.putText(img, text, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def contour(image: np.ndarray, mask: np.ndarray, color=(0, 255, 255)) -> np.ndarray:
    out = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, color, 2)
    return out


@torch.no_grad()
def sample_arrays(model, dataset, index: int, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Display image (uint8), prediction and ground truth for one dataset index."""
    item = dataset[index]
    stats = dataset.stats
    pred = binarize(model(item["image"][None].to(device)))[0, 0].cpu().numpy()
    return denormalize(item["image"], stats["mean"], stats["std"]), pred, item["mask"][0].numpy()


def save_error_grid(model, dataset, rows: list[dict], device, path: Path) -> None:
    """One row per selected image: input | ground truth | prediction | error map."""
    lines = []
    for r in rows:
        img, pred, gt = sample_arrays(model, dataset, r["index"], device)
        lines.append(np.hstack([
            label(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), r["id"]),
            label(contour(img, gt), "ground truth"),
            label(contour(img, pred, (255, 0, 255)), "prediction"),
            label(error_map(img, pred, gt), f"Dice {r['dice']:.3f} | {r['error_type']}"),
        ]))
    legend = np.full((26, lines[0].shape[1], 3), 255, np.uint8)
    for i, (name, key) in enumerate((("TP", "tp"), ("FP (extra)", "fp"), ("FN (missed)", "fn"))):
        x = 10 + i * 170
        cv2.rectangle(legend, (x, 6), (x + 16, 20), COLORS[key], -1)
        cv2.putText(legend, name, (x + 22, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack([legend] + lines))


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict], worst_k: int) -> dict:
    dice = np.array([r["dice"] for r in rows])
    return {
        "images": len(rows),
        "mean_dice": float(dice.mean()),
        "median_dice": float(np.median(dice)),
        "dice_below_0.5": int((dice < 0.5).sum()),
        "dice_below_0.7": int((dice < 0.7).sum()),
        "error_types_all": dict(Counter(r["error_type"] for r in rows if r["dice"] < 0.7)),
        "worst_k": worst_k,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Find failed masks and draw error maps.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--model", help="only for weights-only files: unet, attention_unet, unet_plus_plus, unet_v2")
    p.add_argument("--residual", action="store_true", help="only for weights-only files")
    p.add_argument("--subset", default="val", choices=["val", "test"])
    p.add_argument("--worst", type=int, default=12, help="number of worst images to draw")
    p.add_argument("--device", default="auto")
    p.add_argument("--root", default="data/raw/tn3k")
    p.add_argument("--split-file", default="data/splits/tn3k_split.json")
    p.add_argument("--out", default="experiments/v2_evaluation/error_analysis")
    args = p.parse_args()

    device = pick_device(args.device)
    model, info = load_model(args.checkpoint, device, args.model, args.residual or None)
    dataset = get_datasets(args.root, args.split_file, augment=False)[args.subset]
    name = display_name(info)
    tag = name.lower().replace(" ", "_").replace("+", "p")

    rows = per_image_results(model, dataset, device)
    worst = sorted(rows, key=lambda r: r["dice"])[: args.worst]
    out = Path(args.out)
    write_csv(rows, out / f"{tag}_{args.subset}_per_image.csv")
    save_error_grid(model, dataset, worst, device, out / f"{tag}_{args.subset}_worst.png")

    s = summarize(rows, args.worst)
    print(f"{name} on {args.subset}: {s['images']} images")
    print(f"mean Dice {s['mean_dice']:.4f} | median {s['median_dice']:.4f}")
    print(f"Dice < 0.5: {s['dice_below_0.5']} | Dice < 0.7: {s['dice_below_0.7']}")
    print(f"error types (Dice < 0.7): {s['error_types_all']}")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
