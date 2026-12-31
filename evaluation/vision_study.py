"""V2 Task 04 measurements on the val split: filters, mask clean-up, feature stability.

Every comparison is paired (same images) with a 95% bootstrap interval. The interval
covers the choice of images, not the randomness of training a model again.

Usage: python -m evaluation.vision_study --runs none clahe lee
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from computer_vision.contours import find_nodules
from computer_vision.postprocess import clean_mask
from computer_vision.radiomics import nodule_features
from data_engineering import get_datasets, restore_mask
from evaluation.model_loader import load_model


def predict(model, image_filter: str, device) -> tuple[list[str], np.ndarray, np.ndarray]:
    """(ids, predicted masks, reference masks) at 256x256 for the whole val split."""
    dataset = get_datasets(augment=False, image_filter=image_filter)["val"]
    ids, preds, refs = [], [], []
    with torch.inference_mode():
        for b in DataLoader(dataset, batch_size=16):
            preds.append((torch.sigmoid(model(b["image"].to(device))) >= 0.5).cpu().numpy()[:, 0])
            refs.append(b["mask"].numpy()[:, 0] > 0.5)
            ids += b["id"]
    return ids, np.concatenate(preds), np.concatenate(refs)


def dice(pred: np.ndarray, ref: np.ndarray) -> np.ndarray:
    axes = (1, 2)
    return 2 * (pred & ref).sum(axes) / np.maximum(pred.sum(axes) + ref.sum(axes), 1)


def paired(new: np.ndarray, old: np.ndarray, keep: np.ndarray | None = None) -> dict:
    d = (new - old)[keep] if keep is not None else new - old
    rng = np.random.default_rng(0)
    boot = d[rng.integers(0, len(d), (5000, len(d)))].mean(axis=1)
    low, high = np.percentile(boot, (2.5, 97.5))
    return {"n": len(d), "diff": float(d.mean()), "low": float(low), "high": float(high)}


def feature_stability(ids: list[str], preds: np.ndarray, split_root: Path) -> dict:
    """Spearman correlation of each feature, reference mask vs predicted mask."""
    from scipy.stats import spearmanr

    raw = get_datasets(root=split_root, augment=False)["val"]
    pairs: dict[str, list] = {}
    for i, pred in enumerate(preds):
        image, ref_mask = raw.load_raw(i)
        found = find_nodules(clean_mask(restore_mask(pred, image.shape)))
        ref = find_nodules(ref_mask)
        if len(found) != 1 or len(ref) != 1:  # only unambiguous one-to-one matches
            continue
        a, b = np.zeros(image.shape, np.uint8), np.zeros(image.shape, np.uint8)
        for canvas, n in ((a, found[0]), (b, ref[0])):
            x, y, w, h = n.bbox
            canvas[y : y + h, x : x + w] = 1
        if not (a & b).any():  # the model marked something else
            continue
        fa, fb = nodule_features(image, found[0]), nodule_features(image, ref[0])
        for k in fa:
            pairs.setdefault(k, []).append((fa[k], fb[k]))
    return {"nodules": len(next(iter(pairs.values()))),
            "spearman": {k: float(spearmanr(*np.array(v).T).statistic) for k, v in pairs.items()}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", default=["none", "clahe", "lee"], help="filters; the first is the reference")
    p.add_argument("--checkpoints", default="training/checkpoints/v2_filter_{}/best_model.pth")
    p.add_argument("--quality", default="experiments/data_quality/quality.csv")
    p.add_argument("--root", default="data/raw/tn3k")
    p.add_argument("--out", default="experiments/v2_vision_study")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    flags = {r["id"]: r["flags"].split(";") for r in csv.DictReader(open(args.quality, encoding="utf-8"))}
    base, scores = args.runs[0], {}
    result = {"reference": base, "trained_with_filter": {}, "filter_at_inference_only": {}}

    for name in args.runs:
        model, _ = load_model(args.checkpoints.format(name), device)
        ids, preds, refs = predict(model, name, device)
        cleaned = np.stack([clean_mask(m) for m in preds]).astype(bool)
        scores[name], scores[f"{name}_clean"] = dice(preds, refs), dice(cleaned, refs)
        if name == base:
            base_model, base_preds = model, preds
        result["trained_with_filter"][name] = {
            "dice": float(scores[name].mean()),
            "dice_clean": float(scores[f"{name}_clean"].mean()),
            "vs_reference": paired(scores[name], scores[base]),
            "clean_vs_raw": paired(scores[f"{name}_clean"], scores[name]),
        }
    for name in args.runs[1:]:
        d = dice(predict(base_model, name, device)[1], refs)
        result["filter_at_inference_only"][name] = {"dice": float(d.mean()), "vs_reference": paired(d, scores[base])}

    groups = {g: np.array([g in flags[i] for i in ids]) for g in ("small", "low_contrast", "calipers", "multi_nodule")}
    result["groups"] = {
        g: {"n": int(m.sum()), **{r: float(scores[r][m].mean()) for r in scores},
            **{f"{r}_vs_reference": paired(scores[r], scores[base], m) for r in args.runs[1:]}}
        for g, m in groups.items()
    }
    result["feature_stability"] = feature_stability(ids, base_preds, Path(args.root))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with open(out / "per_image.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", *scores])
        w.writerows([i, *(f"{scores[s][k]:.4f}" for s in scores)] for k, i in enumerate(ids))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
