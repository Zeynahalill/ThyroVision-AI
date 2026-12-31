"""Seg-Grad-CAM: which image regions drive the predicted nodule mask.

Grad-CAM adapted to segmentation (Vinogradova et al., 2020): the target score is
the sum of logits inside the predicted mask instead of one class score.

Usage:
    python -m evaluation.xai --checkpoint training/checkpoints/baseline_unet_v1/best_model.pth
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data_engineering import denormalize, get_datasets
from evaluation.benchmark import pick_device
from evaluation.error_analysis import contour, error_map, label, per_image_results
from evaluation.metrics import binarize
from evaluation.model_loader import display_name, load_model


class SegGradCAM:
    """Grad-CAM maps for one or more layers of a segmentation network."""

    def __init__(self, model: nn.Module, layers: list[str]):
        self.model = model.eval()
        modules = dict(model.named_modules())
        missing = [n for n in layers if n not in modules]
        if missing:
            raise ValueError(f"Layers not found: {missing}. Use --list-layers to see names.")
        self.layers = layers
        self.activations: dict[str, torch.Tensor] = {}
        self.handles = [modules[n].register_forward_hook(self._hook(n)) for n in layers]

    def _hook(self, name: str):
        def fn(_module, _inp, out):
            out.retain_grad()
            self.activations[name] = out
        return fn

    def remove(self) -> None:
        for h in self.handles:
            h.remove()

    def __call__(self, image: torch.Tensor, region: torch.Tensor | None = None) -> tuple[dict[str, np.ndarray], torch.Tensor]:
        """image (1, C, H, W). region (1, 1, H, W) 0/1; default = predicted mask."""
        self.model.zero_grad(set_to_none=True)
        image = image.detach().requires_grad_(True)  # keeps grads flowing in eval mode
        with torch.enable_grad():
            logits = self.model(image)
            if region is None:
                region = binarize(logits).detach()
            if region.sum() == 0:
                region = torch.ones_like(region)
            score = (logits * region).sum()
            score.backward()

        cams = {}
        for name in self.layers:
            act = self.activations[name]
            weights = act.grad.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * act).sum(1, keepdim=True))
            cam = F.interpolate(cam, size=image.shape[2:], mode="bilinear", align_corners=False)[0, 0]
            cam = cam - cam.min()
            cams[name] = (cam / (cam.max() + 1e-8)).detach().cpu().numpy()
        return cams, logits.detach()


def heatmap(image: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    colored = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(colored, alpha, cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), 1 - alpha, 0)


def cam_inside_mask(cam: np.ndarray, mask: np.ndarray) -> float:
    """Share of the total CAM energy that falls inside the mask (0..1)."""
    total = cam.sum()
    return float((cam * mask).sum() / total) if total > 0 else 0.0


def explain_samples(model, dataset, indices: list[int], layers: list[str], device, path: Path) -> list[dict]:
    """Draw image | GT | error map | CAM per layer for each index; return CAM statistics."""
    gradcam = SegGradCAM(model, layers)
    stats, lines = [], []
    for idx in indices:
        item = dataset[idx]
        img = denormalize(item["image"], dataset.stats["mean"], dataset.stats["std"])
        gt = item["mask"][0].numpy()
        cams, logits = gradcam(item["image"][None].to(device))
        pred = binarize(logits)[0, 0].cpu().numpy()
        tiles = [
            label(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), item["id"]),
            label(contour(img, gt), "ground truth"),
            label(error_map(img, pred, gt), "prediction vs GT"),
        ]
        row = {"index": idx, "id": item["id"]}
        for name, cam in cams.items():
            share = cam_inside_mask(cam, gt)
            row[f"cam_in_gt_{name}"] = share
            tiles.append(label(heatmap(img, cam), f"{name} | in GT {share:.0%}"))
        stats.append(row)
        lines.append(np.hstack(tiles))
    gradcam.remove()
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack(lines))
    return stats


def main() -> None:
    p = argparse.ArgumentParser(description="Seg-Grad-CAM heatmaps for a trained model.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--model", help="only for weights-only files: unet, attention_unet, unet_plus_plus, unet_v2")
    p.add_argument("--residual", action="store_true", help="only for weights-only files")
    p.add_argument("--subset", default="val", choices=["val", "test"])
    p.add_argument("--layers", nargs="+", help="module names; default depends on the model")
    p.add_argument("--n", type=int, default=4, help="best and worst images to explain (each)")
    p.add_argument("--list-layers", action="store_true")
    p.add_argument("--device", default="auto")
    p.add_argument("--root", default="data/raw/tn3k")
    p.add_argument("--split-file", default="data/splits/tn3k_split.json")
    p.add_argument("--out", default="experiments/v2_evaluation/xai")
    args = p.parse_args()

    device = pick_device(args.device)
    model, info = load_model(args.checkpoint, device, args.model, args.residual or None)
    if args.list_layers:
        for name, module in model.named_modules():
            if name and name.count(".") <= 1:
                print(f"{name:25s} {module.__class__.__name__}")
        return

    layers = args.layers or info["xai_layers"]
    dataset = get_datasets(args.root, args.split_file, augment=False)[args.subset]
    rows = sorted(per_image_results(model, dataset, device), key=lambda r: r["dice"])
    name = display_name(info)
    tag = name.lower().replace(" ", "_").replace("+", "p")
    out = Path(args.out)

    for group, picked in (("worst", rows[: args.n]), ("best", rows[-args.n:][::-1])):
        stats = explain_samples(model, dataset, [r["index"] for r in picked], layers, device,
                                out / f"{tag}_{args.subset}_gradcam_{group}.png")
        for r, s in zip(picked, stats):
            shares = " ".join(f"{k.replace('cam_in_gt_', '')}={v:.0%}" for k, v in s.items() if k.startswith("cam_"))
            print(f"[{group}] {r['id']} Dice {r['dice']:.3f} | CAM inside GT: {shares}")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
