"""Compare trained encoder runs with the baseline under identical conditions.

Reads best_model.pth of each run, checks that all were trained the same way,
benchmarks them on the VALIDATION split and writes one table. There is no test
split option on purpose: this table is used to choose a model.

Usage:
    python -m evaluation.compare_encoders --runs enc_baseline enc_vgg19 enc_mnv2 enc_mnv3 enc_mnv4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path

import torch

from evaluation.benchmark import run_benchmark

# must match between runs; encoder options are the thing being compared
CONDITIONS = ("image_size", "epochs", "batch_size", "seed", "learning_rate", "image_filter", "deterministic")


def run_record(path: Path) -> dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ckpt.get("training_config", {})
    env = ckpt.get("environment", {})
    record = {key: cfg.get(key) for key in CONDITIONS}
    record.update(
        split_sha256=ckpt.get("split_sha256"),
        train_gpu=env.get("gpu"),
        train_torch=env.get("torch"),
        best_epoch=ckpt.get("epoch"),
        train_loss=ckpt.get("train_loss"),
        val_loss=ckpt.get("val_loss"),
        train_val_dice=ckpt.get("dice"),
        train_val_iou=ckpt.get("iou"),
        encoder_lr=cfg.get("encoder_learning_rate"),
        freeze=cfg.get("freeze_strategy") if cfg.get("model") == "unet_encoder" else None,
    )
    return record


def find_mismatches(records: dict[str, dict], split_sha256: str) -> list[str]:
    """First run is the reference. Unknown values count as mismatches."""
    reference_name, reference = next(iter(records.items()))
    problems = []
    for name, record in records.items():
        for key in (*CONDITIONS, "split_sha256", "train_gpu", "train_torch"):
            if record.get(key) != reference.get(key):
                problems.append(f"{name}: {key}={record.get(key)!r} but {reference_name} has {reference.get(key)!r}")
        if record.get("split_sha256") is None:
            problems.append(f"{name}: split file of the training run is not recorded")
        elif record["split_sha256"] != split_sha256:
            problems.append(f"{name}: trained with a different split file than the one used now")
    return problems


def software_info() -> dict:
    info = {"python": platform.python_version(), "os": platform.platform()}
    try:
        import timm
        info["timm"] = timm.__version__
    except ImportError:
        pass
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10, check=True)
        info["gpu_driver_memory"] = out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return info


def table(rows: list[dict]) -> str:
    cols = [("Run", "run", "{}"), ("Model", "model", "{}"), ("dtype", "dtype", "{}"), ("Freeze", "freeze", "{}"),
            ("Val Dice", "dice", "{:.4f}"), ("Val IoU", "iou", "{:.4f}"), ("Train loss", "train_loss", "{:.4f}"),
            ("Val loss", "val_loss", "{:.4f}"), ("Params (M)", "params_m", "{:.2f}"), ("Size MB", "size_mb", "{:.1f}"),
            ("Latency ms", "latency_ms", "{:.2f}"), ("p95 ms", "latency_p95_ms", "{:.2f}"), ("FPS", "fps", "{:.1f}"),
            ("GPU MB", "gpu_peak_mb", "{:.0f}")]
    lines = ["| " + " | ".join(c[0] for c in cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join("-" if r.get(k) is None else f.format(r[k]) for _, k, f in cols) + " |")
    return "\n".join(lines)


def compare(runs, checkpoint_root="training/checkpoints", precisions=("fp32", "fp16"), device="auto",
            root="data/raw/tn3k", split_file="data/splits/tn3k_split.json", out_dir="experiments/encoder_study",
            batch_size=8, warmup=10, iterations=50, allow_mismatch=False, max_images=None):
    paths = {run: Path(checkpoint_root) / run / "best_model.pth" for run in runs}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing checkpoints (train these runs first): {missing}")

    records = {run: run_record(path) for run, path in paths.items()}
    split_sha = hashlib.sha256(Path(split_file).read_bytes()).hexdigest()
    problems = find_mismatches(records, split_sha)
    if problems and not allow_mismatch:
        raise ValueError("Runs are not comparable (use --allow-mismatch to report anyway):\n  " + "\n  ".join(problems))

    rows, env = run_benchmark(
        [str(p) for p in paths.values()], list(precisions), "val", device, batch_size, iterations, warmup,
        image_size=records[runs[0]].get("image_size") or 256, root=root, split_file=split_file,
        max_images=max_images, isolate_memory=True,
    )
    by_path = {str(p): run for run, p in paths.items()}
    for row in rows:
        run = by_path[row["checkpoint"]]
        row.update(run=run, params_m=row["params"] / 1e6, **records[run])
    env.update(software_info())

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result = {"environment": env, "mismatches": problems, "images": max_images or "all validation", "results": rows}
    (out / "comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    notes = ""
    if problems:
        notes += "**WARNING: conditions differ, do not rank these runs.**\n\n" + "".join(f"- {p}\n" for p in problems) + "\n"
    if max_images:
        notes += f"**Partial run: only {max_images} validation images.**\n\n"
    (out / "comparison.md").write_text(
        f"Environment: `{json.dumps(env)}`\n\n{notes}{table(rows)}\n", encoding="utf-8")
    return rows, problems


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help="run names; put the baseline first")
    p.add_argument("--checkpoint-root", default="training/checkpoints")
    p.add_argument("--precision", nargs="+", default=["fp32", "fp16"], choices=["fp32", "fp16"])
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iterations", type=int, default=50)
    p.add_argument("--root", default="data/raw/tn3k")
    p.add_argument("--split-file", default="data/splits/tn3k_split.json")
    p.add_argument("--out", default="experiments/encoder_study")
    p.add_argument("--max-images", type=int)
    p.add_argument("--allow-mismatch", action="store_true")
    a = p.parse_args(argv)
    rows, problems = compare(a.runs, a.checkpoint_root, a.precision, a.device, a.root, a.split_file, a.out,
                             a.batch_size, a.warmup, a.iterations, a.allow_mismatch, a.max_images)
    print("\n" + table(rows))
    for problem in problems:
        print("WARNING", problem)
    print(f"\nsaved to {a.out}")


if __name__ == "__main__":
    main()
