"""Architecture cost of the baseline and encoder U-Nets (no training needed).

Parameters, size, operations, latency and memory do not depend on weight values,
so they can be measured before training. No accuracy is reported here.

Usage:
    python -m evaluation.profile_encoders --precision fp32 fp16
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

from evaluation.benchmark import measure_speed, pick_device
from evaluation.model_loader import count_parameters, model_size_mb
from models.baseline.unet import UNet
from models.encoders import ENCODERS, EncoderUNet
from optimization.fp16 import InferenceRunner


def candidates(decoder_type: str, skip_type: str):
    yield "U-Net (baseline)", lambda: UNet()
    for name in ENCODERS:
        yield f"U-Net {ENCODERS[name][0]}", lambda n=name: EncoderUNet(
            n, pretrained=False, decoder_type=decoder_type, skip_type=skip_type)


def profile(device="auto", precisions=("fp32",), image_size=256, runs=50, warmup=10,
            decoder_type="transpose", skip_type="none", log=print):
    dev = pick_device(device)
    rows = []
    for label, build in candidates(decoder_type, skip_type):
        torch.manual_seed(0)
        model = build().eval()
        with torch.inference_mode(), FlopCounterMode(display=False) as flops:
            model(torch.zeros(1, 1, image_size, image_size))
        for precision in precisions:
            if precision == "fp16" and dev.type != "cuda":
                log("fp16 needs a CUDA GPU; skipped on this device")
                continue
            runner = InferenceRunner(model, dev, precision)
            speed = measure_speed(runner, image_size, 1, 1, warmup, runs)
            rows.append({
                "model": label,
                "dtype": precision,
                "params_m": count_parameters(model) / 1e6,
                "size_mb": model_size_mb(runner.model),
                "gflops": flops.get_total_flops() / 1e9,
                "latency_ms": speed["latency_ms"],
                "latency_p95_ms": speed["latency_p95_ms"],
                "fps": speed["fps"],
                "gpu_peak_mb": speed["gpu_peak_mb"],
            })
            log(f"{label:34s} {precision} {rows[-1]['latency_ms']:8.1f} ms")
            del runner
    env = {"torch": torch.__version__, "device": dev.type, "cpu": platform.processor() or platform.machine(),
           "threads": torch.get_num_threads(), "os": platform.platform(), "image_size": image_size,
           "batch_size": 1, "warmup": warmup, "runs": runs, "decoder": decoder_type, "skip": skip_type}
    if dev.type == "cuda":
        env.update(gpu=torch.cuda.get_device_name(dev), cuda=torch.version.cuda)
    return rows, env


def to_markdown(rows) -> str:
    lines = ["| Model | dtype | Params (M) | Size MB | GFLOPs | Latency ms | p95 ms | FPS | GPU MB |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        gpu = "-" if r["gpu_peak_mb"] is None else f"{r['gpu_peak_mb']:.0f}"
        lines.append(f"| {r['model']} | {r['dtype']} | {r['params_m']:.2f} | {r['size_mb']:.1f} | "
                     f"{r['gflops']:.2f} | {r['latency_ms']:.1f} | {r['latency_p95_ms']:.1f} | {r['fps']:.1f} | {gpu} |")
    return "\n".join(lines)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Measure model cost without training.")
    p.add_argument("--device", default="auto")
    p.add_argument("--precision", nargs="+", default=["fp32"], choices=["fp32", "fp16"])
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--runs", type=int, default=50)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--decoder-type", default="transpose", choices=["transpose", "bilinear"])
    p.add_argument("--skip-type", default="none", choices=["none", "se", "cbam"])
    p.add_argument("--out", default="experiments/encoder_study/profile")
    args = p.parse_args(argv)

    rows, env = profile(args.device, args.precision, args.image_size, args.runs, args.warmup,
                        args.decoder_type, args.skip_type)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "profile.json").write_text(json.dumps({"environment": env, "results": rows}, indent=2), encoding="utf-8")
    text = f"Environment: `{json.dumps(env)}`\n\n{to_markdown(rows)}\n"
    (out / "profile.md").write_text(text, encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main()
