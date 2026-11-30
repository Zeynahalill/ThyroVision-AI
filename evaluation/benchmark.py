import time

import torch

from models.baseline.unet import UNet
from models.advanced.attention_unet import AttentionUNet
from models.advanced.unet_plus_plus import UNetPlusPlus


DEVICE = torch.device("cpu")
INPUT_SIZE = (1, 1, 256, 256)
WARMUP_RUNS = 10
BENCHMARK_RUNS = 50


def benchmark_model(name, model):
    model = model.to(DEVICE)
    model.eval()

    x = torch.randn(INPUT_SIZE, device=DEVICE)

    with torch.no_grad():
        for _ in range(WARMUP_RUNS):
            _ = model(x)

    start = time.perf_counter()

    with torch.no_grad():
        for _ in range(BENCHMARK_RUNS):
            _ = model(x)

    end = time.perf_counter()

    total_time = end - start
    avg_time = total_time / BENCHMARK_RUNS
    fps = 1.0 / avg_time

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(f"{name}:")
    print(f"  Parameters: {parameters:,}")
    print(f"  Average inference time: {avg_time * 1000:.2f} ms")
    print(f"  FPS: {fps:.2f}")
    print()


def main():
    print("=== Model Inference Benchmark ===")
    print(f"Device: {DEVICE}")
    print(f"Input size: {INPUT_SIZE}")
    print(f"Warmup runs: {WARMUP_RUNS}")
    print(f"Benchmark runs: {BENCHMARK_RUNS}")
    print()

    models = [
        (
            "Baseline U-Net",
            UNet(
                in_channels=1,
                out_channels=1,
                features=(32, 64, 128, 256),
            ),
        ),
        (
            "Attention U-Net",
            AttentionUNet(
                in_channels=1,
                out_channels=1,
                features=(32, 64, 128, 256),
                use_residual=False,
            ),
        ),
        (
            "Residual Attention U-Net",
            AttentionUNet(
                in_channels=1,
                out_channels=1,
                features=(32, 64, 128, 256),
                use_residual=True,
            ),
        ),
        (
            "U-Net++",
            UNetPlusPlus(
                in_channels=1,
                out_channels=1,
                features=(32, 64, 128, 256),
                use_residual=False,
            ),
        ),
    ]

    for name, model in models:
        benchmark_model(name, model)


if __name__ == "__main__":
    main()