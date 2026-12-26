# Task 05: Evaluation, Optimization & XAI

Branch: `feature/v2-evaluation-xai`

| File | Purpose |
|------|---------|
| `evaluation/model_loader.py` | Builds any model from its checkpoint (`model_config` saved by `training/train.py`) |
| `evaluation/metrics.py` | Per-image Dice, IoU, precision, recall, FP/FN pixels |
| `evaluation/benchmark.py` | Accuracy, latency, FPS, parameters, size, GPU memory, CPU/RAM |
| `optimization/fp16.py` | FP16 inference on CUDA (BF16 on CPU) |
| `evaluation/xai.py` | Seg-Grad-CAM heatmaps for encoder, bottleneck and decoder layers |
| `evaluation/error_analysis.py` | Per-image results, automatic worst-case selection, error maps |
| `tests/test_evaluation.py` | 10 tests |

## Commands

Checkpoints go in `training/checkpoints/<run_name>/best_model.pth` (not in git).

```bash
python -m evaluation.benchmark --checkpoints training/checkpoints/*/best_model.pth --precision fp32 fp16
python -m evaluation.error_analysis --checkpoint training/checkpoints/baseline_unet_v1/best_model.pth
python -m evaluation.xai --checkpoint training/checkpoints/baseline_unet_v1/best_model.pth
pytest -q tests/test_evaluation.py
```

Outputs are written to `experiments/v2_evaluation/`.
Default subset is `val`; use `--subset test` only for the final report, never for model selection.

## Adding a V2 model

```python
from evaluation.model_loader import register_model
register_model("unet_mobilenetv3", lambda cfg: MyModel(**cfg), xai_layers=["encoder.4", "bottleneck", "decoder.3"])
```

The checkpoint's `model_config["model"]` must match the registered name.

## Method notes

* **Benchmark:** latency is measured with batch size 1 after warm-up runs, with CUDA
  synchronisation; p50/p95 are reported. Throughput is also measured with the evaluation batch size.
* **FP16:** weights and inputs are cast with `.half()` on CUDA. CPUs have no fast FP16 kernels,
  so the same option runs BF16 autocast there. `mask_agreement` is the share of pixels where the
  reduced-precision mask equals the FP32 mask; `dice_change` is the Dice difference.
* **Seg-Grad-CAM** (Vinogradova et al., 2020): the score is the sum of output logits inside the
  predicted mask; channel weights are the spatially averaged gradients of that score. The
  `in GT` value on each map is the share of heatmap energy inside the ground-truth mask.
* **Error types** (for images with low Dice): `missed` (no prediction or recall < 0.3),
  `over_segmentation` (FP > 2×FN), `under_segmentation` (FN > 2×FP), otherwise `boundary`.
* Error maps: green = correct, red = extra (FP), blue = missed (FN).

Segmentation output alone is not a cancer diagnosis.
