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
| `evaluation/plot_results.py` | Summary figure from the benchmark and per-image CSVs |
| `tests/test_evaluation.py` | 10 tests |

## Commands

Checkpoints go in `training/checkpoints/<run_name>/best_model.pth` (not in git).

```bash
python -m evaluation.benchmark --checkpoints training/checkpoints/*/best_model.pth --precision fp32 fp16
python -m evaluation.error_analysis --checkpoint training/checkpoints/baseline_unet_v1/best_model.pth
python -m evaluation.xai --checkpoint training/checkpoints/baseline_unet_v1/best_model.pth
python -m evaluation.plot_results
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

## Results (V1 models, validation set, 440 images)

Run on Colab (Tesla T4, CUDA 13.0) with `notebooks/v2_evaluation_colab.ipynb`.
Raw files: `experiments/v2_evaluation/`.

![Model comparison](../experiments/v2_evaluation/model_comparison.png)

### Accuracy and speed

| Model | Params (M) | Dice | IoU | Precision | Recall | FP32 ms | FP16 ms | Speedup | FP16 FPS |
|---|---|---|---|---|---|---|---|---|---|
| Attention U-Net | 7.85 | **0.7811** | **0.6769** | 0.810 | 0.830 | 7.15 | 5.16 | 1.38x | 193.7 |
| U-Net++ | 9.16 | 0.7781 | 0.6737 | 0.820 | 0.822 | 17.36 | 10.90 | 1.59x | 91.7 |
| Residual Attention U-Net | 8.20 | 0.7760 | 0.6718 | 0.827 | 0.802 | 8.74 | 6.44 | 1.36x | 155.3 |
| U-Net | 7.76 | 0.7729 | 0.6701 | 0.810 | 0.830 | 6.54 | **3.94** | **1.66x** | **254.0** |

Latency: batch size 1, mean of 100 runs after 20 warm-up runs.

* The four models are within 0.009 Dice of each other. Attention U-Net is the most accurate,
  U-Net is the fastest; U-Net++ is 2.0-2.7x slower in FP32 because of its nested skip
  connections at full resolution.
* **FP16** is 1.36-1.66x faster and uses about 30 % less GPU memory (e.g. U-Net++ 192 → 138 MB).
  Dice changed by at most 0.0001 and 99.99 % of mask pixels are identical to FP32, so FP16
  caused no measurable accuracy loss on this validation set.
* On the development laptop CPU (Intel, no native BF16) the same option runs as BF16:
  accuracy is unchanged (Dice change ≤ 0.0004 on 100 images, mask agreement > 99.8 %) but it is
  much slower than FP32, so BF16 speed was not measured there (`experiments/v2_evaluation/cpu/`).

### Error analysis

| Model | Dice < 0.5 | Dice < 0.7 | Over-seg. | Under-seg. | Missed | Boundary |
|---|---|---|---|---|---|---|
| Attention U-Net | 38 | 102 | 53 | 27 | 15 | 7 |
| U-Net++ | 41 | 97 | 43 | 32 | 21 | 1 |
| Residual Attention U-Net | 41 | 94 | 39 | 26 | 24 | 5 |
| U-Net | 55 | 103 | 56 | 23 | 18 | 6 |

Error types are counted for images with Dice < 0.7.

* Median Dice is about 0.85 for every model; the mean is pulled down by a small group of failures.
* Over-segmentation is the most common error: the predicted nodule is larger than the annotation.
* Six images are missed completely (Dice < 0.1) by all four models (`trainval/0207`, `0260`,
  `0315`, `0354`, `0703`, `0822`). By visual inspection, `0260` and `0354` show low contrast with
  the surrounding tissue, while the annotated region in the other four is small or thin. In `0703`
  the caliper marks are away from the annotated region, so that label is worth re-checking.

### Seg-Grad-CAM

Based on the 4 best and 4 worst validation images of each model.

* Best images: the last decoder layer has 99-100 % of its heatmap inside the annotated nodule. This
  is partly expected, because the explained score is the sum of logits inside the predicted mask.
* The bottleneck is more informative and varies more (34-98 % inside the nodule). In some images,
  e.g. `trainval/2477`, part of its response is on the image border.
* Worst images: 0-16 % of the heatmap is inside the nodule. When the predicted mask is empty the
  score falls back to the whole output, so these maps are not directly comparable with the best cases.
* Early encoder layers (e.g. `encoder.3`, `conv3_0`) respond to edges and texture over the whole
  image, as expected.

Segmentation output alone is not a cancer diagnosis.
