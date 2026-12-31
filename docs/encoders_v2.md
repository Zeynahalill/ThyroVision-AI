# V2 Task 01: Pretrained Encoders

## Status

| Item | State |
|---|---|
| Four encoders, U-Net integration, training, tools, tests | Done |
| Architecture cost on CPU | Measured (below) |
| ImageNet weight loading, MobileNetV2 and V3 | Verified with the official release files |
| ImageNet weight loading, VGG19 and MobileNetV4 | **Pending** (listed in the timm registry, download not possible in the build environment) |
| TN3K training, Dice, IoU, losses | **Pending** |
| GPU latency, FPS, memory, FP32 vs FP16 | **Pending** |

## Architecture decisions

| Encoder | timm model (default) | Channels at strides 2, 4, 8, 16, 32 | Encoder params |
|---|---|---|---|
| `vgg19` | `vgg19_bn.tv_in1k` | 128, 256, 512, 512, 512 | 20.03 M |
| `mobilenetv2` | `mobilenetv2_100.ra_in1k` | 16, 24, 32, 96, 320 | 1.81 M |
| `mobilenetv3` | `mobilenetv3_large_100.ra_in1k` | 16, 24, 40, 112, 960 | 2.97 M |
| `mobilenetv4` | `mobilenetv4_conv_small.e2400_r224_in1k` | 32, 32, 64, 96, 960 | 1.26 M |

* **One library (timm)** for all four, because torchvision has no MobileNetV4. VGG19 uses the
  BatchNorm variant; `--encoder-variant vgg19` selects the plain one.
* **Same layout for every encoder.** Stride 32 goes through a 1x1 projection to 256 channels (the
  bottleneck). Five decoder stages (256, 128, 64, 32, 16) reuse the existing `DecoderBlock`, so
  SE, CBAM, bilinear and transposed convolution work unchanged.
* **Full-resolution stem.** The MobileNets have no stride-1 feature, so a small trainable
  `DoubleConv` on the input gives the last skip. All four encoders get it.
* **Grayscale input.** timm sums the RGB filters of the first convolution. The model converts the
  dataset-normalised pixels to the mean and std of the pretrained weights. The data pipeline is
  unchanged. `--input-norm dataset` turns this off.
* **Freezing** (`--freeze-strategy none|frozen|warmup`) also keeps the frozen BatchNorm layers in
  eval mode. `--encoder-learning-rate` gives the encoder its own rate.
* **Checkpoints** store the architecture, the input statistics and the weight origin (tag, hub id,
  timm version, SHA-256 of the initial weights). Loading a checkpoint never downloads anything.
* A failed weight download raises an error. It never falls back to random weights.

## Reproducibility fix (also affects existing models)

With Albumentations 2.x, `set_seed` did not reach the augmentation generator: two runs with seed 42
produced different batches. `training/train.py` now seeds it. Earlier histories in `experiments/`
were produced without this, so retrain the baseline for any comparison.

## Installation (Windows PowerShell, from the repository root)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# CUDA build; pick the line matching your driver at https://pytorch.org/get-started/locally/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt psutil
python -m training.check_pretrained
```

TN3K goes in `data\raw\tn3k` (`trainval-image`, `trainval-mask`, `test-image`, `test-mask`).
Keep the committed `data\splits\tn3k_split.json`.

## Training

All five models (baseline included), then the comparison table:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_encoder_study.ps1
powershell -ExecutionPolicy Bypass -File .\scripts\run_encoder_study.ps1 -FreezeStrategy warmup -FreezeEpochs 5
powershell -ExecutionPolicy Bypass -File .\scripts\run_encoder_study.ps1 -Seed 1
```

Each call retrains the baseline. Run names contain the decoder, skip, strategy and seed.

One model at a time:

```powershell
python -m training.train --model unet --run-name enc_baseline_unet_s42 --epochs 50 --batch-size 8 --seed 42 --deterministic
python -m training.train --model unet_encoder --encoder vgg19       --run-name enc_vgg19_s42 --epochs 50 --batch-size 8 --seed 42 --deterministic
python -m training.train --model unet_encoder --encoder mobilenetv2 --run-name enc_mnv2_s42  --epochs 50 --batch-size 8 --seed 42 --deterministic
python -m training.train --model unet_encoder --encoder mobilenetv3 --run-name enc_mnv3_s42  --epochs 50 --batch-size 8 --seed 42 --deterministic
python -m training.train --model unet_encoder --encoder mobilenetv4 --run-name enc_mnv4_s42  --epochs 50 --batch-size 8 --seed 42 --deterministic

python -m evaluation.compare_encoders --runs enc_baseline_unet_s42 enc_vgg19_s42 enc_mnv2_s42 enc_mnv3_s42 enc_mnv4_s42
tensorboard --logdir experiments
```

Useful options: `--decoder-type bilinear`, `--skip-type cbam`, `--no-pretrained`,
`--learning-rate`, `--encoder-learning-rate 1e-5`, `--encoder-variant mobilenetv4_conv_medium`,
`--encoder-weights-path <file>` (offline). On out-of-memory, lower `--batch-size` for **all** runs.

GPU cost before training:

```powershell
python -m evaluation.profile_encoders --device cuda --precision fp32 fp16 --out experiments\encoder_study\profile_gpu
```

## Measured architecture cost

1 CPU thread (Xeon 2.60 GHz), PyTorch 2.16.0, FP32, 1x1x256x256, 5 warm-up and 30 timed runs,
transposed decoder, no attention, random weights. Source: `experiments/encoder_study/profile/`.

| Model | Params (M) | Size MB | GFLOPs | Latency ms | p95 ms | FPS |
|---|---|---|---|---|---|---|
| U-Net (baseline) | 7.76 | 29.6 | 24.07 | 340.1 | 378.7 | 2.9 |
| VGG19 U-Net | 24.13 | 92.1 | 59.00 | 683.7 | 700.1 | 1.5 |
| MobileNetV2 U-Net | 4.18 | 16.1 | 5.12 | 118.6 | 121.9 | 8.4 |
| MobileNetV3 U-Net | 5.56 | 21.3 | 5.02 | 113.3 | 117.7 | 8.8 |
| MobileNetV4 U-Net | 3.84 | 14.8 | 5.16 | 115.0 | 135.0 | 8.7 |

The three MobileNet models are about 2.9 times faster than the baseline here. Their differences
from each other are too small to rank. VGG19 is about twice as slow. **GPU ratios will differ**:
depthwise convolutions usually gain less on a GPU than their operation count suggests.

## Comparison table (accuracy)

| Model | Val Dice | Val IoU | Train loss | Val loss | GPU ms | FP16 ms | GPU MB |
|---|---|---|---|---|---|---|---|
| U-Net (retrained) | pending | pending | pending | pending | pending | pending | pending |
| VGG19 | pending | pending | pending | pending | pending | pending | pending |
| MobileNetV2 | pending | pending | pending | pending | pending | pending | pending |
| MobileNetV3 | pending | pending | pending | pending | pending | pending | pending |
| MobileNetV4 | pending | pending | pending | pending | pending | pending | pending |

For context only, the repository already records baseline U-Net validation Dice 0.7729 (Tesla T4,
6.54 ms FP32, 3.94 ms FP16). Do not put new runs next to these numbers: see the reproducibility fix.

## Tests

Linux, CPU, `THYROVISION_WEIGHTS_DIR` set to the two official weight files.

| Suite | Passed | Skipped |
|---|---|---|
| Original tests, before any change | 126 | 1 |
| Full suite after the change | 210 | 9 |

Skipped: 4 GPU FP16 tests, 4 weight download tests, 1 test needing `ultralytics`.
The training smoke tests use synthetic images, so their scores are not results.

```powershell
pytest -q
$env:THYROVISION_PRETRAINED_TESTS = "1"; pytest -q tests\test_encoders.py
```

## Study design notes

* The comparison is between whole architectures. The encoder models also differ from the baseline
  in depth (stride 32 against 16) and decoder width. To isolate the effect of pretraining, run each
  encoder with `--no-pretrained` too.
* One seed cannot separate close models. Use at least three seeds and report mean and spread, plus
  a paired per-image interval as in `evaluation/vision_study.py`.
* Choose the model on validation only. `compare_encoders` has no test split option. Evaluate the
  single chosen model once with `python -m evaluation.benchmark --subset test`.

## Limitations

* Freezing covers the whole encoder; there is no stage-by-stage unfreezing.
* The web dashboard does not list the new models. The catalog requires every listed checkpoint to
  exist, so adding untrained entries would break it. Loaders, segmentation pipeline and layer hooks
  already support them.
* `--deterministic` cannot make bilinear upsampling gradients deterministic on CUDA.
* `compare_encoders` keeps one model copy on the GPU when measuring memory. The older
  `evaluation.benchmark` default keeps two, so those GPU MB values are not comparable.
* `evaluation.xai` and `evaluation.error_analysis` always use 256x256 (existing behaviour).
* `evaluation/plot_results.py` has axis ranges fixed for the original four models.
* The script was run with PowerShell 7.4 on Linux using a stand-in `python`, not on Windows.

## Changed files

* `.gitignore` (modified)
* `backend/services/layer_monitor.py` (modified)
* `computer_vision/segmentation.py` (modified)
* `evaluation/benchmark.py` (modified)
* `evaluation/model_loader.py` (modified)
* `requirements.txt` (modified)
* `training/train.py` (modified)
* `training/visualize_results.py` (modified)
* `evaluation/compare_encoders.py` (new)
* `evaluation/profile_encoders.py` (new)
* `experiments/encoder_study/profile/profile.json` (new)
* `experiments/encoder_study/profile/profile.md` (new)
* `models/encoders/__init__.py` (new)
* `models/encoders/backbones.py` (new)
* `models/encoders/unet_encoder.py` (new)
* `scripts/run_encoder_study.ps1` (new)
* `tests/test_encoders.py` (new)
* `training/check_pretrained.py` (new)
* `docs/encoders_v2.md` (new)
