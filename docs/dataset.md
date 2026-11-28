# Dataset: TN3K

**Source:** Gong et al., *Thyroid region prior guided attention for ultrasound
segmentation of thyroid nodules*, Computers in Biology and Medicine, 2023.
doi:10.1016/j.compbiomed.2022.106389

* Official repository: <https://github.com/haifangong/TRFE-Net-for-thyroid-nodule-segmentation>
* Download (Google Drive, `Thyroid Dataset.zip`, 377 MB):
  <https://drive.google.com/file/d/1reHyY5eTZ5uePXMVMzFOq5j3eFOSp50F/view?usp=sharing>

3,493 grayscale ultrasound images from 2,421 patients, each with an expert
nodule mask. Some images contain more than one nodule.

## Setup

Extract only the `tn3k` folder to `data/raw/tn3k/` (not committed to git):

```
data/raw/tn3k/
├── trainval-image/   2879 images
├── trainval-mask/    2879 masks
├── test-image/       614 images
├── test-mask/        614 masks
└── tn3k-trainval-fold0..4.json   (official folds)
```

**Do not re-run the split.** Use the committed `data/splits/tn3k_split.json`
so every model is trained and evaluated on the same images.

## Usage

```python
from data_engineering import get_dataloaders

if __name__ == "__main__":  # required on Windows when num_workers > 0
    loaders = get_dataloaders(batch_size=8, image_size=256)
    for batch in loaders["train"]:
        x = batch["image"]         # (B, 1, 256, 256) float32, normalised
        y = batch["mask"]          # (B, 1, 256, 256) float32, 0/1
        ids = batch["id"]          # e.g. "trainval/0012"
        sizes = batch["orig_size"] # (B, 2) original [H, W]
```

| argument | default | notes |
|----------|---------|-------|
| `image_size` | 256 | square output size |
| `in_channels` | 1 | 3 for ImageNet-pretrained encoders |
| `resize_mode` | `resize` | `letterbox` keeps aspect ratio |
| `augment` | True | train only |
| `num_workers` | 2 | 0 if multiprocessing fails |

Back to original resolution (computer vision / backend):

```python
from data_engineering import restore_mask
full_mask = restore_mask(pred_mask, orig_size=(h, w), resize_mode="resize")
```

## Split

| subset | source | images |
|--------|--------|--------|
| train | TN3K trainval | 2439 |
| val | TN3K trainval | 440 |
| test | official TN3K test, untouched | 614 |

TN3K does not publish patient IDs, so a true patient-level split is not
possible. The `grouped` method approximates it:

1. Each image gets a 64-bit perceptual hash (dHash).
2. Images within Hamming distance 6 are grouped as near-duplicates
   (likely the same patient/nodule); 89 images were merged into groups
   (2790 groups).
3. Whole groups go to train or val, stratified by nodule size (seed 42, 15 % val).

Result: 0 groups shared between train and val, 0 test images with a
near-duplicate in trainval, 0 empty masks.
Limitation: views of the same patient that look different are not detected.

For comparison with published results, use the official folds:
`python -m data_engineering.split_dataset --method official --fold 0`.

## Pre-processing

* Grayscale reading; masks thresholded at 127 → {0, 1} (masks are JPG).
* Normalisation with train-set statistics: mean 0.2361, std 0.2052.
* Train augmentation (image and mask together, Albumentations): horizontal
  flip, affine (scale ±10 %, shift ±5 %, rotation ±15°), brightness/contrast,
  gamma, light Gaussian blur. No vertical flip.
* Masks are resized with nearest-neighbour interpolation to stay binary.

## Commands

```bash
python -m data_engineering.split_dataset                 # create split (done once)
python -m data_engineering.visualize --augmented         # check samples
python -m data_engineering.make_dummy_dataset            # fake data for testing
pytest -q tests/test_data_engineering.py
```
