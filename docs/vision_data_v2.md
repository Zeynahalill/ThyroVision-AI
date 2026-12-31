# V2 Task 04: Computer Vision & Data

Validation split only (440 images). The test split was used for file-integrity checks, nothing else.

| Part | Code | Output |
|---|---|---|
| Data quality | `python -m data_engineering.quality` | `experiments/data_quality/` |
| Filters | `data_engineering/filters.py`, `--image-filter {none,clahe,lee}` in `training/train.py` | `experiments/v2_filter_*/` |
| Mask clean-up | `computer_vision/postprocess.py` | |
| Radiomics table | `python -m computer_vision.radiomics` | `experiments/radiomics/features.csv` |
| All comparisons | `python -m evaluation.vision_study` | `experiments/v2_vision_study/` |

## Results

* **Data:** 0 broken, missing or empty files in 3,493 pairs. The V1 Attention U-Net is weakest on
  small nodules (Dice 62.1% vs 80.1%) and low contrast (71.4% vs 78.7%).
* **Filters, retrained with the same settings:** no filter 77.88%, CLAHE 77.32% (-0.55, 95% CI -1.82 to +0.74),
  Lee 77.89% (+0.01, -1.19 to +1.21). No reliable gain, so the default stays `none`.
* **Do not add a filter to a model trained without it:** CLAHE -2.53, Lee -1.32 points, both reliable drops.
* **Mask clean-up:** +0.12 points (0.03 to 0.21). It can delete a correct small nodule when the model
  also marks a larger false region.
* **Features from predicted masks:** brightness, texture and size are stable (Spearman 0.84-0.96);
  circularity (0.27) and solidity (0.05) are not and should not feed a risk model.

## Limits

One training run per filter: the intervals cover the choice of images, not training randomness.
Caliper marks were found in 876 train/val images; this is a lower bound (see `quality.py`).
TN3K files have no benign/malignant label, so no risk model was built. The authors publish a labelled set,
TNCD (<https://github.com/chenghui-666/ACL>); check its terms and its overlap with our test split first.
`evaluation/benchmark.py` builds its data without a filter: score CLAHE/Lee checkpoints with `vision_study.py`.
