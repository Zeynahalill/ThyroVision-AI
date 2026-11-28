# Baseline U-Net — ThyroVision AI

## Overview

This module implements a baseline U-Net architecture from scratch using PyTorch for thyroid nodule segmentation in ultrasound images. It provides a reference for evaluating advanced segmentation architectures.

## Architecture

- U-Net with four encoder and decoder stages
- Double convolution blocks
- Batch normalization and ReLU activation
- Max pooling and transposed convolutions
- Skip connections
- Single-channel segmentation output
- No pretrained weights

## Dataset

TN3K — Thyroid Nodule Segmentation Dataset

| Split | Images |
|---|---:|
| Training | 2,439 |
| Validation | 440 |
| Test | 614 |
| Total | 3,493 |

## Training Configuration

| Parameter | Value |
|---|---|
| Epochs | 50 |
| Batch size | 8 |
| Input resolution | 256 × 256 |
| Optimizer | AdamW |
| Learning rate | 0.0001 |
| Loss function | BCE + Dice Loss |
| Mixed precision | FP16 |
| GPU | NVIDIA RTX 4060 |
| Framework | PyTorch 2.9.1 |
| Random seed | 42 |

## Validation Results

| Metric | Best Result |
|---|---:|
| Best epoch | 40 |
| Dice Score | 77.29% |
| IoU Score | 67.01% |
| Validation Loss | 0.19697 |

## Usage

Train the baseline model:

`python -m training.train --epochs 50 --batch-size 8 --image-size 256 --learning-rate 0.0001 --run-name baseline_unet_v1`

Generate segmentation visualizations:

`python -m training.visualize_results`

Generate training curves:

`python -m training.plot_history`

Export model weights:

`python -m training.export_model`

## Limitations

- Over-segmentation and under-segmentation were observed in some validation samples.
- Validation performance plateaued during later training epochs.
- Independent test-set evaluation remains pending.
- Patient-level separation could not be guaranteed due to unavailable patient identifiers.
- This model is intended for research and educational purposes, not clinical diagnosis.

## Future Improvements

- U-Net++ and Attention U-Net comparison
- Hyperparameter optimization
- Boundary-aware segmentation
- Model optimization and inference benchmarking
- Independent test-set evaluation

## Developer

Zeyna Halil — Task 02: Baseline Model Development

ThyroVision AI Research Project