Environment: `{"torch": "2.9.1+cu128", "device": "cuda", "cpu": "Intel64 Family 6 Model 186 Stepping 2, GenuineIntel", "threads": 8, "gpu": "NVIDIA GeForce RTX 4060 Laptop GPU", "cuda": "12.8", "python": "3.10.11", "os": "Windows-10-10.0.26300-SP0", "timm": "1.0.32", "gpu_driver_memory": "581.57, 8188 MiB"}`

| Run | Model | dtype | Freeze | Val Dice | Val IoU | Train loss | Val loss | Params (M) | Size MB | Latency ms | p95 ms | FPS | GPU MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| enc_baseline_unet_s42 | U-Net | fp32 | - | 0.4928 | 0.3720 | 0.6358 | 0.6111 | 7.76 | 29.6 | 4.49 | 7.74 | 222.5 | 43 |
| enc_baseline_unet_s42 | U-Net | fp16 | - | 0.4928 | 0.3720 | 0.6358 | 0.6111 | 7.76 | 14.8 | 5.89 | 9.09 | 169.7 | 23 |
| enc_vgg19_transpose_none_none_s42 | U-Net VGG19 Transpose | fp32 | none | 0.6829 | 0.5614 | 0.5786 | 0.5291 | 24.13 | 92.1 | 12.15 | 22.34 | 82.3 | 109 |
| enc_vgg19_transpose_none_none_s42 | U-Net VGG19 Transpose | fp16 | none | 0.6828 | 0.5613 | 0.5786 | 0.5291 | 24.13 | 46.1 | 8.58 | 12.85 | 116.6 | 58 |
| enc_mobilenetv2_transpose_none_none_s42 | U-Net MobileNetV2 Transpose | fp32 | none | 0.5868 | 0.4575 | 0.6734 | 0.6141 | 4.18 | 16.1 | 15.50 | 22.55 | 64.5 | 22 |
| enc_mobilenetv2_transpose_none_none_s42 | U-Net MobileNetV2 Transpose | fp16 | none | 0.5868 | 0.4575 | 0.6734 | 0.6141 | 4.18 | 8.0 | 14.71 | 18.73 | 68.0 | 13 |
| enc_mobilenetv3_transpose_none_none_s42 | U-Net MobileNetV3 Transpose | fp32 | none | 0.6169 | 0.4889 | 0.6603 | 0.6044 | 5.56 | 21.3 | 15.79 | 22.47 | 63.3 | 27 |
| enc_mobilenetv3_transpose_none_none_s42 | U-Net MobileNetV3 Transpose | fp16 | none | 0.6171 | 0.4892 | 0.6603 | 0.6044 | 5.56 | 10.6 | 18.00 | 24.33 | 55.6 | 16 |
| enc_mobilenetv4_transpose_none_none_s42 | U-Net MobileNetV4 Transpose | fp32 | none | 0.6198 | 0.4943 | 0.5513 | 0.4876 | 3.84 | 14.8 | 13.46 | 18.65 | 74.3 | 21 |
| enc_mobilenetv4_transpose_none_none_s42 | U-Net MobileNetV4 Transpose | fp16 | none | 0.6196 | 0.4942 | 0.5513 | 0.4876 | 3.84 | 7.4 | 15.45 | 20.32 | 64.7 | 12 |
