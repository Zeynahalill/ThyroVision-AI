Environment: `{"torch": "2.15.0+cpu", "device": "cpu", "cpu": "Intel64 Family 6 Model 142 Stepping 12, GenuineIntel", "threads": 4}`

| Model | dtype | Dice | IoU | Params (M) | Latency ms | p95 ms | FPS | Speedup | Mask agree | GPU MB |
|---|---|---|---|---|---|---|---|---|---|---|
| Attention U-Net | fp32 | 0.7811 | 0.6769 | 7.85 | 2001.02 | 3124.45 | 0.5 | - | - | - |
| U-Net | fp32 | 0.7729 | 0.6701 | 7.76 | 567.52 | 1010.49 | 1.8 | - | - | - |
| Residual Attention U-Net | fp32 | 0.7760 | 0.6718 | 8.20 | 740.32 | 1114.62 | 1.4 | - | - | - |
| U-Net++ | fp32 | 0.7781 | 0.6737 | 9.16 | 3404.76 | 7908.57 | 0.3 | - | - | - |
