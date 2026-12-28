Environment: `{"torch": "2.15.0+cpu", "device": "cpu", "cpu": "Intel64 Family 6 Model 142 Stepping 12, GenuineIntel", "threads": 4}`

| Model | dtype | Dice | IoU | Params (M) | Latency ms | p95 ms | FPS | Speedup | Mask agree | GPU MB |
|---|---|---|---|---|---|---|---|---|---|---|
| Attention U-Net | fp32 | 0.7128 | 0.6093 | 7.85 | 355.84 | 368.01 | 2.8 | - | - | - |
| Attention U-Net | bf16 | 0.7129 | 0.6096 | 7.85 | - | - | - | - | 99.8932% | - |
| U-Net | fp32 | 0.7317 | 0.6295 | 7.76 | 283.61 | 295.52 | 3.5 | - | - | - |
| U-Net | bf16 | 0.7314 | 0.6291 | 7.76 | - | - | - | - | 99.9470% | - |
| Residual Attention U-Net | fp32 | 0.7065 | 0.5979 | 8.20 | 270.44 | 291.92 | 3.7 | - | - | - |
| Residual Attention U-Net | bf16 | 0.7064 | 0.5981 | 8.20 | - | - | - | - | 99.9214% | - |
| U-Net++ | fp32 | 0.7113 | 0.6072 | 9.16 | 612.20 | 634.16 | 1.6 | - | - | - |
