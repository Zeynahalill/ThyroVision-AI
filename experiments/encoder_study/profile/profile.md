Environment: `{"torch": "2.16.0+cu132", "device": "cpu", "cpu": "x86_64", "threads": 1, "os": "Linux-6.18.44-fc-v5796-x86_64-with-glibc2.39", "image_size": 256, "batch_size": 1, "warmup": 5, "runs": 30, "decoder": "transpose", "skip": "none"}`

| Model | dtype | Params (M) | Size MB | GFLOPs | Latency ms | p95 ms | FPS | GPU MB |
|---|---|---|---|---|---|---|---|---|
| U-Net (baseline) | fp32 | 7.76 | 29.6 | 24.07 | 340.1 | 378.7 | 2.9 | - |
| U-Net vgg19_bn | fp32 | 24.13 | 92.1 | 59.00 | 683.7 | 700.1 | 1.5 | - |
| U-Net mobilenetv2_100 | fp32 | 4.18 | 16.1 | 5.12 | 118.6 | 121.9 | 8.4 | - |
| U-Net mobilenetv3_large_100 | fp32 | 5.56 | 21.3 | 5.02 | 113.3 | 117.7 | 8.8 | - |
| U-Net mobilenetv4_conv_small | fp32 | 3.84 | 14.8 | 5.16 | 115.0 | 135.0 | 8.7 | - |
