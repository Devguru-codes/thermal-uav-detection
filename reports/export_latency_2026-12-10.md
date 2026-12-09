# Export and latency, HIT-UAV official test split

GPU: Tesla T4. CPU: Intel(R) Xeon(R) CPU @ 2.00GHz (4 logical cores). Batch 1, 640 px.

- end-to-end: wall clock per image around the library's predict call (pre + inference + post), one HIT-UAV test image per call (YOLO: Ultralytics predict, conf 0.25; RF-DETR: rfdetr predict, threshold 0.5).
- model-only: the forward pass alone. For YOLO rows it is Ultralytics' own inference time from the same calls; for RF-DETR ONNX rows it is sess.run on a preprocessed tensor (no pre/post).
- median and p90 over the timed runs after 20 warm-up calls (200 on GPU, 100 on CPU).
- mAP from YOLO(path).val(split='test', batch=1); '-' = not measured. Size: the weights/export file.

Versions: {"ultralytics": "8.4.221", "rfdetr": "1.12.1", "torch": "2.11.0+cu130", "torchvision": "0.26.0+cu130", "onnx": "1.21.0", "onnxruntime": "1.30.0", "onnxruntime-gpu": "1.30.0", "tensorrt-cu13": "11.5.0.63", "cuda": "13.0"}

| model | runtime | precision | device | latency scope | median ms | p90 ms | model-only median ms | mAP50 | mAP50-95 | size MB | note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| yolo26n_s0 | pytorch | fp32 | cuda | end-to-end | 11.1 | 11.7 | 8.7 | 0.880 | 0.582 | 5.2 |  |
| yolo26n_s0 | pytorch | fp16 | cuda | end-to-end | 13.7 | 15.5 | 11.0 | 0.880 | 0.582 | 5.2 |  |
| yolo26n_s0 | onnxruntime | fp32 | cuda | end-to-end | 7.8 | 8.0 | 5.2 | 0.871 | 0.570 | 9.4 |  |
| yolo26n_s0 | onnxruntime | fp32 | cpu | end-to-end | 49.4 | 51.2 | 45.8 | 0.871 | 0.570 | 9.4 |  |
| yolo26n_s0 | tensorrt | fp16 | cuda | end-to-end | 4.3 | 5.1 | 1.7 | 0.871 | 0.569 | 53.7 |  |
| yolo26s_s0 | pytorch | fp32 | cuda | end-to-end | 11.7 | 12.6 | 9.2 | 0.881 | 0.593 | 19.4 |  |
| yolo26s_s0 | pytorch | fp16 | cuda | end-to-end | 13.3 | 14.5 | 10.8 | 0.880 | 0.592 | 19.4 |  |
| yolo26s_s0 | onnxruntime | fp32 | cuda | end-to-end | 15.2 | 15.7 | 12.6 | 0.870 | 0.574 | 36.4 |  |
| yolo26s_s0 | onnxruntime | fp32 | cpu | end-to-end | 134.9 | 138.7 | 130.8 | 0.870 | 0.574 | 36.4 |  |
| yolo26s_s0 | tensorrt | fp16 | cuda | end-to-end | 5.1 | 6.3 | 2.6 | 0.870 | 0.575 | 90.7 |  |
| rfdetr-s_s0 | pytorch | fp32 | cuda | end-to-end | 47.0 | 49.1 | - | - | - | 122.5 |  |
| rfdetr-s_s0 | pytorch | fp32 | cpu | end-to-end | 640.7 | 661.7 | - | - | - | 122.5 |  |
| rfdetr-s_s0 | onnxruntime | fp32 | cuda | model-only | 40.4 | 40.7 | 40.4 | - | - | 115.4 |  |
| rfdetr-s_s0 | onnxruntime | fp32 | cpu | model-only | 635.6 | 658.1 | 635.6 | - | - | 115.4 |  |
