| Model | Runtime | Precision | COCO AP50:95 | AP50 | AP_small | Median latency (ms) | p90 (ms) | Round medians (ms) | Throttled |
|:--|:--|:--|--:|--:|--:|--:|--:|--:|:--|
| YOLO26-N | ONNX Runtime | fp32 | 40.3 | 55.8 | 19.8 | 15.95 | 24.42 | 14.9–20.4 | no |
| YOLO11-N | ONNX Runtime | fp32 | 38.4 | 53.7 | 20.2 | 18.67 | 26.06 | 16.7–23.3 | no |
| YOLO26-S | ONNX Runtime | fp32 | 47.7 | 64.3 | 29.8 | 35.43 | 52.58 | 34.2–67.2 | no |
| YOLO11-S | ONNX Runtime | fp32 | 45.7 | 62.1 | 28.7 | 37.43 | 52.86 | 35.3–53.0 | no |
| RF-DETR-N | ONNX Runtime | fp32 | 48.4 | 67.5 | 25.3 | 44.27 | 64.47 | 41.4–53.2 | no |
| RF-DETR-S | ONNX Runtime | fp32 | 53.0 | 72.1 | 31.8 | 83.47 | 119.05 | 76.1–132.0 | no |
| YOLO26-M | ONNX Runtime | fp32 | 52.5 | 69.7 | 36.0 | 101.58 | 130.62 | 93.6–130.0 | no |
| YOLO11-M | ONNX Runtime | fp32 | 50.4 | 66.9 | 32.8 | 102.14 | 137.16 | 94.2–132.9 | no |
| RF-DETR-M | ONNX Runtime | fp32 | 54.8 | 73.6 | 36.0 | 115.44 | 177.57 | 103.1–174.4 | no |
| YOLO26-N | OpenVINO | fp16 | 40.2 | 55.8 | 19.4 | 15.10 | 18.82 | 14.1–17.6 | no |
| YOLO26-S | OpenVINO | fp16 | 47.7 | 64.3 | 29.8 | 29.68 | 36.61 | 28.5–35.4 | no |
| YOLO26-M | OpenVINO | fp16 | 52.5 | 69.7 | 35.8 | 67.49 | 78.29 | 65.7–73.1 | no |
| YOLO26-N | OpenVINO | fp32 | 40.3 | 55.8 | 19.8 | 19.47 | 24.63 | 18.6–24.2 | no |
| YOLO26-S | OpenVINO | fp32 | 47.7 | 64.3 | 29.8 | 46.32 | 53.88 | 45.7–54.7 | no |
| RF-DETR-N | OpenVINO | fp32 | 48.4 | 67.5 | 25.3 | 67.41 | 81.01 | 65.4–75.1 | no |
| RF-DETR-S | OpenVINO | fp32 | 53.0 | 72.1 | 31.8 | 123.00 | 148.89 | 118.6–144.4 | no |
| YOLO26-M | OpenVINO | fp32 | 52.5 | 69.7 | 36.0 | 124.34 | 147.12 | 119.0–136.1 | no |
| RF-DETR-M | OpenVINO | fp32 | 54.8 | 73.6 | 36.0 | 159.59 | 188.52 | 154.0–186.5 | no |
