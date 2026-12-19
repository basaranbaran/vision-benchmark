| Model | Runtime | Precision | COCO AP50:95 | AP50 | AP_small | Median latency (ms) | p90 (ms) | Round medians (ms) | Throttled |
|:--|:--|:--|--:|--:|--:|--:|--:|--:|:--|
| YOLO26-N | ONNX Runtime | fp32 | 40.3 | 55.8 | 19.8 | 18.93 | 26.97 | 17.5–26.6 | no |
| YOLO11-N | ONNX Runtime | fp32 | 38.4 | 53.7 | 20.2 | 20.89 | 29.35 | 19.0–26.3 | no |
| YOLO26-S | ONNX Runtime | fp32 | 47.7 | 64.3 | 29.8 | 42.45 | 61.93 | 38.4–67.9 | no |
| YOLO11-S | ONNX Runtime | fp32 | 45.7 | 62.1 | 28.7 | 43.78 | 60.57 | 39.0–71.3 | no |
| RF-DETR-N | ONNX Runtime | fp32 | 48.4 | 67.5 | 25.3 | 49.22 | 76.79 | 45.2–80.7 | no |
| RF-DETR-S | ONNX Runtime | fp32 | 53.0 | 72.1 | 31.8 | 91.92 | 151.19 | 84.3–193.8 | no |
| YOLO26-M | ONNX Runtime | fp32 | 52.5 | 69.7 | 36.0 | 111.88 | 156.64 | 101.8–139.0 | no |
| YOLO11-M | ONNX Runtime | fp32 | 50.4 | 66.9 | 32.8 | 112.97 | 153.35 | 103.0–148.5 | no |
| RF-DETR-M | ONNX Runtime | fp32 | 54.8 | 73.6 | 36.0 | 125.54 | 203.28 | 112.8–231.4 | no |
| YOLO26-N | OpenVINO | fp16 | 40.2 | 55.8 | 19.4 | 16.80 | 21.45 | 14.8–21.9 | no |
| YOLO26-S | OpenVINO | fp16 | 47.7 | 64.3 | 29.8 | 32.71 | 41.19 | 30.1–44.8 | no |
| YOLO26-M | OpenVINO | fp16 | 52.5 | 69.7 | 35.8 | 71.21 | 91.66 | 68.7–119.8 | no |
