import re

from card import card_html, chart_svg
from report import Row

# (family, size, runtime, precision, AP, median ms): the Mac results, rounded
POINTS = [
    ("RF-DETR", "N", "onnxruntime", "fp32", 48.4, 49.2),
    ("RF-DETR", "S", "onnxruntime", "fp32", 53.0, 91.9),
    ("RF-DETR", "M", "onnxruntime", "fp32", 54.8, 125.5),
    ("YOLO11", "N", "onnxruntime", "fp32", 38.4, 20.9),
    ("YOLO11", "S", "onnxruntime", "fp32", 45.7, 43.8),
    ("YOLO11", "M", "onnxruntime", "fp32", 50.4, 113.0),
    ("YOLO26", "N", "onnxruntime", "fp32", 40.3, 18.9),
    ("YOLO26", "S", "onnxruntime", "fp32", 47.7, 42.5),
    ("YOLO26", "M", "onnxruntime", "fp32", 52.5, 111.9),
    ("YOLO26", "N", "openvino", "fp16", 40.2, 16.8),
    ("YOLO26", "S", "openvino", "fp16", 47.7, 32.7),
    ("YOLO26", "M", "openvino", "fp16", 52.5, 71.2),
]


def _rows() -> list[Row]:
    return [
        Row(
            label=f"{family}-{size}", family=family, size=size, runtime=runtime, precision=precision,
            ap=ap, ap50=0.0, ap75=0.0, ap_small=0.0, ap_medium=0.0, ap_large=0.0,
            latency_median=ms, latency_p90=ms, latency_p99=ms, latency_images=1000, latency_source="interleaved",
            round_min=ms, round_max=ms, images=5000, throttled=False, host="test",
        )
        for family, size, runtime, precision, ap, ms in POINTS
    ]


def test_chart_labels_stay_inside_the_plot() -> None:
    width, height = 1056, 760
    svg = chart_svg([r for r in _rows() if r.runtime == "onnxruntime"], width, height)
    labels = re.findall(r'<text x="([\d.]+)" y="([\d.]+)" text-anchor="\w+" class="point-label">', svg)
    assert len(labels) == 9
    for x, y in labels:
        assert 0 <= float(x) <= width
        assert 19 <= float(y) <= height - 72


def test_card_uses_rounded_numbers_from_the_rows() -> None:
    page = card_html(_rows())
    assert "RF-DETR-S: 0.5 AP above YOLO26-M and 20 ms faster." in page
    assert "112 → 71 ms" in page
    assert "Fastest model: YOLO26-N" in page
    assert "1,000 images per model" in page
