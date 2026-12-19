"""Compare RF-DETR, YOLO11 and YOLO26 on COCO val2017 on this Mac with SAB.

Each row is one ONNX artifact, run by one CPU runtime at one precision. SAB times only
the graph call, scores the same run with pycocotools and watches the thermal state.

    uv run --project sab python compare.py --max_images=50 --output=results/smoke.json
    uv run --project sab python compare.py --sizes=n,s,m --runtimes=openvino --precisions=fp16
"""

from __future__ import annotations

import dataclasses
import os
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import fire

from power import PowerWatcher, on_ac_power
from sab.models.benchmark_rfdetr import RFDETRProcessor
from sab.models.benchmark_yolo26 import YOLO26Processor
from sab.models.benchmark_yolov11 import YOLOv11Processor
from sab.processors import Processor
from sab.request import ArtifactBenchmarkRequest
from sab.results import load_results, pretty_print_results, result_key, save_results
from sab.runner import parse_filter, run_benchmark_on_artifacts
from sab.runtimes.base import RuntimeFactory
from sab.runtimes.onnxruntime import ONNXRuntime
from sab.runtimes.openvino import OpenVINORuntime

ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT / "artifacts"
COCO_IMAGES = ROOT / "data" / "coco" / "val2017"
COCO_ANNOTATIONS = ROOT / "data" / "coco" / "annotations" / "instances_val2017.json"
DEFAULT_OUTPUT = ROOT / "results" / "mac_coco.json"


@dataclass(frozen=True)
class Model:
    family: str
    size: str  # n | s | m
    artifact: str  # file name in the SAB bucket
    processor: type[Processor]
    needs_class_remapping: bool  # YOLO gives 0-79 class ids; COCO uses 1-90

    @property
    def label(self) -> str:
        return f"{self.family}-{self.size.upper()}"


# The single source of truth for the comparison. plot.py reads the labels from here.
MODELS: tuple[Model, ...] = (
    Model("RF-DETR", "n", "rf-detr-nano.onnx", RFDETRProcessor, False),
    Model("RF-DETR", "s", "rf-detr-small.onnx", RFDETRProcessor, False),
    Model("RF-DETR", "m", "rf-detr-medium.onnx", RFDETRProcessor, False),
    Model("YOLO11", "n", "yolo11n_nms_conf_0.01.onnx", YOLOv11Processor, True),
    Model("YOLO11", "s", "yolo11s_nms_conf_0.01.onnx", YOLOv11Processor, True),
    Model("YOLO11", "m", "yolo11m_nms_conf_0.01.onnx", YOLOv11Processor, True),
    Model("YOLO26", "n", "yolo26n.onnx", YOLO26Processor, True),
    Model("YOLO26", "s", "yolo26s.onnx", YOLO26Processor, True),
    Model("YOLO26", "m", "yolo26m.onnx", YOLO26Processor, True),
)

# OpenVINO on Apple silicon runs fp16 natively. ONNX Runtime CPU runs the fp32 graph only.
RUNTIMES: dict[str, tuple[RuntimeFactory, tuple[str, ...]]] = {
    "onnxruntime": (ONNXRuntime, ("fp32",)),
    "openvino": (OpenVINORuntime, ("fp32", "fp16")),
}


def model_by_artifact() -> dict[str, Model]:
    return {model.artifact: model for model in MODELS}


def build_requests(
    families: set[str] | None,
    sizes: set[str] | None,
    runtimes: set[str] | None,
    precisions: set[str] | None,
    buffer_time: float,
) -> list[ArtifactBenchmarkRequest]:
    """One request per (model, runtime, precision) that passes the filters, cheapest models first."""
    requests: list[ArtifactBenchmarkRequest] = []
    for size in ("n", "s", "m"):
        if sizes is not None and size not in sizes:
            continue
        for model in MODELS:
            if model.size != size:
                continue
            if families is not None and model.family.lower() not in families:
                continue
            for runtime_name, (runtime, runtime_precisions) in RUNTIMES.items():
                if runtimes is not None and runtime_name not in runtimes:
                    continue
                for precision in runtime_precisions:
                    if precisions is not None and precision not in precisions:
                        continue
                    requests.append(
                        ArtifactBenchmarkRequest(
                            artifact_path=model.artifact,
                            runtime=runtime,
                            processor=model.processor,
                            device="cpu",
                            precision=precision,
                            buffer_time=buffer_time,
                            needs_class_remapping=model.needs_class_remapping,
                        )
                    )
    return requests


def _lower(value: str | Iterable[str] | None) -> set[str] | None:
    names = parse_filter(value)
    return {name.lower() for name in names} if names else None


def _drop_row(output_path: Path, request: ArtifactBenchmarkRequest) -> None:
    rows = load_results(str(output_path))
    kept = [row for row in rows if result_key(row) != request.key()]
    save_results(str(output_path), kept)


def _battery_exit(what: str) -> SystemExit:
    return SystemExit(
        f"The Mac is on battery {what}. Plug in the power adapter and run the same command again; "
        "SAB keeps the finished rows. Pass --allow_battery to measure on battery anyway."
    )


def main(
    families: str | None = None,
    sizes: str | None = None,
    runtimes: str | None = None,
    precisions: str | None = None,
    buffer_time: float = 0.05,
    max_images: int | None = None,
    output: str = str(DEFAULT_OUTPUT),
    rerun: bool = False,
    allow_battery: bool = False,
) -> None:
    """Run the comparison. Every filter takes a comma-separated list; leave it out to run all.

    Args:
        families: rf-detr, yolo11, yolo26
        sizes: n, s, m
        runtimes: onnxruntime, openvino
        precisions: fp32, fp16
        buffer_time: seconds to wait after each image, to keep the chip cool
        max_images: score only the first N images (a smoke test; the table marks it with *)
        output: results JSON; finished rows stay, so a stopped run continues where it stopped
        rerun: measure rows again that the output file already holds
        allow_battery: measure on battery too (by default the run stops, and a row that
            runs on battery at any time is dropped, because Low Power Mode slows the CPU)
    """
    for path in (COCO_IMAGES, COCO_ANNOTATIONS):
        if not path.exists():
            raise SystemExit(f"Missing {path}. Download COCO val2017 first (see README.md).")

    requests = build_requests(_lower(families), _lower(sizes), _lower(runtimes), _lower(precisions), buffer_time)
    if not requests:
        raise SystemExit("No row passes these filters.")

    output_path = Path(output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    # SAB downloads each artifact into the working directory, by its bucket name.
    os.chdir(ARTIFACTS_DIR)

    print(f"{len(requests)} rows -> {output_path}")
    results: list[dict] = []
    # One row at a time, so the power source is checked before and after every row.
    for request in requests:
        if max_images is not None:
            request = dataclasses.replace(request, max_images=max_images)
        if not allow_battery and not on_ac_power():
            raise _battery_exit("before the next row")
        stored = {result_key(row) for row in load_results(str(output_path))}
        measured_now = rerun or request.key() not in stored
        # The watcher polls every 5 s, so a row that spends any part of its run on battery is caught.
        watcher = PowerWatcher(read=on_ac_power)
        with watcher if not allow_battery else nullcontext():
            rows = run_benchmark_on_artifacts(
                [request],
                str(COCO_IMAGES),
                str(COCO_ANNOTATIONS),
                output_file=str(output_path),
                rerun=rerun,
            )
        if measured_now and watcher.saw_battery:
            _drop_row(output_path, request)
            print(f"Dropped {request.artifact_path} ({request.runtime_name}, {request.precision}): part of it ran on battery.")
            raise _battery_exit("during a row")
        results.extend(rows)
    pretty_print_results(results)


if __name__ == "__main__":
    fire.Fire(main)
