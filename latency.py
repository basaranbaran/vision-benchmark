"""Interleaved latency pass for the rows of the full COCO run.

Every row is loaded once. In each round every row times the same chunk of COCO images with
SAB's own timed loop, and the row order rotates each round. Background load then falls on
every model alike, instead of on whichever row runs at that moment. Accuracy stays from the
full COCO run: it does not depend on load. report.py takes latency from this file when it exists.

    caffeinate -i uv run --project sab python latency.py --images=1000
"""

from __future__ import annotations

import os

os.environ.setdefault("TQDM_DISABLE", "1")  # SAB's loop opens a progress bar per chunk

import time
from dataclasses import dataclass, field
from pathlib import Path

import fire
import numpy as np

from compare import ARTIFACTS_DIR, COCO_IMAGES, DEFAULT_OUTPUT, ROOT, build_requests
from power import PowerWatcher, on_ac_power
from sab.artifacts import ensure_artifact
from sab.evaluation import run_timed_pass
from sab.hosts import host_info, select_monitor
from sab.processors import Pipeline
from sab.request import ArtifactBenchmarkRequest
from sab.results import load_results, save_results
from sab.runtimes.base import runtime_class

DEFAULT_LATENCY_OUTPUT = ROOT / "results" / "mac_latency.json"
WARMUP_IMAGES = 2  # untimed images before each chunk, so a cold cache after another model is not timed


@dataclass
class Slot:
    request: ArtifactBenchmarkRequest
    pipeline: Pipeline
    timings: list[float] = field(default_factory=list)
    round_medians: list[float] = field(default_factory=list)


def row_identity(request: dict) -> tuple[str, str, str, str]:
    return (request["artifact_path"], request["runtime"], request["device"], request["precision"])


def requests_for_full_rows(results_path: Path, buffer_time: float) -> list[ArtifactBenchmarkRequest]:
    """The requests behind the full-COCO rows of the results file, in the order of compare.py."""
    full_rows = {
        row_identity(row["artifact_request"])
        for row in load_results(str(results_path))
        if row["artifact_request"]["max_images"] is None and not row["artifact_request"]["unsupported"]
    }
    return [
        request
        for request in build_requests(None, None, None, None, buffer_time)
        if (request.artifact_path, request.runtime_name, request.device, request.precision) in full_rows
    ]


def load_slot(request: ArtifactBenchmarkRequest) -> Slot:
    artifact_path = ensure_artifact(request.artifact_path)
    runtime = request.runtime(artifact_path, request.device, request.precision)
    processor = request.processor(runtime.input_spec, normalize=not request.normalized_in_graph)
    return Slot(request, Pipeline(runtime, processor, request.output_names))


def latency_stats(timings: list[float]) -> dict[str, float]:
    values = np.asarray(timings)
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "min": float(values.min()),
        "max": float(values.max()),
        "std": float(values.std()),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "count": int(values.size),
    }


def main(
    images: int = 1000,
    chunk: int = 50,
    buffer_time: float = 0.05,
    results: str = str(DEFAULT_OUTPUT),
    output: str = str(DEFAULT_LATENCY_OUTPUT),
    allow_battery: bool = False,
) -> None:
    """Time every full-COCO row on the first `images` COCO images, `chunk` images per row per round.

    Args:
        images: images per row (the same images for every row)
        chunk: images per row in one round; the row order rotates after each round
        buffer_time: seconds to wait after each image, as in the full run
        results: the full-COCO results whose rows are timed again
        output: where the latency rows go
        allow_battery: time on battery too (by default any battery reading stops the pass)
    """
    results_path = Path(results).resolve()
    output_path = Path(output).resolve()
    requests = requests_for_full_rows(results_path, buffer_time)
    if not requests:
        raise SystemExit(f"No full-COCO rows in {results_path}. Run compare.py first.")
    if not allow_battery and not on_ac_power():
        raise SystemExit("The Mac is on battery. Plug in the power adapter and run the same command again.")

    paths = [str(path) for path in sorted(COCO_IMAGES.glob("*.jpg"))[:images]]
    chunks = [paths[start : start + chunk] for start in range(0, len(paths), chunk)]

    os.chdir(ARTIFACTS_DIR)
    print(f"Loading {len(requests)} rows...")
    slots = [load_slot(request) for request in requests]
    monitor = select_monitor(runtime_class(requests[0].runtime), "cpu")  # the thermal state is system-wide

    started = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"{len(slots)} rows x {len(paths)} images, {len(chunks)} rounds of {chunk}")
    with monitor, PowerWatcher(read=on_ac_power) as watcher:
        for round_index, chunk_paths in enumerate(chunks):
            shift = round_index % len(slots)
            round_started = time.monotonic()
            for slot in slots[shift:] + slots[:shift]:
                run_timed_pass(slot.pipeline, chunk_paths[:WARMUP_IMAGES])  # untimed: the next pass resets the profiler
                run_timed_pass(slot.pipeline, chunk_paths, buffer_time=buffer_time)
                timings = list(slot.pipeline.profiler.timings)
                slot.timings.extend(timings)
                slot.round_medians.append(float(np.median(timings)))
            if watcher.saw_battery and not allow_battery:
                raise SystemExit("The Mac ran on battery during the pass. Nothing was saved. Plug in and run again.")
            print(f"round {round_index + 1}/{len(chunks)} in {time.monotonic() - round_started:.0f} s")

    throttled = monitor.did_throttle()
    rows = [
        {
            "artifact_request": slot.request.dump(),
            "host": host_info(runtime_class(slot.request.runtime), slot.request.device),
            "latency_stats": latency_stats(slot.timings),
            "round_medians": slot.round_medians,
            "method": {"images": len(paths), "chunk": chunk, "rounds": len(chunks), "warmup_images": WARMUP_IMAGES, "interleaved": True},
            "throttled": throttled,
            "on_battery": watcher.saw_battery,
            "started": started,
            "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        for slot in slots
    ]
    save_results(str(output_path), rows)

    print(f"\nThrottled: {throttled}. On battery: {watcher.saw_battery}. -> {output_path}")
    print(f"{'Artifact':30} {'Runtime':12} {'Prec':5} {'Median':>8} {'p90':>8} {'Round medians min-max':>24}")
    for slot in slots:
        stats = latency_stats(slot.timings)
        r = slot.request
        print(
            f"{r.artifact_path:30} {r.runtime_name:12} {r.precision:5} {stats['median']:8.2f} {stats['p90']:8.2f} "
            f"{min(slot.round_medians):11.2f} - {max(slot.round_medians):.2f}"
        )


if __name__ == "__main__":
    fire.Fire(main)
