"""The power watcher, the interleaved latency pass and the merge in report.py."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

import compare
import latency
import report
from power import PowerWatcher
from sab.results import load_results, save_results


@pytest.fixture(autouse=True)
def keep_cwd() -> Iterator[None]:
    cwd = os.getcwd()
    yield
    os.chdir(cwd)


def _full_row(artifact: str, runtime: str, precision: str, median: float, ap: float = 0.4) -> dict:
    request = next(
        r for r in compare.build_requests(None, None, None, None, 0.05)
        if (r.artifact_path, r.runtime_name, r.precision) == (artifact, runtime, precision)
    )
    stats = {"mean": median, "median": median, "min": median, "max": median, "std": 0.0, "p90": median, "p95": median, "p99": median, "count": 5000}
    return {"artifact_request": request.dump(), "host": {"cpu": "Apple M5"}, "accuracy_stats": [ap] * 12, "latency_stats": stats, "throttled": False}


def test_watcher_catches_battery_in_the_middle_of_a_block():
    readings = iter([True, False] + [True] * 100)
    with PowerWatcher(interval_s=0.01, read=lambda: next(readings)) as watcher:
        time.sleep(0.1)
    assert watcher.saw_battery


def test_watcher_stays_clear_on_ac():
    with PowerWatcher(interval_s=0.01, read=lambda: True) as watcher:
        time.sleep(0.05)
    assert not watcher.saw_battery


def test_latency_stats_reports_the_median_and_count():
    stats = latency.latency_stats([1.0, 2.0, 3.0, 100.0])
    assert stats["median"] == 2.5 and stats["count"] == 4 and stats["max"] == 100.0


def test_requests_for_full_rows_skips_partial_rows(tmp_path: Path):
    results = tmp_path / "coco.json"
    partial = _full_row("yolo26s.onnx", "onnxruntime", "fp32", 30.0)
    partial["artifact_request"]["max_images"] = 50
    save_results(str(results), [_full_row("yolo26n.onnx", "openvino", "fp16", 18.0), partial])
    requests = latency.requests_for_full_rows(results, 0.05)
    assert [(r.artifact_path, r.runtime_name, r.precision) for r in requests] == [("yolo26n.onnx", "openvino", "fp16")]


@pytest.mark.skipif(not (compare.ARTIFACTS_DIR / "yolo26n.onnx").exists(), reason="needs artifacts/yolo26n.onnx")
def test_interleaved_pass_times_every_row_on_the_same_images(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    results, output = tmp_path / "coco.json", tmp_path / "latency.json"
    save_results(str(results), [_full_row("yolo26n.onnx", "onnxruntime", "fp32", 30.0), _full_row("yolo26n.onnx", "openvino", "fp16", 18.0)])
    monkeypatch.setattr(latency, "on_ac_power", lambda: True)
    latency.main(images=4, chunk=2, buffer_time=0.0, results=str(results), output=str(output))
    rows = load_results(str(output))
    assert len(rows) == 2
    for row in rows:
        assert row["latency_stats"]["count"] == 4
        assert len(row["round_medians"]) == 2
        assert row["on_battery"] is False


def test_interleaved_pass_refuses_to_start_on_battery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    results, output = tmp_path / "coco.json", tmp_path / "latency.json"
    save_results(str(results), [_full_row("yolo26n.onnx", "openvino", "fp16", 18.0)])
    monkeypatch.setattr(latency, "on_ac_power", lambda: False)
    with pytest.raises(SystemExit, match="on battery"):
        latency.main(images=4, chunk=2, results=str(results), output=str(output))
    assert not output.exists()


def test_report_takes_latency_from_the_interleaved_pass_and_accuracy_from_the_full_run(tmp_path: Path):
    results, timed = tmp_path / "coco.json", tmp_path / "latency.json"
    save_results(str(results), [_full_row("yolo26n.onnx", "onnxruntime", "fp32", 35.0, ap=0.403), _full_row("rf-detr-nano.onnx", "onnxruntime", "fp32", 47.0)])
    interleaved = _full_row("yolo26n.onnx", "onnxruntime", "fp32", 16.0)
    interleaved.update(round_medians=[15.5, 16.8], on_battery=False)
    timed.write_text(json.dumps([interleaved]))

    rows = {row.label: row for row in report.load_rows(results, allow_partial=False, latency_path=timed)}
    assert rows["YOLO26-N"].latency_median == 16.0 and rows["YOLO26-N"].latency_source == "interleaved"
    assert rows["YOLO26-N"].ap == pytest.approx(40.3)
    assert (rows["YOLO26-N"].round_min, rows["YOLO26-N"].round_max) == (15.5, 16.8)
    assert rows["RF-DETR-N"].latency_median == 47.0 and rows["RF-DETR-N"].latency_source == "full run"


def test_report_ignores_interleaved_rows_measured_on_battery(tmp_path: Path):
    results, timed = tmp_path / "coco.json", tmp_path / "latency.json"
    save_results(str(results), [_full_row("yolo26n.onnx", "onnxruntime", "fp32", 35.0)])
    interleaved = _full_row("yolo26n.onnx", "onnxruntime", "fp32", 90.0)
    interleaved.update(round_medians=[90.0], on_battery=True)
    timed.write_text(json.dumps([interleaved]))
    [row] = report.load_rows(results, allow_partial=False, latency_path=timed)
    assert row.latency_median == 35.0 and row.latency_source == "full run"


@pytest.mark.parametrize(
    ("low", "high", "expected"),
    [
        (0.0, 159.59, [0, 50, 100, 150, 200]),  # the last tick used to stop at 150, left of the data
        (0.0, 125.54, [0, 50, 100, 150]),
        (0.0, 150.0, [0, 50, 100, 150]),
        (36.4, 54.8, [35, 40, 45, 50, 55]),
        (0.0, 0.3, [0.0, 0.1, 0.2, 0.3]),
    ],
)
def test_axis_ticks_cover_the_data(low: float, high: float, expected: list[float]):
    ticks = report.nice_ticks(low, high)
    assert ticks == pytest.approx(expected)
    assert ticks[0] <= low and ticks[-1] >= high


def test_summary_table_never_breaks_a_model_name(tmp_path: Path):
    results = tmp_path / "coco.json"
    save_results(str(results), [_full_row("rf-detr-nano.onnx", "onnxruntime", "fp32", 47.0)])
    report.write_markdown(report.load_rows(results, allow_partial=False), tmp_path / "summary.md")
    table = (tmp_path / "summary.md").read_text()
    assert "<td nowrap>RF-DETR-N</td><td nowrap>ONNX Runtime</td>" in table
    assert "\n\n" not in table  # a blank line would end the HTML block and break the table on GitHub
