"""The request list and the power guard of compare.py. The guard tests run yolo26n on 2 COCO images."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

import compare
from sab.results import load_results

SMALL_RUN = dict(families="yolo26", sizes="n", runtimes="onnxruntime", max_images=2, buffer_time=0.0)
needs_data = pytest.mark.skipif(
    not (compare.COCO_ANNOTATIONS.exists() and (compare.ARTIFACTS_DIR / "yolo26n.onnx").exists()),
    reason="needs COCO val2017 and artifacts/yolo26n.onnx",
)


@pytest.fixture(autouse=True)
def keep_cwd() -> Iterator[None]:
    cwd = os.getcwd()
    yield
    os.chdir(cwd)


def power(*states: bool):
    """A fake on_ac_power that gives these states in order, then repeats the last one."""
    queue = list(states)

    def fake() -> bool:
        return queue.pop(0) if len(queue) > 1 else queue[0]

    return fake


def test_build_requests_covers_every_model_runtime_and_precision():
    requests = compare.build_requests(None, None, None, None, 0.05)
    assert len(requests) == len(compare.MODELS) * 3  # onnxruntime fp32, openvino fp32, openvino fp16
    assert {r.device for r in requests} == {"cpu"}


def test_build_requests_filters():
    requests = compare.build_requests({"yolo26"}, {"n"}, {"openvino"}, {"fp16"}, 0.0)
    assert [(r.artifact_path, r.runtime_name, r.precision) for r in requests] == [("yolo26n.onnx", "openvino", "fp16")]


def test_yolo_rows_remap_classes_and_rfdetr_rows_do_not():
    for request in compare.build_requests(None, None, {"onnxruntime"}, None, 0.0):
        assert request.needs_class_remapping == (not request.artifact_path.startswith("rf-detr"))


def test_on_battery_stops_before_any_row(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    output = tmp_path / "out.json"
    monkeypatch.setattr(compare, "on_ac_power", power(False))
    with pytest.raises(SystemExit, match="on battery before the next row"):
        compare.main(**SMALL_RUN, output=str(output))
    assert load_results(str(output)) == []


@needs_data
def test_row_that_ends_on_battery_is_dropped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    output = tmp_path / "out.json"
    monkeypatch.setattr(compare, "on_ac_power", power(True, False))
    with pytest.raises(SystemExit, match="during a row"):
        compare.main(**SMALL_RUN, output=str(output))
    assert load_results(str(output)) == []


@needs_data
def test_stored_row_survives_a_battery_check_when_it_is_not_measured_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    output = tmp_path / "out.json"
    monkeypatch.setattr(compare, "on_ac_power", power(True))
    compare.main(**SMALL_RUN, output=str(output))
    assert len(load_results(str(output))) == 1

    monkeypatch.setattr(compare, "on_ac_power", power(True, False))
    compare.main(**SMALL_RUN, output=str(output))  # the row is kept, not measured, so nothing is dropped
    assert len(load_results(str(output))) == 1


def test_on_ac_power_reads_pmset_on_this_mac():
    assert isinstance(compare.on_ac_power(), bool)
