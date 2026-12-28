"""Turn the SAB results JSON into an HTML report (latency vs COCO AP) and a Markdown table.

    uv run --project sab python report.py
    uv run --project sab python report.py --results=results/smoke.json --allow_partial

Accuracy comes from the full COCO run. Latency comes from latency.py's interleaved pass
(results/mac_latency.json) when that file holds the row, else from the full run.
"""

from __future__ import annotations

import html
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import fire

from compare import DEFAULT_OUTPUT, ROOT, model_by_artifact

# Fixed categorical slots 1-3 of the reference palette. They validate all-pairs in both modes.
FAMILY_ORDER: tuple[str, ...] = ("RF-DETR", "YOLO11", "YOLO26")
PANEL_ORDER: tuple[tuple[str, str], ...] = (("onnxruntime", "fp32"), ("openvino", "fp32"), ("openvino", "fp16"))
RUNTIME_LABELS = {"onnxruntime": "ONNX Runtime", "openvino": "OpenVINO"}
DEFAULT_LATENCY = ROOT / "results" / "mac_latency.json"


@dataclass(frozen=True)
class Row:
    label: str
    family: str
    size: str
    runtime: str
    precision: str
    ap: float  # COCO AP50:95, in percent
    ap50: float
    ap75: float
    ap_small: float
    ap_medium: float
    ap_large: float
    latency_median: float  # ms, graph call only
    latency_p90: float
    latency_p99: float
    latency_images: int  # images behind the latency numbers
    latency_source: str  # "interleaved" (latency.py) or "full run" (compare.py)
    round_min: float | None  # spread of the per-round medians, interleaved pass only
    round_max: float | None
    images: int  # COCO images behind the accuracy numbers
    throttled: bool | None
    host: str


def load_latency(latency_path: Path | None) -> dict[tuple[str, str, str, str], dict]:
    if latency_path is None or not latency_path.exists():
        return {}
    rows = json.loads(latency_path.read_text())
    return {
        (r["artifact_request"]["artifact_path"], r["artifact_request"]["runtime"], r["artifact_request"]["device"], r["artifact_request"]["precision"]): r
        for r in rows
        if not r.get("on_battery")
    }


def load_rows(results_path: Path, allow_partial: bool, latency_path: Path | None = None) -> list[Row]:
    models = model_by_artifact()
    interleaved = load_latency(latency_path)
    rows: list[Row] = []
    for result in json.loads(results_path.read_text()):
        request = result["artifact_request"]
        if request["unsupported"] or result["accuracy_stats"] is None:
            continue
        if request["max_images"] is not None and not allow_partial:
            continue
        model = models.get(request["artifact_path"])
        if model is None:
            continue
        stats = [value * 100.0 for value in result["accuracy_stats"]]
        latency = result["latency_stats"]
        timed = interleaved.get((request["artifact_path"], request["runtime"], request["device"], request["precision"]))
        if timed is not None:
            latency_values, source = timed["latency_stats"], "interleaved"
            round_min, round_max = min(timed["round_medians"]), max(timed["round_medians"])
            throttled = result.get("throttled") or timed.get("throttled")
        else:
            latency_values, source, round_min, round_max = latency, "full run", None, None
            throttled = result.get("throttled")
        host = result.get("host") or {}
        rows.append(
            Row(
                label=model.label,
                family=model.family,
                size=model.size.upper(),
                runtime=request["runtime"],
                precision=request["precision"],
                ap=stats[0],
                ap50=stats[1],
                ap75=stats[2],
                ap_small=stats[3],
                ap_medium=stats[4],
                ap_large=stats[5],
                latency_median=float(latency_values["median"]),
                latency_p90=float(latency_values["p90"]),
                latency_p99=float(latency_values["p99"]),
                latency_images=int(latency_values["count"]),
                latency_source=source,
                round_min=round_min,
                round_max=round_max,
                images=int(latency["count"]),
                throttled=throttled,
                host=" · ".join(str(part) for part in (host.get("cpu"), host.get("os"), host.get("runtime_version")) if part),
            )
        )
    order = {name: index for index, name in enumerate(FAMILY_ORDER)}
    return sorted(rows, key=lambda row: (row.runtime, row.precision, order.get(row.family, 99), "NSM".find(row.size)))


def nice_ticks(low: float, high: float, count: int = 5) -> list[float]:
    """Round tick values (1, 2, 5 x 10^k steps) that cover [low, high]."""
    span = max(high - low, 1e-9)
    raw_step = span / count
    magnitude = 10 ** math.floor(math.log10(raw_step))
    step = next(factor * magnitude for factor in (1, 2, 5, 10) if factor * magnitude >= raw_step)
    first = math.floor(low / step + 1e-9)
    last = math.ceil(high / step - 1e-9)
    return [round(index * step, 10) for index in range(first, last + 1)]


def _throttled_text(value: bool | None) -> str:
    return "unknown" if value is None else ("yes" if value else "no")


def _spread_text(row: Row) -> str:
    return "—" if row.round_min is None else f"{row.round_min:.1f}–{row.round_max:.1f}"


def write_markdown(rows: list[Row], path: Path) -> None:
    """Write the table as HTML inside Markdown: a Markdown table lets GitHub break "RF-DETR-N" at the hyphen."""
    text_columns = ("Model", "Runtime", "Precision")
    number_columns = ("COCO AP50:95", "AP50", "AP_small", "Median latency (ms)", "p90 (ms)", "Round medians (ms)")
    header = "".join(f'<th align="left">{name}</th>' for name in text_columns)
    header += "".join(f'<th align="right">{name}</th>' for name in number_columns)
    lines = ["<table>", f'<thead><tr>{header}<th align="left">Throttled</th></tr></thead>', "<tbody>"]
    for row in sorted(rows, key=lambda r: (r.runtime, r.precision, r.latency_median)):
        texts = (row.label, RUNTIME_LABELS.get(row.runtime, row.runtime), row.precision)
        numbers = (f"{row.ap:.1f}", f"{row.ap50:.1f}", f"{row.ap_small:.1f}", f"{row.latency_median:.2f}", f"{row.latency_p90:.2f}", _spread_text(row))
        cells = "".join(f"<td nowrap>{html.escape(value)}</td>" for value in texts)
        cells += "".join(f'<td nowrap align="right">{value}</td>' for value in numbers)
        lines.append(f"<tr>{cells}<td nowrap>{_throttled_text(row.throttled)}</td></tr>")
    path.write_text("\n".join([*lines, "</tbody>", "</table>"]) + "\n")


def write_html(rows: list[Row], path: Path) -> None:
    panels = [(runtime, precision) for runtime, precision in PANEL_ORDER if any(r.runtime == runtime and r.precision == precision for r in rows)]
    families = [family for family in FAMILY_ORDER if any(r.family == family for r in rows)]
    x_ticks = nice_ticks(0.0, max(r.latency_median for r in rows))
    y_ticks = nice_ticks(min(r.ap for r in rows) - 2.0, max(r.ap for r in rows))
    images = sorted({r.images for r in rows})
    hosts = sorted({r.host.split(" · ")[0] for r in rows if r.host})
    interleaved = sorted({r.latency_images for r in rows if r.latency_source == "interleaved"})
    latency_text = (
        f"median latency from an interleaved pass over {', '.join(str(n) for n in interleaved)} images per model"
        if interleaved and all(r.latency_source == "interleaved" for r in rows)
        else "median latency of the graph call"
    )
    payload = {
        "rows": [asdict(row) for row in rows],
        "panels": [{"runtime": runtime, "precision": precision, "title": f"{RUNTIME_LABELS.get(runtime, runtime)} · {precision}"} for runtime, precision in panels],
        "families": families,
        "xTicks": x_ticks,
        "yTicks": y_ticks,
    }
    subtitle = (
        f"Accuracy: COCO val2017, {', '.join(str(n) for n in images)} images · {latency_text} "
        f"(graph call only, batch 1) · CPU{(' · ' + ', '.join(hosts)) if hosts else ''}"
    )
    document = TEMPLATE.replace("__SUBTITLE__", html.escape(subtitle)).replace("__DATA__", json.dumps(payload).replace("</", "<\\/"))
    path.write_text(document)


TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RF-DETR vs YOLO11 vs YOLO26 on Apple silicon CPU</title>
<style>
  .viz-root {
    color-scheme: light;
    --page: #f9f9f9; --surface-1: #ffffff; --text-primary: #191919; --text-secondary: #666666;
    --grid: #e7e7e7; --axis: #c2c2c2; --border: rgba(11,11,11,0.10);
    --series-1: #257de0; --series-2: #f47230; --series-3: #00b894;
  }
  @media (prefers-color-scheme: dark) {
    :root:where(:not([data-theme="light"])) .viz-root {
      color-scheme: dark;
      --page: #0b0b0b; --surface-1: #191919; --text-primary: #efefef; --text-secondary: #9c9c9c;
      --grid: #303030; --axis: #474747; --border: rgba(255,255,255,0.10);
      --series-1: #338ced; --series-2: #e76624; --series-3: #00a888;
    }
  }
  :root[data-theme="dark"] .viz-root {
    color-scheme: dark;
    --page: #0b0b0b; --surface-1: #191919; --text-primary: #efefef; --text-secondary: #9c9c9c;
    --grid: #303030; --axis: #474747; --border: rgba(255,255,255,0.10);
    --series-1: #338ced; --series-2: #e76624; --series-3: #00a888;
  }
  * { box-sizing: border-box; }
  body { margin: 0; }
  .viz-root { background: var(--page); color: var(--text-primary); font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; min-height: 100vh; padding: 32px 24px 48px; }
  .wrap { max-width: 1240px; margin: 0 auto; }
  h1 { font-size: 22px; font-weight: 600; margin: 0 0 4px; letter-spacing: -0.01em; }
  .subtitle { color: var(--text-secondary); margin: 0 0 16px; }
  .legend { display: flex; gap: 20px; flex-wrap: wrap; margin: 0 0 16px; color: var(--text-secondary); }
  .legend span { display: inline-flex; align-items: center; gap: 8px; }
  .legend i { width: 16px; height: 2px; border-radius: 1px; position: relative; display: inline-block; }
  .legend i::after { content: ""; position: absolute; left: 4px; top: -4px; width: 8px; height: 8px; border-radius: 50%; background: inherit; }
  .panels { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 520px), 1fr)); gap: 16px; }
  .panel { background: var(--surface-1); border: 1px solid var(--border); border-radius: 12px; padding: 16px 16px 8px; }
  .panel h2 { font-size: 14px; font-weight: 600; margin: 0 0 8px; }
  svg { display: block; width: 100%; height: auto; overflow: visible; }
  .tick { fill: var(--text-secondary); font-size: 11px; font-variant-numeric: tabular-nums; }
  .axis-title { fill: var(--text-secondary); font-size: 11px; }
  .end-label { fill: var(--text-primary); font-size: 11px; font-weight: 600; }
  .size-label { fill: var(--text-secondary); font-size: 10px; }
  .hit { fill: transparent; cursor: pointer; }
  .tooltip { position: fixed; pointer-events: none; background: var(--surface-1); color: var(--text-primary); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; font-size: 12px; box-shadow: 0 4px 16px rgba(0,0,0,0.12); opacity: 0; transition: opacity 120ms; white-space: nowrap; z-index: 10; }
  .tooltip b { font-weight: 600; }
  .tooltip .k { color: var(--text-secondary); }
  .tooltip i { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; vertical-align: 0; }
  h3 { font-size: 15px; font-weight: 600; margin: 32px 0 8px; }
  table { width: 100%; border-collapse: collapse; background: var(--surface-1); border: 1px solid var(--border); border-radius: 12px; overflow: hidden; font-size: 13px; }
  th, td { padding: 8px 12px; text-align: right; border-bottom: 1px solid var(--grid); font-variant-numeric: tabular-nums; }
  th { color: var(--text-secondary); font-weight: 500; }
  th:nth-child(-n+3), td:nth-child(-n+3) { text-align: left; }
  tr:last-child td { border-bottom: 0; }
  td:first-child { white-space: nowrap; }
  td .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 8px; }
  .note { color: var(--text-secondary); font-size: 12px; margin-top: 12px; }
</style>
</head>
<body>
<div class="viz-root">
<div class="wrap">
  <h1>RF-DETR vs YOLO11 vs YOLO26 on Apple silicon CPU</h1>
  <p class="subtitle">__SUBTITLE__</p>
  <div class="legend" id="legend"></div>
  <div class="panels" id="panels"></div>
  <h3>All rows</h3>
  <table id="table"></table>
  <p class="note">Up and to the left is better: higher accuracy at lower latency. Measured with Roboflow's Single Artifact Benchmarking (SAB); the same ONNX file, runtime and precision give both the accuracy and the latency of a row. In the interleaved pass every model times the same images in the same rounds, so background load falls on all models alike; "round medians" shows how much the median moved between rounds.</p>
</div>
<div class="tooltip" id="tooltip"></div>
</div>
<script>
const DATA = __DATA__;
const NS = "http://www.w3.org/2000/svg";
const color = family => `var(--series-${DATA.families.indexOf(family) + 1})`;
const W = 560, H = 360, M = { top: 16, right: 84, bottom: 44, left: 48 };
const xMax = DATA.xTicks[DATA.xTicks.length - 1], yMin = DATA.yTicks[0], yMax = DATA.yTicks[DATA.yTicks.length - 1];
const sx = v => M.left + (v / xMax) * (W - M.left - M.right);
const sy = v => H - M.bottom - ((v - yMin) / (yMax - yMin)) * (H - M.top - M.bottom);
const el = (name, attrs, parent) => { const node = document.createElementNS(NS, name); for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v); parent && parent.appendChild(node); return node; };
const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const runtimeName = r => ({ onnxruntime: "ONNX Runtime", openvino: "OpenVINO" }[r] || r);
const throttled = t => t === null ? "unknown" : (t ? "yes" : "no");

document.getElementById("legend").innerHTML = DATA.families.map(f => `<span><i style="background:${color(f)}"></i>${esc(f)}</span>`).join("");

const tip = document.getElementById("tooltip");
function showTip(row, event) {
  tip.innerHTML = `<b><i style="background:${color(row.family)}"></i>${esc(row.label)}</b> · ${esc(runtimeName(row.runtime))} ${esc(row.precision)}<br>`
    + `<span class="k">COCO AP50:95</span> ${row.ap.toFixed(1)} &nbsp; <span class="k">AP50</span> ${row.ap50.toFixed(1)}<br>`
    + `<span class="k">Median</span> ${row.latency_median.toFixed(2)} ms &nbsp; <span class="k">p90</span> ${row.latency_p90.toFixed(2)} ms<br>`
    + (row.round_min === null ? "" : `<span class="k">Round medians</span> ${row.round_min.toFixed(1)}–${row.round_max.toFixed(1)} ms<br>`)
    + `<span class="k">Throttled</span> ${throttled(row.throttled)}`;
  tip.style.opacity = 1;
  moveTip(event);
}
function moveTip(event) {
  const pad = 14, rect = tip.getBoundingClientRect();
  let x = event.clientX + pad, y = event.clientY + pad;
  if (x + rect.width > innerWidth - 8) x = event.clientX - rect.width - pad;
  if (y + rect.height > innerHeight - 8) y = event.clientY - rect.height - pad;
  tip.style.left = x + "px"; tip.style.top = y + "px";
}
const hideTip = () => { tip.style.opacity = 0; };

const panels = document.getElementById("panels");
for (const panel of DATA.panels) {
  const box = document.createElement("div");
  box.className = "panel";
  box.innerHTML = `<h2>${esc(panel.title)}</h2>`;
  panels.appendChild(box);
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${panel.title}: COCO AP against median latency` }, box);

  for (const t of DATA.yTicks) {
    el("line", { x1: M.left, x2: W - M.right, y1: sy(t), y2: sy(t), stroke: "var(--grid)", "stroke-width": 1 }, svg);
    el("text", { x: M.left - 8, y: sy(t) + 4, "text-anchor": "end", class: "tick" }, svg).textContent = t;
  }
  el("line", { x1: M.left, x2: W - M.right, y1: H - M.bottom, y2: H - M.bottom, stroke: "var(--axis)", "stroke-width": 1 }, svg);
  for (const t of DATA.xTicks) {
    el("text", { x: sx(t), y: H - M.bottom + 16, "text-anchor": "middle", class: "tick" }, svg).textContent = t;
  }
  el("text", { x: (M.left + W - M.right) / 2, y: H - 6, "text-anchor": "middle", class: "axis-title" }, svg).textContent = "Median latency (ms)";
  el("text", { x: -(M.top + (H - M.top - M.bottom) / 2), y: 12, transform: "rotate(-90)", "text-anchor": "middle", class: "axis-title" }, svg).textContent = "COCO AP50:95";

  const rows = DATA.rows.filter(r => r.runtime === panel.runtime && r.precision === panel.precision);
  const seriesList = DATA.families
    .map(family => rows.filter(r => r.family === family).sort((a, b) => "NSM".indexOf(a.size) - "NSM".indexOf(b.size)))
    .filter(series => series.length);

  // Marks first: lines, then dots with a 2px surface ring.
  for (const series of seriesList) {
    el("polyline", { points: series.map(r => `${sx(r.latency_median)},${sy(r.ap)}`).join(" "), fill: "none", stroke: color(series[0].family), "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
  }
  const obstacles = [];
  for (const series of seriesList) {
    for (const r of series) {
      const cx = sx(r.latency_median), cy = sy(r.ap);
      el("circle", { cx, cy, r: 5, fill: color(r.family), stroke: "var(--surface-1)", "stroke-width": 2 }, svg);
      obstacles.push({ x0: cx - 7, x1: cx + 7, y0: cy - 7, y1: cy + 7 });
    }
  }

  // Labels: try each candidate spot in order and take the first that hits no dot and no earlier label.
  const boxOf = (text, size, x, y, anchor) => {
    const w = text.length * size * 0.62, left = anchor === "start" ? x : anchor === "end" ? x - w : x - w / 2;
    return { x0: left - 2, x1: left + w + 2, y0: y - size, y1: y + 3 };
  };
  const hits = (a, b) => a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1;
  const placeLabel = (text, size, cls, spots) => {
    const free = spots.find(([x, y, anchor]) => { const b = boxOf(text, size, x, y, anchor); return !obstacles.some(o => hits(o, b)); }) || spots[0];
    const [x, y, anchor] = free;
    obstacles.push(boxOf(text, size, x, y, anchor));
    el("text", { x, y, "text-anchor": anchor, class: cls }, svg).textContent = text;
  };
  for (const series of seriesList) {
    const last = series[series.length - 1], x = sx(last.latency_median), y = sy(last.ap);
    placeLabel(last.family, 11, "end-label", [[x + 10, y + 4, "start"], [x + 10, y - 8, "start"], [x + 10, y + 16, "start"], [x, y - 12, "middle"], [x, y + 20, "middle"], [x - 10, y + 4, "end"]]);
  }
  for (const series of seriesList) {
    for (const r of series) {
      const x = sx(r.latency_median), y = sy(r.ap);
      placeLabel(r.size, 10, "size-label", [[x, y - 10, "middle"], [x, y + 18, "middle"], [x - 9, y + 4, "end"], [x + 9, y + 4, "start"]]);
    }
  }
  for (const r of rows) {
    const hit = el("circle", { cx: sx(r.latency_median), cy: sy(r.ap), r: 12, class: "hit", tabindex: 0, "aria-label": `${r.label}: AP ${r.ap.toFixed(1)}, ${r.latency_median.toFixed(2)} ms` }, svg);
    hit.addEventListener("mouseenter", e => showTip(r, e));
    hit.addEventListener("mousemove", moveTip);
    hit.addEventListener("mouseleave", hideTip);
    hit.addEventListener("focus", () => { const b = hit.getBoundingClientRect(); showTip(r, { clientX: b.right, clientY: b.bottom }); });
    hit.addEventListener("blur", hideTip);
  }
}

const sorted = [...DATA.rows].sort((a, b) => a.runtime.localeCompare(b.runtime) || a.precision.localeCompare(b.precision) || a.latency_median - b.latency_median);
document.getElementById("table").innerHTML =
  "<thead><tr><th>Model</th><th>Runtime</th><th>Precision</th><th>COCO AP50:95</th><th>AP50</th><th>AP small</th><th>AP large</th><th>Median ms</th><th>p90 ms</th><th>Round medians ms</th><th>Throttled</th></tr></thead><tbody>"
  + sorted.map(r => `<tr><td><span class="dot" style="background:${color(r.family)}"></span>${esc(r.label)}</td><td>${esc(runtimeName(r.runtime))}</td><td>${esc(r.precision)}</td>`
    + `<td>${r.ap.toFixed(1)}</td><td>${r.ap50.toFixed(1)}</td><td>${r.ap_small.toFixed(1)}</td><td>${r.ap_large.toFixed(1)}</td>`
    + `<td>${r.latency_median.toFixed(2)}</td><td>${r.latency_p90.toFixed(2)}</td><td>${r.round_min === null ? "—" : r.round_min.toFixed(1) + "–" + r.round_max.toFixed(1)}</td><td>${throttled(r.throttled)}</td></tr>`).join("")
  + "</tbody>";
</script>
</body>
</html>
"""


def main(
    results: str = str(DEFAULT_OUTPUT),
    latency: str | None = str(DEFAULT_LATENCY),
    allow_partial: bool = False,
    out_dir: str | None = None,
) -> None:
    """Write report.html and summary.md next to the results file (or into out_dir).

    Pass --latency=none to use the latency of the full run only.
    """
    results_path = Path(results).resolve()
    latency_path = None if latency in (None, "", "none") else Path(latency).resolve()
    rows = load_rows(results_path, allow_partial, latency_path)
    if not rows:
        raise SystemExit(f"No finished full-COCO rows in {results_path}. Pass --allow_partial for a smoke-test file.")
    target = Path(out_dir).resolve() if out_dir else results_path.parent
    target.mkdir(parents=True, exist_ok=True)
    stem = results_path.stem
    write_html(rows, target / f"{stem}_report.html")
    write_markdown(rows, target / f"{stem}_summary.md")
    print(f"{len(rows)} rows -> {target / f'{stem}_report.html'}, {target / f'{stem}_summary.md'}")
    print(f"(project root: {ROOT})")


if __name__ == "__main__":
    fire.Fire(main)
