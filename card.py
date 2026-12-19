"""Render a 1200x1500 (4:5) share image of the benchmark: a static SVG chart plus takeaways.

    uv run --project sab python card.py

Writes results/share_card.html and assets/vision-benchmark-card.png (2x, via headless Chrome).
"""

from __future__ import annotations

import html
import math
import subprocess
from pathlib import Path

import fire

from compare import DEFAULT_OUTPUT, ROOT
from report import DEFAULT_LATENCY, FAMILY_ORDER, Row, load_rows, nice_ticks

CHROME = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
CARD_W, CARD_H = 1200, 1500
COLORS = {"RF-DETR": "#257de0", "YOLO11": "#f47230", "YOLO26": "#00b894"}  # reference palette slots 1-3, light
REPO_URL = "github.com/basaranbaran/vision-benchmark"


def _box(text: str, size: float, x: float, y: float, anchor: str) -> tuple[float, float, float, float]:
    width = len(text) * size * 0.6
    left = x if anchor == "start" else x - width if anchor == "end" else x - width / 2
    return (left - 3, left + width + 3, y - size, y + 4)


def _hits(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    return a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]


def chart_svg(rows: list[Row], width: int, height: int) -> str:
    """AP against median latency, one line per family through N, S, M; direct labels."""
    m_left, m_right, m_top, m_bottom = 72, 150, 52, 72
    x_ticks = nice_ticks(0.0, max(r.latency_median for r in rows) * 1.05)
    y_ticks = nice_ticks(min(r.ap for r in rows) - 1.5, max(r.ap for r in rows) + 1.5)
    x_max, y_min, y_max = x_ticks[-1], y_ticks[0], y_ticks[-1]

    def sx(v: float) -> float:
        return m_left + v / x_max * (width - m_left - m_right)

    def sy(v: float) -> float:
        return height - m_bottom - (v - y_min) / (y_max - y_min) * (height - m_top - m_bottom)

    parts: list[str] = []
    for t in y_ticks:
        parts.append(f'<line x1="{m_left}" x2="{width - m_right}" y1="{sy(t):.1f}" y2="{sy(t):.1f}" stroke="#e7e7e7" stroke-width="1.5"/>')
        parts.append(f'<text x="{m_left - 14}" y="{sy(t) + 7:.1f}" text-anchor="end" class="tick">{t:g}</text>')
    parts.append(f'<line x1="{m_left}" x2="{width - m_right}" y1="{height - m_bottom}" y2="{height - m_bottom}" stroke="#c2c2c2" stroke-width="1.5"/>')
    for t in x_ticks:
        parts.append(f'<text x="{sx(t):.1f}" y="{height - m_bottom + 32}" text-anchor="middle" class="tick">{t:g}</text>')
    parts.append(f'<text x="{(m_left + width - m_right) / 2:.1f}" y="{height - 8}" text-anchor="middle" class="axis">Median latency per image (ms) — lower is faster</text>')
    parts.append(f'<text transform="rotate(-90)" x="{-(m_top + (height - m_top - m_bottom) / 2):.1f}" y="20" text-anchor="middle" class="axis">COCO AP50:95 — higher is better</text>')

    series_list = [
        sorted((r for r in rows if r.family == family), key=lambda r: "NSM".find(r.size))
        for family in FAMILY_ORDER
        if any(r.family == family for r in rows)
    ]
    for series in series_list:
        points = " ".join(f"{sx(r.latency_median):.1f},{sy(r.ap):.1f}" for r in series)
        parts.append(f'<polyline points="{points}" fill="none" stroke="{COLORS[series[0].family]}" stroke-width="4" stroke-linejoin="round" stroke-linecap="round"/>')
    obstacles: list[tuple[float, ...]] = []
    for series in series_list:
        for a, b in zip(series, series[1:]):
            x1, y1, x2, y2 = sx(a.latency_median), sy(a.ap), sx(b.latency_median), sy(b.ap)
            steps = max(1, int(math.hypot(x2 - x1, y2 - y1) / 5))
            for i in range(steps + 1):
                px, py = x1 + (x2 - x1) * i / steps, y1 + (y2 - y1) * i / steps
                obstacles.append((px - 7, px + 7, py - 7, py + 7))
    for series in series_list:
        for r in series:
            x, y = sx(r.latency_median), sy(r.ap)
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="10" fill="{COLORS[r.family]}" stroke="#ffffff" stroke-width="4"/>')
            obstacles.append((x - 14, x + 14, y - 14, y + 14))

    def place(text: str, size: float, cls: str, spots: list[tuple[float, float, str]]) -> None:
        def inside(box: tuple[float, float, float, float]) -> bool:
            return box[0] >= 0 and box[1] <= width and box[2] >= 0 and box[3] <= height - m_bottom

        fits = [s for s in spots if inside(_box(text, size, *s))] or spots
        chosen = min(fits, key=lambda s: sum(_hits(o, _box(text, size, *s)) for o in obstacles))  # first spot with fewest hits
        obstacles.append(_box(text, size, *chosen))
        parts.append(f'<text x="{chosen[0]:.1f}" y="{chosen[1]:.1f}" text-anchor="{chosen[2]}" class="{cls}">{html.escape(text)}</text>')

    for series in series_list:
        last = series[-1]
        x, y = sx(last.latency_median), sy(last.ap)
        place(last.family, 26, "end-label", [(x + 20, y + 9, "start"), (x + 20, y - 14, "start"), (x + 20, y + 32, "start"), (x, y - 26, "middle")])
    for series in series_list:
        for r in series:
            x, y = sx(r.latency_median), sy(r.ap)
            text = f"{r.size} · {r.latency_median:.0f} ms"
            place(text, 19, "point-label", [
                (x, y - 22, "middle"), (x, y + 38, "middle"), (x + 18, y + 7, "start"), (x - 18, y + 7, "end"),
                (x - 10, y - 20, "end"), (x + 10, y - 20, "start"), (x - 10, y + 34, "end"), (x + 10, y + 34, "start"),
            ])
    return f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="COCO AP against median latency">{"".join(parts)}</svg>'


def card_html(rows: list[Row]) -> str:
    ort = [r for r in rows if r.runtime == "onnxruntime" and r.precision == "fp32"]
    ov = {r.size: r for r in rows if r.runtime == "openvino" and r.precision == "fp16" and r.family == "YOLO26"}
    by_label = {r.label: r for r in ort}
    rf_s, yolo26_m = by_label["RF-DETR-S"], by_label["YOLO26-M"]
    fastest = min(ort, key=lambda r: r.latency_median)
    tiles = [
        ("RF-DETR", f"{rf_s.ap:.1f} AP", f"RF-DETR-S: {round(rf_s.ap, 1) - round(yolo26_m.ap, 1):.1f} AP above YOLO26-M and {round(yolo26_m.latency_median) - round(rf_s.latency_median)} ms faster. Most accurate at every size."),
        ("YOLO26", f"{fastest.latency_median:.0f} ms", f"Fastest model: {fastest.label} on ONNX Runtime. YOLO26 beats YOLO11 at every size."),
        ("YOLO26", f"{yolo26_m.latency_median:.0f} → {ov['M'].latency_median:.0f} ms", "YOLO26-M with OpenVINO fp16 instead of ONNX Runtime fp32. Same AP."),
    ]
    tile_html = "".join(
        f'<div class="tile"><div class="tile-key"><i style="background:{COLORS[family]}"></i>{html.escape(family)}</div>'
        f'<div class="tile-value">{html.escape(value)}</div><div class="tile-text">{html.escape(text)}</div></div>'
        for family, value, text in tiles
    )
    legend = "".join(f'<span><i style="background:{COLORS[f]}"></i>{f}</span>' for f in FAMILY_ORDER)
    images = max(r.latency_images for r in ort)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>vision-benchmark share card</title>
<style>
  * {{ box-sizing: border-box; margin: 0; }}
  html, body {{ width: {CARD_W}px; height: {CARD_H}px; }}
  body {{ background: #ffffff; color: #191919; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; padding: 72px 72px 56px; display: flex; flex-direction: column; }}
  .eyebrow {{ font-size: 22px; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; color: #666666; }}
  h1 {{ font-size: 68px; line-height: 1.04; letter-spacing: -0.025em; font-weight: 700; margin-top: 14px; }}
  .sub {{ font-size: 24px; line-height: 1.4; color: #666666; margin-top: 16px; }}
  .legend {{ display: flex; gap: 32px; margin-top: 28px; font-size: 22px; color: #666666; }}
  .legend span {{ display: inline-flex; align-items: center; gap: 10px; }}
  .legend i, .tile-key i {{ width: 14px; height: 14px; border-radius: 50%; display: inline-block; }}
  .chart {{ margin-top: 12px; }}
  .tick {{ font-size: 20px; fill: #666666; font-variant-numeric: tabular-nums; }}
  .axis {{ font-size: 20px; fill: #666666; }}
  .end-label {{ font-size: 26px; font-weight: 700; fill: #191919; }}
  .point-label {{ font-size: 19px; fill: #666666; font-variant-numeric: tabular-nums; }}
  .tiles {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; margin-top: 8px; }}
  .tile {{ background: #f9f9f9; border-radius: 20px; padding: 24px 24px 26px; }}
  .tile-key {{ display: flex; align-items: center; gap: 10px; font-size: 20px; font-weight: 600; color: #666666; }}
  .tile-value {{ font-size: 44px; font-weight: 700; letter-spacing: -0.02em; line-height: 1.1; margin-top: 10px; font-variant-numeric: tabular-nums; }}
  .tile-text {{ font-size: 19px; line-height: 1.4; color: #444444; margin-top: 10px; }}
  .foot {{ margin-top: auto; padding-top: 24px; display: flex; justify-content: space-between; align-items: flex-end; gap: 40px; font-size: 19px; line-height: 1.4; color: #666666; }}
  .foot b {{ color: #191919; font-weight: 600; white-space: nowrap; }}
</style></head>
<body>
  <div class="eyebrow">Object detection on a laptop CPU · Apple M5</div>
  <h1>RF-DETR vs YOLO11 vs YOLO26</h1>
  <p class="sub">Accuracy on COCO val2017 (5,000 images) against latency per image. ONNX Runtime fp32, batch 1, power adapter on, no thermal throttling.</p>
  <div class="legend">{legend}</div>
  <div class="chart">{chart_svg(ort, CARD_W - 144, 760)}</div>
  <div class="tiles">{tile_html}</div>
  <div class="foot"><span>Measured with Roboflow's Single Artifact Benchmarking. Same ONNX file for accuracy and latency. Latency is the median model call over {images:,} images per model, run interleaved.</span><span><b>{REPO_URL}</b></span></div>
</body></html>
"""


def main(results: str = str(DEFAULT_OUTPUT), latency: str = str(DEFAULT_LATENCY), out: str = str(ROOT / "assets" / "vision-benchmark-card.png")) -> None:
    rows = load_rows(Path(results).resolve(), allow_partial=False, latency_path=Path(latency).resolve())
    if not any(r.latency_source == "interleaved" for r in rows):
        raise SystemExit("No interleaved latency rows. Run latency.py first, so the card shows clean latency.")
    html_path = ROOT / "results" / "share_card.html"
    html_path.write_text(card_html(rows))
    out_path = Path(out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            str(CHROME), "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
            f"--window-size={CARD_W},{CARD_H}", f"--screenshot={out_path}", html_path.as_uri(),
        ],
        check=True,
        capture_output=True,
    )
    print(f"{html_path}\n{out_path}")


if __name__ == "__main__":
    fire.Fire(main)
