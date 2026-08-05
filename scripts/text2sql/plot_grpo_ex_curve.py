#!/usr/bin/env python3
"""Plot GRPO training batch EX (critic/score/mean) from verl console logs."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def parse_ex_from_log(log_path: Path) -> dict[int, float]:
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    rows: dict[int, float] = {}
    for match in re.finditer(r"step:(\d+)\s+-([^\n]+)", text):
        step = int(match.group(1))
        line = match.group(2)
        if "critic/score/mean:" not in line:
            continue
        score_match = re.search(r"critic/score/mean:([-+0-9.eE]+)", line)
        if score_match:
            rows[step] = float(score_match.group(1))
    return rows


def rolling_mean(values: list[float], window: int) -> list[float | None]:
    if window <= 1:
        return list(values)
    out: list[float | None] = []
    for i in range(len(values)):
        if i + 1 < window:
            out.append(None)
            continue
        chunk = values[i + 1 - window : i + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def _svg_line_chart(
    *,
    steps: list[int],
    series: list[tuple[str, list[float | None], str, float]],
    title: str,
    y_label: str,
    width: int = 960,
    height: int = 480,
) -> str:
    margin = {"left": 70, "right": 24, "top": 48, "bottom": 56}
    plot_w = width - margin["left"] - margin["right"]
    plot_h = height - margin["top"] - margin["bottom"]

    y_vals = [v for _, vals, _, _ in series for v in vals if v is not None]
    y_min = 0.0
    y_max = max(0.55, max(y_vals) + 0.02)
    x_min, x_max = min(steps), max(steps)

    def sx(x: float) -> float:
        return margin["left"] + (x - x_min) / max(x_max - x_min, 1) * plot_w

    def sy(y: float) -> float:
        return margin["top"] + (1 - (y - y_min) / max(y_max - y_min, 1e-6)) * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fafafa"/>',
        f'<text x="{width/2:.1f}" y="28" text-anchor="middle" font-family="sans-serif" font-size="18" fill="#222">{title}</text>',
    ]

    # grid + y ticks
    for tick in [i / 10 for i in range(int(y_min * 10), int(y_max * 10) + 1, 2)]:
        y = sy(tick)
        parts.append(
            f'<line x1="{margin["left"]}" y1="{y:.1f}" x2="{width-margin["right"]}" y2="{y:.1f}" stroke="#e0e0e0" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{margin["left"]-8}" y="{y+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="12" fill="#666">{tick:.1f}</text>'
        )

    # x ticks every 50 steps
    for tick in range(((x_min // 50) * 50), x_max + 1, 50):
        if tick < x_min:
            continue
        x = sx(tick)
        parts.append(
            f'<line x1="{x:.1f}" y1="{margin["top"]}" x2="{x:.1f}" y2="{height-margin["bottom"]}" stroke="#ececec" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{height-24}" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#666">{tick}</text>'
        )

    parts.append(
        f'<line x1="{margin["left"]}" y1="{height-margin["bottom"]}" x2="{width-margin["right"]}" y2="{height-margin["bottom"]}" stroke="#333" stroke-width="1.5"/>'
    )
    parts.append(
        f'<line x1="{margin["left"]}" y1="{margin["top"]}" x2="{margin["left"]}" y2="{height-margin["bottom"]}" stroke="#333" stroke-width="1.5"/>'
    )
    parts.append(
        f'<text x="{width/2:.1f}" y="{height-6}" text-anchor="middle" font-family="sans-serif" font-size="13" fill="#333">global step</text>'
    )
    parts.append(
        f'<text x="18" y="{height/2:.1f}" transform="rotate(-90 18 {height/2:.1f})" text-anchor="middle" font-family="sans-serif" font-size="13" fill="#333">{y_label}</text>'
    )

    legend_x = margin["left"] + 8
    legend_y = margin["top"] + 8
    for i, (label, vals, color, opacity) in enumerate(series):
        points = [
            f"{sx(steps[j]):.1f},{sy(v):.1f}"
            for j, v in enumerate(vals)
            if v is not None
        ]
        if len(points) >= 2:
            parts.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2" opacity="{opacity}" points="{" ".join(points)}"/>'
            )
        ly = legend_y + i * 18
        parts.append(f'<line x1="{legend_x}" y1="{ly}" x2="{legend_x+24}" y2="{ly}" stroke="{color}" stroke-width="3" opacity="{opacity}"/>')
        parts.append(
            f'<text x="{legend_x+30}" y="{ly+4}" font-family="sans-serif" font-size="12" fill="#333">{label}</text>'
        )

    # mark step 200 boundary
    if x_min <= 200 <= x_max:
        x200 = sx(200)
        parts.append(
            f'<line x1="{x200:.1f}" y1="{margin["top"]}" x2="{x200:.1f}" y2="{height-margin["bottom"]}" stroke="#999" stroke-width="1" stroke-dasharray="6,4"/>'
        )
        parts.append(
            f'<text x="{x200+4:.1f}" y="{margin["top"]+14}" font-family="sans-serif" font-size="11" fill="#777">main200→main500</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--log",
        action="append",
        default=[
            "runs/text2sql/logs/grpo_main200_coder3b_seed42_20260721_090807.log",
            "runs/text2sql/logs/grpo_main500_coder3b_seed42_20260721_101233.log",
        ],
        help="Training log path(s); later logs override duplicate steps",
    )
    parser.add_argument(
        "--out-json",
        default="runs/text2sql/direct_v1/qwen25coder3b/grpo_exec/main200/seed-0042__cfg-8c6fca60/grpo_ex_curve.json",
    )
    parser.add_argument(
        "--out-svg",
        default="runs/text2sql/direct_v1/qwen25coder3b/grpo_exec/main200/seed-0042__cfg-8c6fca60/grpo_ex_curve.svg",
    )
    parser.add_argument("--roll-window", type=int, default=20)
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[2]
    rows: dict[int, float] = {}
    for rel in args.log:
        path = Path(rel)
        if not path.is_absolute():
            path = repo / path
        if not path.is_file():
            raise SystemExit(f"log not found: {path}")
        rows.update(parse_ex_from_log(path))

    steps = sorted(rows)
    if not steps:
        raise SystemExit("no critic/score/mean entries found in logs")

    values = [rows[s] for s in steps]
    roll = rolling_mean(values, args.roll_window)

    payload = [
        {"step": s, "ex_mean": rows[s], "ex_roll20": roll[i]}
        for i, s in enumerate(steps)
    ]

    out_json = Path(args.out_json)
    if not out_json.is_absolute():
        out_json = repo / out_json
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    svg = _svg_line_chart(
        steps=steps,
        series=[
            ("per-step EX", values, "#9ecae1", "0.55"),
            (f"rolling mean (w={args.roll_window})", roll, "#08519c", "1.0"),
        ],
        title="GRPO 3B — training batch EX (critic/score/mean)",
        y_label="EX mean",
    )
    out_svg = Path(args.out_svg)
    if not out_svg.is_absolute():
        out_svg = repo / out_svg
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text(svg, encoding="utf-8")

    # optional PNG via matplotlib
    out_png = out_svg.with_suffix(".png")
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 5), dpi=120)
        ax.plot(steps, values, color="#9ecae1", alpha=0.7, linewidth=1, label="per-step EX")
        ax.plot(
            [s for s, v in zip(steps, roll) if v is not None],
            [v for v in roll if v is not None],
            color="#08519c",
            linewidth=2,
            label=f"rolling mean (w={args.roll_window})",
        )
        if min(steps) <= 200 <= max(steps):
            ax.axvline(200, color="#888", linestyle="--", linewidth=1, label="main200→main500")
        ax.set_xlim(min(steps), max(steps))
        ax.set_ylim(0, max(0.55, max(values) + 0.02))
        ax.set_xlabel("global step")
        ax.set_ylabel("EX mean (128 samples/step)")
        ax.set_title("GRPO 3B — training batch EX")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(out_png)
        plt.close(fig)
        print(f"PNG: {out_png}")
    except ImportError:
        print("matplotlib not installed; wrote SVG only")

    print(f"JSON: {out_json}")
    print(f"SVG:  {out_svg}")
    print(f"steps: {len(steps)} range {steps[0]}-{steps[-1]}")
    print(f"first20={sum(values[:20])/20:.3f} last20={sum(values[-20:])/20:.3f}")


if __name__ == "__main__":
    main()
