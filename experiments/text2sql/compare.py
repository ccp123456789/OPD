#!/usr/bin/env python3
"""Build a comparable Text-to-SQL result table from evaluator summaries."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Sequence


DEFAULT_SPLITS = ("dev", "test", "dk", "realistic", "syn")
DEFAULT_METRICS = ("safe_ex", "raw_ex", "nonempty_ex", "sql_valid_rate", "format_rate")


def parse_named_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("--run must be formatted as NAME=SUMMARY_JSON")
    name, raw_path = value.split("=", 1)
    if not name.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("--run must contain a non-empty name and path")
    return name.strip(), Path(raw_path).expanduser()


def parse_csv(value: str) -> list[str]:
    values = [part.strip() for part in value.split(",") if part.strip()]
    if not values:
        raise argparse.ArgumentTypeError("Expected a non-empty comma-separated list")
    return values


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def format_percent(value: Any) -> str:
    return "" if value is None else f"{100.0 * float(value):.2f}"


def load_runs(
    specs: list[tuple[str, Path]], splits: list[str], metrics: list[str]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    seen_names = set()
    rows = []
    reference: dict[str, dict[str, Any]] = {}
    sources = {}
    for name, path in specs:
        if name in seen_names:
            raise ValueError(f"Duplicate run name: {name}")
        seen_names.add(name)
        if not path.is_file():
            raise FileNotFoundError(f"Summary does not exist: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        split_payloads = payload.get("splits")
        if not isinstance(split_payloads, dict):
            raise ValueError(f"Invalid evaluator summary: {path}")

        row: dict[str, Any] = {"method": name, "summary": str(path.resolve())}
        for split in splits:
            if split not in split_payloads:
                raise ValueError(f"{path} has no {split!r} split")
            split_result = split_payloads[split]
            current_identity = {
                "data_sha256": split_result.get("data_sha256"),
                "safe_empty_policy": split_result.get("safe_empty_policy"),
                "raw_empty_policy": split_result.get("raw_empty_policy"),
                "total": split_result.get("overall", {}).get("total"),
            }
            if split not in reference:
                reference[split] = current_identity
            elif current_identity != reference[split]:
                raise ValueError(
                    f"Run {name!r} is not comparable on split {split!r}: "
                    f"expected {reference[split]}, got {current_identity}"
                )
            overall = split_result.get("overall", {})
            for metric in metrics:
                if metric not in overall:
                    raise ValueError(f"{path}: splits.{split}.overall has no metric {metric!r}")
                row[f"{split}.{metric}"] = overall[metric]
        rows.append(row)
        sources[name] = str(path.resolve())
    metadata = {"splits": splits, "metrics": metrics, "identity": reference, "sources": sources}
    return rows, metadata


def markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    labels = ["Method"] + columns
    lines = ["| " + " | ".join(labels) + " |", "| " + " | ".join(["---"] * len(labels)) + " |"]
    for row in rows:
        values = [str(row["method"])] + [format_percent(row.get(column)) for column in columns]
        lines.append("| " + " | ".join(values) + " |")
    lines.append("")
    lines.append("All metric values are percentages; empty cells represent unavailable values.")
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", type=parse_named_path, required=True)
    parser.add_argument("--splits", type=parse_csv, default=list(DEFAULT_SPLITS))
    parser.add_argument("--metrics", type=parse_csv, default=list(DEFAULT_METRICS))
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rows, metadata = load_runs(args.run, args.splits, args.metrics)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    payload = {"schema_version": 1, **metadata, "runs": rows}
    atomic_write(
        args.output_dir / "comparison.json",
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
    )

    columns = [f"{split}.{metric}" for split in args.splits for metric in args.metrics]
    csv_path = args.output_dir / "comparison.csv"
    temporary_csv = csv_path.with_suffix(csv_path.suffix + ".tmp")
    with temporary_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["method", *columns], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary_csv.replace(csv_path)

    safe_columns = [f"{split}.safe_ex" for split in args.splits if "safe_ex" in args.metrics]
    if not safe_columns:
        safe_columns = columns
    atomic_write(args.output_dir / "comparison.md", markdown_table(rows, safe_columns))
    print(f"Wrote {args.output_dir / 'comparison.json'}")
    print(f"Wrote {csv_path}")
    print(f"Wrote {args.output_dir / 'comparison.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
