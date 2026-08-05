#!/usr/bin/env python3
"""Prepare the SkySQL reproduction dataset for local verl/OPD training.

The upstream parquet files already contain prompts and gold SQL, but their
``extra_info.db_path`` values point at the publisher's filesystem. This script
rewrites those paths to the local database archive, adds verl's conventional
``reward_model.ground_truth`` field, emits per-source validation splits, and
performs read-only checks on every referenced SQLite database.

Unlike the upstream preprocessing script, this script never pushes data to the
Hugging Face Hub.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence
from urllib.parse import quote

import pyarrow as pa
import pyarrow.parquet as pq


TRAIN_DATABASE_SUBDIRS: Mapping[str, str] = {
    "synsql": "synsql",
    "spider": "spider/database",
}

TEST_DATABASE_SUBDIRS: Mapping[str, str] = {
    "spider_dev": "spider/test_database",
    "spider_test": "spider/test_database",
    "spider_dk": "Spider-DK/database",
    "spider_syn": "spider/test_database",
    "spider_realistic": "spider/test_database",
}

REQUIRED_COLUMNS = {"data_source", "prompt", "ability", "extra_info"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_rows(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Parquet source does not exist: {path}")
    table = pq.read_table(path)
    missing = REQUIRED_COLUMNS.difference(table.column_names)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    return table.to_pylist()


def resolve_database_path(
    databases_dir: Path,
    data_source: str,
    db_id: str,
    split: str,
) -> Path:
    subdirs = TRAIN_DATABASE_SUBDIRS if split == "train" else TEST_DATABASE_SUBDIRS
    if data_source not in subdirs:
        raise ValueError(
            f"Unsupported {split} data_source={data_source!r}; "
            f"expected one of {sorted(subdirs)}"
        )
    path = databases_dir / subdirs[data_source] / db_id / f"{db_id}.sqlite"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing database for split={split}, data_source={data_source}, "
            f"db_id={db_id}: {path}"
        )
    return path.resolve()


def normalize_row(
    source_row: Mapping[str, Any],
    split: str,
    databases_dir: Path,
) -> Dict[str, Any]:
    row = dict(source_row)
    data_source = str(row.get("data_source", ""))
    prompt = [dict(message) for message in (row.get("prompt") or [])]
    if not prompt or any("role" not in message or "content" not in message for message in prompt):
        raise ValueError(f"Invalid chat prompt in {split} row: {prompt!r}")

    extra_info = dict(row.get("extra_info") or {})
    db_id = str(extra_info.get("db_id", ""))
    gt_sql = str(extra_info.get("gt_sql", ""))
    if not db_id:
        raise ValueError(f"Missing extra_info.db_id in {split} row")
    if not gt_sql:
        raise ValueError(f"Missing extra_info.gt_sql for db_id={db_id}")

    db_path = resolve_database_path(databases_dir, data_source, db_id, split)
    extra_info["db_path"] = str(db_path)
    extra_info["question"] = str(prompt[-1]["content"])
    extra_info["split"] = split

    row["prompt"] = prompt
    row["extra_info"] = extra_info
    row["reward_model"] = {"style": "rule", "ground_truth": gt_sql}
    return row


def normalize_rows(
    rows: Iterable[Mapping[str, Any]],
    split: str,
    databases_dir: Path,
) -> List[Dict[str, Any]]:
    return [normalize_row(row, split, databases_dir) for row in rows]


def write_parquet(rows: Sequence[Mapping[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(list(rows))
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    pq.write_table(table, temporary_path, compression="zstd")
    temporary_path.replace(output_path)


def validate_sqlite_databases(paths: Iterable[Path]) -> None:
    unique_paths = sorted(set(paths))
    for path in unique_paths:
        with path.open("rb") as stream:
            if stream.read(16) != b"SQLite format 3\x00":
                raise ValueError(f"Not a SQLite 3 database: {path}")

        sqlite_uri = f"file:{quote(str(path), safe='/')}?mode=ro"
        with sqlite3.connect(sqlite_uri, uri=True, timeout=5) as connection:
            connection.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()


def referenced_database_paths(rows: Iterable[Mapping[str, Any]]) -> List[Path]:
    return [Path(str(row["extra_info"]["db_path"])) for row in rows]


def length_summary(values: Iterable[int]) -> Dict[str, int]:
    ordered = sorted(values)
    if not ordered:
        return {"min": 0, "p50": 0, "p90": 0, "p95": 0, "p99": 0, "max": 0}

    def percentile(percent: int) -> int:
        index = round((len(ordered) - 1) * percent / 100)
        return ordered[index]

    return {
        "min": ordered[0],
        "p50": percentile(50),
        "p90": percentile(90),
        "p95": percentile(95),
        "p99": percentile(99),
        "max": ordered[-1],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-train", type=Path, default=Path("data/skysql/source_train.parquet"))
    parser.add_argument("--source-test", type=Path, default=Path("data/skysql/source_test.parquet"))
    parser.add_argument("--databases-dir", type=Path, default=Path("data/skysql/databases"))
    parser.add_argument("--save-dir", type=Path, default=Path("data/skysql"))
    parser.add_argument(
        "--skip-database-open-check",
        action="store_true",
        help="Only validate database file paths; do not open each SQLite database read-only.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    databases_dir = args.databases_dir.resolve()
    if not databases_dir.is_dir():
        raise FileNotFoundError(f"Database directory does not exist: {databases_dir}")

    train_rows = normalize_rows(load_rows(args.source_train), "train", databases_dir)
    test_rows = normalize_rows(load_rows(args.source_test), "test", databases_dir)
    all_rows = train_rows + test_rows
    database_paths = referenced_database_paths(all_rows)

    if not args.skip_database_open_check:
        validate_sqlite_databases(database_paths)

    save_dir = args.save_dir.resolve()
    write_parquet(train_rows, save_dir / "train.parquet")
    write_parquet(test_rows, save_dir / "test.parquet")

    test_source_counts = Counter(str(row["data_source"]) for row in test_rows)
    for data_source in sorted(test_source_counts):
        split_rows = [row for row in test_rows if row["data_source"] == data_source]
        write_parquet(split_rows, save_dir / f"test_{data_source}.parquet")

    manifest = {
        "source": "VerlTool/SkyRL-SQL-Reproduction",
        "source_revision": "6e8a72498735fb3849bed0eda48086bad34f592d",
        "source_files": {
            str(args.source_train.resolve()): sha256(args.source_train),
            str(args.source_test.resolve()): sha256(args.source_test),
        },
        "outputs": {
            "train.parquet": len(train_rows),
            "test.parquet": len(test_rows),
            **{f"test_{source}.parquet": count for source, count in sorted(test_source_counts.items())},
        },
        "train_data_sources": dict(sorted(Counter(row["data_source"] for row in train_rows).items())),
        "test_data_sources": dict(sorted(test_source_counts.items())),
        "prompt_characters": {
            "train": length_summary(
                sum(len(message["content"]) for message in row["prompt"]) for row in train_rows
            ),
            "test": length_summary(
                sum(len(message["content"]) for message in row["prompt"]) for row in test_rows
            ),
        },
        "gold_sql_characters": {
            "train": length_summary(len(row["extra_info"]["gt_sql"]) for row in train_rows),
            "test": length_summary(len(row["extra_info"]["gt_sql"]) for row in test_rows),
        },
        "unique_database_files": len(set(database_paths)),
        "database_root": str(databases_dir),
        "database_open_check": not args.skip_database_open_check,
    }
    manifest_path = save_dir / "manifest.json"
    temporary_manifest_path = manifest_path.with_suffix(".json.tmp")
    with temporary_manifest_path.open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    temporary_manifest_path.replace(manifest_path)

    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
