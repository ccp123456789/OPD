#!/usr/bin/env python3
"""Derive deterministic ``direct_v1`` Text-to-SQL data from canonical SkySQL.

The output keeps the canonical audit columns and stores all three training
views in every row:

* ``prompt``: system/user messages for verl RL/OPD and inference;
* ``response``: canonical gold ``<solution>`` response;
* ``messages``: prompt plus assistant response for multi-turn SFT and
  LlamaFactory.

Writes are atomic and rerunning the command with unchanged inputs produces the
same logical data, manifest, and dataset registration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.text2sql.protocol import (  # noqa: E402
    PROTOCOL_NAME,
    SYSTEM_PROMPT,
    ProtocolError,
    build_messages,
    build_prompt,
    format_solution,
    validate_training_row,
)


REQUIRED_COLUMNS = frozenset({"data_source", "prompt", "ability", "extra_info", "reward_model"})
SPLIT_NAME_PATTERN = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_-]*\Z")
DEFAULT_SOURCE_DIR = Path("data/skysql")
DEFAULT_OUTPUT_DIR = Path("data/skysql/direct_v1")
DEFAULT_SPLITS = (
    "train",
    "test",
    "test_spider_dev",
    "test_spider_test",
    "test_spider_dk",
    "test_spider_realistic",
    "test_spider_syn",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(payload: Mapping[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, destination)
        destination.chmod(0o644)
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def _atomic_write_parquet(table: pa.Table, destination: Path, compression: str | None) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
        pq.write_table(
            table,
            temporary_path,
            compression=compression,
            use_dictionary=True,
            write_statistics=True,
            row_group_size=1024,
        )
        os.replace(temporary_path, destination)
        destination.chmod(0o644)
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def _length_summary(values: Sequence[int]) -> dict[str, int]:
    ordered = sorted(values)
    if not ordered:
        return {"count": 0, "min": 0, "p50": 0, "p90": 0, "p95": 0, "p99": 0, "max": 0}

    def percentile(percent: int) -> int:
        return ordered[round((len(ordered) - 1) * percent / 100)]

    return {
        "count": len(ordered),
        "min": ordered[0],
        "p50": percentile(50),
        "p90": percentile(90),
        "p95": percentile(95),
        "p99": percentile(99),
        "max": ordered[-1],
    }


def _canonical_prompt(value: Any, *, split: str, row_index: int) -> list[dict[str, str]]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{split}[{row_index}].prompt must be a message sequence")
    if len(value) != 2:
        raise ValueError(f"{split}[{row_index}].prompt must have canonical system/user messages")

    output: list[dict[str, str]] = []
    for message_index, (message, expected_role) in enumerate(zip(value, ("system", "user"))):
        if not isinstance(message, Mapping):
            raise ValueError(f"{split}[{row_index}].prompt[{message_index}] must be a mapping")
        role = message.get("role")
        content = message.get("content")
        if role != expected_role:
            raise ValueError(
                f"{split}[{row_index}].prompt[{message_index}].role must be {expected_role!r}, got {role!r}"
            )
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"{split}[{row_index}].prompt[{message_index}].content must be non-empty")
        output.append({"role": role, "content": content})
    return output


def _sample_id(row: Mapping[str, Any], *, split: str, row_index: int) -> str:
    data_source = row.get("data_source")
    extra_info = row.get("extra_info")
    if not isinstance(data_source, str) or not data_source:
        raise ValueError(f"{split}[{row_index}].data_source must be non-empty")
    if not isinstance(extra_info, Mapping):
        raise ValueError(f"{split}[{row_index}].extra_info must be a mapping")

    db_id = extra_info.get("db_id")
    source_index = extra_info.get("index")
    if not isinstance(db_id, str) or not db_id:
        raise ValueError(f"{split}[{row_index}].extra_info.db_id must be non-empty")
    if isinstance(source_index, bool) or not isinstance(source_index, int):
        raise ValueError(f"{split}[{row_index}].extra_info.index must be an integer")
    return f"{data_source}:{db_id}:{source_index}"


def _portable_database_path(
    extra_info: Mapping[str, Any],
    *,
    database_root: Path,
    split: str,
    row_index: int,
) -> tuple[str, str]:
    raw_db_path = extra_info.get("db_path")
    if not isinstance(raw_db_path, str) or not raw_db_path:
        raise ValueError(f"{split}[{row_index}].extra_info.db_path must be non-empty")

    source_path = Path(raw_db_path).expanduser()
    if not source_path.is_absolute():
        source_path = database_root / source_path
    try:
        resolved_source = source_path.resolve(strict=True)
    except FileNotFoundError as error:
        raise FileNotFoundError(f"{split}[{row_index}] database does not exist: {source_path}") from error
    if not resolved_source.is_file():
        raise ValueError(f"{split}[{row_index}] database path is not a file: {resolved_source}")
    try:
        relative_path = resolved_source.relative_to(database_root)
    except ValueError as error:
        raise ValueError(
            f"{split}[{row_index}] database escapes --database-root: {resolved_source} not under {database_root}"
        ) from error
    return relative_path.as_posix(), raw_db_path


def derive_row(
    source_row: Mapping[str, Any],
    *,
    database_root: Path,
    split: str,
    row_index: int,
) -> dict[str, Any]:
    """Derive and validate one direct row while preserving source audit data."""

    source_prompt = _canonical_prompt(source_row.get("prompt"), split=split, row_index=row_index)
    extra_info = source_row.get("extra_info")
    reward_model = source_row.get("reward_model")
    if not isinstance(extra_info, Mapping):
        raise ValueError(f"{split}[{row_index}].extra_info must be a mapping")
    if not isinstance(reward_model, Mapping):
        raise ValueError(f"{split}[{row_index}].reward_model must be a mapping")

    gt_sql = extra_info.get("gt_sql")
    ground_truth = reward_model.get("ground_truth")
    if not isinstance(gt_sql, str) or not gt_sql.strip():
        raise ValueError(f"{split}[{row_index}].extra_info.gt_sql must be non-empty")
    if not isinstance(ground_truth, str) or ground_truth.strip() != gt_sql.strip():
        raise ValueError(f"{split}[{row_index}] reward ground truth does not match extra_info.gt_sql")

    question = extra_info.get("question")
    if not isinstance(question, str) or question != source_prompt[1]["content"]:
        raise ValueError(f"{split}[{row_index}].extra_info.question must preserve the canonical user content")

    relative_db_path, source_db_path = _portable_database_path(
        extra_info,
        database_root=database_root,
        split=split,
        row_index=row_index,
    )

    prompt = build_prompt(source_prompt[1]["content"])
    response = format_solution(gt_sql)
    messages = build_messages(prompt, response)

    row = dict(source_row)
    row["extra_info"] = dict(extra_info)
    row["extra_info"]["db_path"] = relative_db_path
    row["extra_info"]["source_db_path"] = source_db_path
    row["prompt"] = prompt
    row["response"] = response
    row["messages"] = messages
    row["source_prompt"] = source_prompt
    row["protocol"] = PROTOCOL_NAME
    row["sample_id"] = _sample_id(source_row, split=split, row_index=row_index)
    try:
        validate_training_row(row)
    except ProtocolError as error:
        raise ValueError(f"{split}[{row_index}] direct_v1 validation failed: {error}") from error
    return row


def derive_split(
    source_path: Path,
    *,
    database_root: Path,
    split: str,
    max_prompt_characters: int | None,
    max_response_characters: int | None,
) -> tuple[pa.Table, dict[str, Any]]:
    if not source_path.is_file():
        raise FileNotFoundError(f"canonical parquet does not exist: {source_path}")
    source_table = pq.read_table(source_path)
    missing = REQUIRED_COLUMNS.difference(source_table.column_names)
    if missing:
        raise ValueError(f"{source_path} is missing canonical columns: {sorted(missing)}")
    if source_table.num_rows == 0:
        raise ValueError(f"canonical parquet is empty: {source_path}")

    rows = [
        derive_row(row, database_root=database_root, split=split, row_index=index)
        for index, row in enumerate(source_table.to_pylist())
    ]
    sample_ids = [row["sample_id"] for row in rows]
    duplicate_ids = [sample_id for sample_id, count in Counter(sample_ids).items() if count > 1]
    if duplicate_ids:
        raise ValueError(f"{split} contains duplicate sample IDs, first examples: {duplicate_ids[:5]}")

    prompt_lengths = [sum(len(message["content"]) for message in row["prompt"]) for row in rows]
    response_lengths = [len(row["response"]) for row in rows]
    sql_lengths = [len(row["extra_info"]["gt_sql"].strip()) for row in rows]
    if max_prompt_characters is not None and max(prompt_lengths) > max_prompt_characters:
        raise ValueError(
            f"{split} prompt length {max(prompt_lengths)} exceeds --max-prompt-characters={max_prompt_characters}"
        )
    if max_response_characters is not None and max(response_lengths) > max_response_characters:
        raise ValueError(
            f"{split} response length {max(response_lengths)} exceeds "
            f"--max-response-characters={max_response_characters}"
        )

    output_table = pa.Table.from_pylist(rows)
    required_output_columns = REQUIRED_COLUMNS | {
        "response",
        "messages",
        "source_prompt",
        "protocol",
        "sample_id",
    }
    output_missing = required_output_columns.difference(output_table.column_names)
    if output_missing:
        raise AssertionError(f"derived table is missing columns: {sorted(output_missing)}")

    stats = {
        "rows": len(rows),
        "unique_sample_ids": len(set(sample_ids)),
        "unique_database_paths": len({row["extra_info"]["db_path"] for row in rows}),
        "data_sources": dict(sorted(Counter(row["data_source"] for row in rows).items())),
        "prompt_characters": _length_summary(prompt_lengths),
        "response_characters": _length_summary(response_lengths),
        "gold_sql_characters": _length_summary(sql_lengths),
    }
    return output_table, stats


def _parse_split_specs(specs: Sequence[str] | None, source_dir: Path) -> list[tuple[str, Path]]:
    if not specs:
        return [(split, source_dir / f"{split}.parquet") for split in DEFAULT_SPLITS]

    parsed: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"invalid --split {spec!r}; expected NAME=PARQUET_PATH")
        name, raw_path = spec.split("=", 1)
        if SPLIT_NAME_PATTERN.fullmatch(name) is None:
            raise ValueError(f"invalid split name {name!r}; use letters, numbers, underscores, or hyphens")
        if name in seen:
            raise ValueError(f"duplicate split name: {name}")
        if not raw_path:
            raise ValueError(f"split {name!r} has an empty parquet path")
        seen.add(name)
        parsed.append((name, Path(raw_path)))
    return parsed


def _dataset_info(split_names: Sequence[str]) -> dict[str, Any]:
    tags = {
        "role_tag": "role",
        "content_tag": "content",
        "user_tag": "user",
        "assistant_tag": "assistant",
        "observation_tag": "tool",
        "function_tag": "function",
        "system_tag": "system",
    }
    return {
        f"skysql_{PROTOCOL_NAME}_{split}": {
            "file_name": f"{split}.parquet",
            "formatting": "sharegpt",
            "columns": {"messages": "messages"},
            "tags": tags,
        }
        for split in split_names
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--database-root",
        type=Path,
        default=None,
        help="Root containing canonical databases; defaults to SOURCE_DIR/databases.",
    )
    parser.add_argument(
        "--split",
        action="append",
        dest="split_specs",
        metavar="NAME=PARQUET_PATH",
        help=(
            "Canonical input split; repeat for multiple splits. Defaults to train, aggregate test, "
            "and all five Spider evaluation splits under --source-dir."
        ),
    )
    parser.add_argument("--compression", choices=("zstd", "snappy", "gzip", "none"), default="zstd")
    parser.add_argument(
        "--max-prompt-characters",
        type=int,
        default=None,
        help="Optional hard validation limit; token limits belong in check_model_compatibility.py.",
    )
    parser.add_argument("--max-response-characters", type=int, default=None)
    args = parser.parse_args(argv)
    for option in ("max_prompt_characters", "max_response_characters"):
        value = getattr(args, option)
        if value is not None and value <= 0:
            parser.error(f"--{option.replace('_', '-')} must be positive")
    return args


def run(args: argparse.Namespace) -> dict[str, Any]:
    source_dir = args.source_dir.resolve()
    output_dir = args.output_dir.resolve()
    database_root = (args.database_root if args.database_root is not None else source_dir / "databases").resolve()
    if not database_root.is_dir():
        raise FileNotFoundError(f"database root does not exist: {database_root}")
    split_specs = _parse_split_specs(args.split_specs, source_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    resolved_specs: list[tuple[str, Path]] = []
    for split, source_path in split_specs:
        resolved_source = source_path.resolve()
        destination = (output_dir / f"{split}.parquet").resolve()
        if resolved_source == destination:
            raise ValueError(f"refusing to overwrite canonical input for split {split}: {resolved_source}")
        resolved_specs.append((split, resolved_source))

    split_stats: dict[str, Any] = {}
    source_records: dict[str, Any] = {}
    output_records: dict[str, Any] = {}
    compression = None if args.compression == "none" else args.compression
    for split, source_path in resolved_specs:
        table, stats = derive_split(
            source_path,
            database_root=database_root,
            split=split,
            max_prompt_characters=args.max_prompt_characters,
            max_response_characters=args.max_response_characters,
        )
        destination = output_dir / f"{split}.parquet"
        _atomic_write_parquet(table, destination, compression=compression)

        verification_table = pq.read_table(destination)
        if verification_table.num_rows != table.num_rows or verification_table.schema != table.schema:
            raise RuntimeError(f"atomic parquet verification failed for {destination}")
        source_records[split] = {"path": str(source_path), "sha256": sha256(source_path)}
        output_records[split] = {
            "path": str(destination.resolve()),
            "sha256": sha256(destination),
            "rows": table.num_rows,
            "columns": table.column_names,
        }
        split_stats[split] = stats

    split_names = [name for name, _ in resolved_specs]
    dataset_info = _dataset_info(split_names)
    dataset_info_path = output_dir / "dataset_info.json"
    _atomic_write_json(dataset_info, dataset_info_path)

    manifest = {
        "schema_version": 1,
        "protocol": PROTOCOL_NAME,
        "contract": {
            "prompt_roles": ["system", "user"],
            "message_roles": ["system", "user", "assistant"],
            "response_format": "<solution>\\n{sql}\\n</solution>",
            "tools": False,
            "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        },
        "database": {
            "path_mode": "relative",
            "database_root_at_preparation": str(database_root),
            "path_field": "extra_info.db_path",
            "source_path_field": "extra_info.source_db_path",
        },
        "sources": source_records,
        "outputs": output_records,
        "statistics": split_stats,
        "llamafactory": {
            "dataset_info": str(dataset_info_path.resolve()),
            "dataset_info_sha256": sha256(dataset_info_path),
            "dataset_names": [f"skysql_{PROTOCOL_NAME}_{split}" for split in split_names],
            "template": "qwen",
        },
    }
    manifest_path = output_dir / "manifest.json"
    _atomic_write_json(manifest, manifest_path)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = run(args)
    except (FileNotFoundError, OSError, ValueError, ProtocolError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
