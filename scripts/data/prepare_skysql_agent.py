#!/usr/bin/env python3
"""Derive deterministic ``agent_v1`` data from prepared ``direct_v1`` data.

The canonical SkySQL system prompt already defines the textual SQL-tool
protocol (``<sql>`` -> ``<observation>`` -> ``<solution>``).  ``direct_v1``
keeps that prompt in ``source_prompt`` for auditability while replacing the
training prompt with a tool-free instruction.  This converter restores the
canonical prompt and keeps the already-normalized relative database path.

Every output row contains:

* ``prompt``: the original SkySQL system/user prompt used to start the agent;
* ``response``: the gold terminal ``<solution>`` response (offline/SFT view);
* ``messages``: prompt plus the gold assistant response;
* ``agent_name``: the VeRL AgentLoop registry key;
* ``protocol``: ``agent_v1``.

The online assistant/tool turns are intentionally not precomputed.  They are
created by VeRL's async AgentLoop during each rollout.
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
from pathlib import Path, PurePosixPath
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq


PROTOCOL_NAME = "agent_v1"
SOURCE_PROTOCOL_NAME = "direct_v1"
AGENT_NAME = "skysql_agent"
DEFAULT_SOURCE_DIR = Path("data/skysql/direct_v1")
DEFAULT_OUTPUT_DIR = Path("data/skysql/agent_v1")
DEFAULT_SPLITS = (
    "train",
    "test",
    "test_spider_dev",
    "test_spider_test",
    "test_spider_dk",
    "test_spider_realistic",
    "test_spider_syn",
)
REQUIRED_COLUMNS = frozenset(
    {
        "data_source",
        "prompt",
        "ability",
        "extra_info",
        "reward_model",
        "response",
        "messages",
        "source_prompt",
        "protocol",
        "sample_id",
    }
)
SPLIT_NAME_PATTERN = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_-]*\Z")
STRICT_SOLUTION_PATTERN = re.compile(r"\A\s*<solution>(?P<sql>.*?)</solution>\s*\Z", re.DOTALL)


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


def _normalize_initial_prompt(value: Any, *, split: str, row_index: int) -> list[dict[str, str]]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{split}[{row_index}].source_prompt must be a message sequence")
    if len(value) != 2:
        raise ValueError(f"{split}[{row_index}].source_prompt must contain exactly system/user messages")

    normalized: list[dict[str, str]] = []
    for message_index, (message, expected_role) in enumerate(zip(value, ("system", "user"))):
        if not isinstance(message, Mapping):
            raise ValueError(f"{split}[{row_index}].source_prompt[{message_index}] must be a mapping")
        role = message.get("role")
        content = message.get("content")
        if role != expected_role:
            raise ValueError(
                f"{split}[{row_index}].source_prompt[{message_index}].role must be "
                f"{expected_role!r}, got {role!r}"
            )
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"{split}[{row_index}].source_prompt[{message_index}].content must be non-empty")
        normalized.append({"role": role, "content": content})
    return normalized


def _solution_sql(response: Any, *, split: str, row_index: int) -> str:
    if not isinstance(response, str):
        raise ValueError(f"{split}[{row_index}].response must be a string")
    match = STRICT_SOLUTION_PATTERN.fullmatch(response)
    if match is None:
        raise ValueError(f"{split}[{row_index}].response must be one terminal <solution> block")
    sql = match.group("sql").strip()
    if not sql or "<solution>" in sql or "</solution>" in sql:
        raise ValueError(f"{split}[{row_index}].response has empty or nested solution SQL")
    return sql


def _validate_relative_database_path(
    raw_path: Any,
    *,
    database_root: Path,
    split: str,
    row_index: int,
) -> str:
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError(f"{split}[{row_index}].extra_info.db_path must be non-empty")
    portable = PurePosixPath(raw_path)
    if portable.is_absolute() or ".." in portable.parts or "\\" in raw_path:
        raise ValueError(f"{split}[{row_index}].extra_info.db_path must be a contained relative POSIX path")
    if str(portable) != raw_path or raw_path in {"", "."}:
        raise ValueError(f"{split}[{row_index}].extra_info.db_path is not normalized: {raw_path!r}")

    candidate = database_root.joinpath(*portable.parts)
    try:
        resolved = candidate.resolve(strict=True)
    except FileNotFoundError as error:
        raise FileNotFoundError(f"{split}[{row_index}] database does not exist: {candidate}") from error
    try:
        resolved.relative_to(database_root)
    except ValueError as error:
        raise ValueError(f"{split}[{row_index}] database escapes --database-root: {resolved}") from error
    if not resolved.is_file():
        raise ValueError(f"{split}[{row_index}] database path is not a file: {resolved}")
    return raw_path


def derive_row(
    source_row: Mapping[str, Any],
    *,
    database_root: Path,
    split: str,
    row_index: int,
) -> dict[str, Any]:
    """Convert and validate one prepared direct row."""

    if source_row.get("protocol") != SOURCE_PROTOCOL_NAME:
        raise ValueError(
            f"{split}[{row_index}].protocol must be {SOURCE_PROTOCOL_NAME!r}, "
            f"got {source_row.get('protocol')!r}"
        )
    prompt = _normalize_initial_prompt(source_row.get("source_prompt"), split=split, row_index=row_index)
    response = source_row.get("response")
    response_sql = _solution_sql(response, split=split, row_index=row_index)

    extra_info = source_row.get("extra_info")
    reward_model = source_row.get("reward_model")
    if not isinstance(extra_info, Mapping):
        raise ValueError(f"{split}[{row_index}].extra_info must be a mapping")
    if not isinstance(reward_model, Mapping):
        raise ValueError(f"{split}[{row_index}].reward_model must be a mapping")
    db_path = _validate_relative_database_path(
        extra_info.get("db_path"), database_root=database_root, split=split, row_index=row_index
    )
    gt_sql = extra_info.get("gt_sql")
    ground_truth = reward_model.get("ground_truth")
    if not isinstance(gt_sql, str) or not gt_sql.strip():
        raise ValueError(f"{split}[{row_index}].extra_info.gt_sql must be non-empty")
    if response_sql != gt_sql.strip():
        raise ValueError(f"{split}[{row_index}].response SQL must match extra_info.gt_sql")
    if not isinstance(ground_truth, str) or ground_truth.strip() != gt_sql.strip():
        raise ValueError(f"{split}[{row_index}].reward_model.ground_truth must match extra_info.gt_sql")

    row = dict(source_row)
    row["prompt"] = prompt
    row["source_prompt"] = [dict(message) for message in prompt]
    row["messages"] = [dict(message) for message in prompt] + [
        {"role": "assistant", "content": response}
    ]
    row["extra_info"] = dict(extra_info)
    row["extra_info"]["db_path"] = db_path
    row["protocol"] = PROTOCOL_NAME
    row["agent_name"] = AGENT_NAME
    return row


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


def derive_split(
    source_path: Path,
    *,
    database_root: Path,
    split: str,
    max_prompt_characters: int | None,
    max_response_characters: int | None,
) -> tuple[pa.Table, dict[str, Any]]:
    if not source_path.is_file():
        raise FileNotFoundError(f"direct_v1 parquet does not exist: {source_path}")
    source_table = pq.read_table(source_path)
    missing = REQUIRED_COLUMNS.difference(source_table.column_names)
    if missing:
        raise ValueError(f"{source_path} is missing direct_v1 columns: {sorted(missing)}")
    if source_table.num_rows == 0:
        raise ValueError(f"direct_v1 parquet is empty: {source_path}")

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
    output_required = REQUIRED_COLUMNS | {"agent_name"}
    output_missing = output_required.difference(output_table.column_names)
    if output_missing:
        raise AssertionError(f"derived table is missing columns: {sorted(output_missing)}")
    stats = {
        "rows": len(rows),
        "unique_sample_ids": len(set(sample_ids)),
        "unique_database_paths": len({row["extra_info"]["db_path"] for row in rows}),
        "data_sources": dict(sorted(Counter(row["data_source"] for row in rows).items())),
        "agent_names": dict(sorted(Counter(row["agent_name"] for row in rows).items())),
        "prompt_characters": _length_summary(prompt_lengths),
        "response_characters": _length_summary(response_lengths),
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
        help="Root for validating relative db_path values; defaults to SOURCE_DIR/../databases.",
    )
    parser.add_argument(
        "--split",
        action="append",
        dest="split_specs",
        metavar="NAME=PARQUET_PATH",
        help="Input direct_v1 split; repeat as needed. Defaults to all standard SkySQL/Spider splits.",
    )
    parser.add_argument("--compression", choices=("zstd", "snappy", "gzip", "none"), default="zstd")
    parser.add_argument("--max-prompt-characters", type=int, default=None)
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
    database_root = (
        args.database_root if args.database_root is not None else source_dir.parent / "databases"
    ).resolve()
    if not database_root.is_dir():
        raise FileNotFoundError(f"database root does not exist: {database_root}")
    split_specs = _parse_split_specs(args.split_specs, source_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    resolved_specs: list[tuple[str, Path]] = []
    for split, source_path in split_specs:
        resolved_source = source_path.resolve()
        destination = (output_dir / f"{split}.parquet").resolve()
        if resolved_source == destination:
            raise ValueError(f"refusing to overwrite direct_v1 input for split {split}: {resolved_source}")
        resolved_specs.append((split, resolved_source))

    compression = None if args.compression == "none" else args.compression
    split_stats: dict[str, Any] = {}
    source_records: dict[str, Any] = {}
    output_records: dict[str, Any] = {}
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
        verification = pq.read_table(destination)
        if verification.num_rows != table.num_rows or verification.schema != table.schema:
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
        "source_protocol": SOURCE_PROTOCOL_NAME,
        "agent_name": AGENT_NAME,
        "contract": {
            "initial_prompt_roles": ["system", "user"],
            "online_trajectory": "(<think>...<sql>...<observation>...)*<solution>...</solution>",
            "response_format": "<solution>\\n{sql}\\n</solution>",
            "tools": True,
        },
        "database": {
            "path_mode": "relative",
            "database_root_at_preparation": str(database_root),
            "path_field": "extra_info.db_path",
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
    _atomic_write_json(manifest, output_dir / "manifest.json")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = run(args)
    except (FileNotFoundError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
