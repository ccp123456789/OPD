#!/usr/bin/env python3
"""Strictly audit Text-to-SQL student/teacher tokenizer compatibility.

The check compares every token-to-id entry, all special-token definitions and
ids, relevant model-config ids, and chat templates.  It also tokenizes prepared
``direct_v1`` parquet rows without truncation and fails when prompt, response,
or full-conversation limits are exceeded.

Both local Hugging Face directories and Hub model IDs are accepted.  Pass
``--local-files-only`` to resolve Hub IDs exclusively from the local cache.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.text2sql.protocol import ProtocolError, validate_training_row  # noqa: E402


DEFAULT_DATA_FILES = tuple(
    Path("data/skysql/direct_v1") / f"{split}.parquet"
    for split in (
        "train",
        "test",
        "test_spider_dev",
        "test_spider_test",
        "test_spider_dk",
        "test_spider_realistic",
        "test_spider_syn",
    )
)
SPECIAL_TOKEN_ATTRIBUTES = (
    "bos_token",
    "eos_token",
    "unk_token",
    "sep_token",
    "pad_token",
    "cls_token",
    "mask_token",
    "additional_special_tokens",
)
SPECIAL_TOKEN_ID_ATTRIBUTES = tuple(f"{name}_id" for name in SPECIAL_TOKEN_ATTRIBUTES[:-1]) + (
    "additional_special_tokens_ids",
)
CONFIG_TOKEN_ID_ATTRIBUTES = (
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
    "sep_token_id",
    "decoder_start_token_id",
)


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_jsonable(item) for item in value]

    # transformers.AddedToken is intentionally normalized without repr(),
    # whose details can vary across library versions.
    if hasattr(value, "content"):
        return {
            "content": str(value.content),
            "single_word": bool(getattr(value, "single_word", False)),
            "lstrip": bool(getattr(value, "lstrip", False)),
            "rstrip": bool(getattr(value, "rstrip", False)),
            "normalized": bool(getattr(value, "normalized", True)),
            "special": bool(getattr(value, "special", False)),
        }
    if hasattr(value, "tolist"):
        return _jsonable(value.tolist())
    return str(value)


def _vocab_digest(vocab: Mapping[str, int]) -> str:
    digest = hashlib.sha256()
    for token, token_id in sorted(vocab.items()):
        encoded = token.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
        digest.update(int(token_id).to_bytes(8, "big", signed=True))
    return digest.hexdigest()


def _special_token_snapshot(tokenizer: Any) -> dict[str, Any]:
    added_tokens = getattr(tokenizer, "added_tokens_decoder", {}) or {}
    return {
        "special_tokens_map": _jsonable(getattr(tokenizer, "special_tokens_map", {})),
        "special_tokens_map_extended": _jsonable(getattr(tokenizer, "special_tokens_map_extended", {})),
        "all_special_tokens": _jsonable(getattr(tokenizer, "all_special_tokens", [])),
        "all_special_ids": _jsonable(getattr(tokenizer, "all_special_ids", [])),
        "named_tokens": {name: _jsonable(getattr(tokenizer, name, None)) for name in SPECIAL_TOKEN_ATTRIBUTES},
        "named_token_ids": {name: _jsonable(getattr(tokenizer, name, None)) for name in SPECIAL_TOKEN_ID_ATTRIBUTES},
        "added_tokens_decoder": _jsonable(added_tokens),
    }


def _config_snapshot(config: Any) -> dict[str, Any]:
    return {
        "model_type": getattr(config, "model_type", None),
        "vocab_size": getattr(config, "vocab_size", None),
        "token_ids": {name: _jsonable(getattr(config, name, None)) for name in CONFIG_TOKEN_ID_ATTRIBUTES},
        "max_position_embeddings": getattr(config, "max_position_embeddings", None),
    }


def _first_items(values: Sequence[Any], limit: int) -> list[Any]:
    return list(values[:limit])


def compare_artifacts(
    student_tokenizer: Any,
    teacher_tokenizer: Any,
    student_config: Any,
    teacher_config: Any,
    *,
    difference_limit: int,
) -> dict[str, Any]:
    """Return an exact compatibility comparison with bounded diagnostics."""

    student_vocab = {str(token): int(token_id) for token, token_id in student_tokenizer.get_vocab().items()}
    teacher_vocab = {str(token): int(token_id) for token, token_id in teacher_tokenizer.get_vocab().items()}
    student_tokens = set(student_vocab)
    teacher_tokens = set(teacher_vocab)
    only_student = sorted(student_tokens - teacher_tokens)
    only_teacher = sorted(teacher_tokens - student_tokens)
    id_mismatches = sorted(
        (
            {"token": token, "student_id": student_vocab[token], "teacher_id": teacher_vocab[token]}
            for token in student_tokens & teacher_tokens
            if student_vocab[token] != teacher_vocab[token]
        ),
        key=lambda item: item["token"],
    )
    vocab_equal = not only_student and not only_teacher and not id_mismatches

    student_special = _special_token_snapshot(student_tokenizer)
    teacher_special = _special_token_snapshot(teacher_tokenizer)
    special_mismatch_fields = sorted(
        field
        for field in set(student_special) | set(teacher_special)
        if student_special.get(field) != teacher_special.get(field)
    )

    student_model = _config_snapshot(student_config)
    teacher_model = _config_snapshot(teacher_config)
    config_vocab_equal = student_model["vocab_size"] == teacher_model["vocab_size"]
    config_token_ids_equal = student_model["token_ids"] == teacher_model["token_ids"]
    chat_template_equal = _jsonable(getattr(student_tokenizer, "chat_template", None)) == _jsonable(
        getattr(teacher_tokenizer, "chat_template", None)
    )

    per_model_issues: list[str] = []
    for label, tokenizer, vocab, config_snapshot in (
        ("student", student_tokenizer, student_vocab, student_model),
        ("teacher", teacher_tokenizer, teacher_vocab, teacher_model),
    ):
        configured_vocab_size = config_snapshot["vocab_size"]
        max_token_id = max(vocab.values(), default=-1)
        if not isinstance(configured_vocab_size, int):
            per_model_issues.append(f"{label} config.vocab_size is not an integer")
        elif max_token_id >= configured_vocab_size:
            per_model_issues.append(
                f"{label} tokenizer max token id {max_token_id} is outside config.vocab_size={configured_vocab_size}"
            )
        tokenizer_length = len(tokenizer)
        if tokenizer_length != len(vocab):
            per_model_issues.append(
                f"{label} len(tokenizer)={tokenizer_length} differs from get_vocab() size={len(vocab)}"
            )

    compatible = (
        vocab_equal
        and not special_mismatch_fields
        and config_vocab_equal
        and config_token_ids_equal
        and chat_template_equal
        and not per_model_issues
    )
    return {
        "compatible": compatible,
        "vocabulary": {
            "equal": vocab_equal,
            "student_size": len(student_vocab),
            "teacher_size": len(teacher_vocab),
            "student_sha256": _vocab_digest(student_vocab),
            "teacher_sha256": _vocab_digest(teacher_vocab),
            "student_only_count": len(only_student),
            "teacher_only_count": len(only_teacher),
            "id_mismatch_count": len(id_mismatches),
            "student_only_examples": _first_items(only_student, difference_limit),
            "teacher_only_examples": _first_items(only_teacher, difference_limit),
            "id_mismatch_examples": _first_items(id_mismatches, difference_limit),
        },
        "special_tokens": {
            "equal": not special_mismatch_fields,
            "mismatch_fields": special_mismatch_fields,
            "student": student_special,
            "teacher": teacher_special,
        },
        "model_config": {
            "vocab_size_equal": config_vocab_equal,
            "token_ids_equal": config_token_ids_equal,
            "student": student_model,
            "teacher": teacher_model,
        },
        "chat_template": {
            "equal": chat_template_equal,
            "student_sha256": hashlib.sha256(
                json.dumps(_jsonable(getattr(student_tokenizer, "chat_template", None)), sort_keys=True).encode("utf-8")
            ).hexdigest(),
            "teacher_sha256": hashlib.sha256(
                json.dumps(_jsonable(getattr(teacher_tokenizer, "chat_template", None)), sort_keys=True).encode("utf-8")
            ).hexdigest(),
        },
        "tokenizer_classes": {
            "student": type(student_tokenizer).__name__,
            "teacher": type(teacher_tokenizer).__name__,
            "equal": type(student_tokenizer).__name__ == type(teacher_tokenizer).__name__,
        },
        "per_model_issues": per_model_issues,
    }


def _token_ids(value: Any, *, field: str) -> list[int]:
    if isinstance(value, Mapping) and "input_ids" in value:
        value = value["input_ids"]
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, tuple):
        value = list(value)
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
        value = value[0]
    if not isinstance(value, list) or any(
        isinstance(token_id, bool) or not isinstance(token_id, int) for token_id in value
    ):
        raise TypeError(f"{field} did not produce a flat list of integer token ids")
    return value


def _apply_chat_template(
    tokenizer: Any,
    messages: Sequence[Mapping[str, str]],
    *,
    generation_prompt: bool,
) -> list[int]:
    encoded = tokenizer.apply_chat_template(
        list(messages),
        tokenize=True,
        add_generation_prompt=generation_prompt,
    )
    return _token_ids(encoded, field="apply_chat_template")


def _encode_response(tokenizer: Any, response: str) -> list[int]:
    if hasattr(tokenizer, "encode"):
        return _token_ids(tokenizer.encode(response, add_special_tokens=False), field="tokenizer.encode")
    encoded = tokenizer(response, add_special_tokens=False)
    return _token_ids(encoded, field="tokenizer response encoding")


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


def _row_identifier(row: Mapping[str, Any], row_index: int) -> str:
    sample_id = row.get("sample_id")
    return sample_id if isinstance(sample_id, str) and sample_id else str(row_index)


def audit_data_file(
    data_path: Path,
    tokenizer: Any,
    *,
    max_prompt_tokens: int,
    max_response_tokens: int,
    max_total_tokens: int,
    sample_limit: int | None,
    violation_limit: int,
) -> dict[str, Any]:
    """Tokenize and validate every selected direct_v1 row without truncation."""

    if not data_path.is_file():
        raise FileNotFoundError(f"prepared data does not exist: {data_path}")
    table = pq.read_table(data_path)
    required = {"prompt", "response", "messages", "protocol", "extra_info", "reward_model", "source_prompt"}
    missing = required.difference(table.column_names)
    if missing:
        raise ValueError(f"{data_path} is missing direct_v1 columns: {sorted(missing)}")

    rows = table.to_pylist()
    if sample_limit is not None:
        rows = rows[:sample_limit]
    if not rows:
        raise ValueError(f"no rows selected from {data_path}")

    prompt_lengths: list[int] = []
    response_content_lengths: list[int] = []
    continuation_lengths: list[int] = []
    total_lengths: list[int] = []
    violations: list[dict[str, Any]] = []
    prefix_mismatch_count = 0
    longest: list[dict[str, Any]] = []

    for row_index, row in enumerate(rows):
        try:
            validate_training_row(row)
        except ProtocolError as error:
            raise ValueError(f"{data_path}[{row_index}] protocol error: {error}") from error

        prompt_ids = _apply_chat_template(tokenizer, row["prompt"], generation_prompt=True)
        full_ids = _apply_chat_template(tokenizer, row["messages"], generation_prompt=False)
        response_ids = _encode_response(tokenizer, row["response"])
        is_prefix = len(full_ids) >= len(prompt_ids) and full_ids[: len(prompt_ids)] == prompt_ids
        if not is_prefix:
            prefix_mismatch_count += 1
            continuation_length = len(response_ids)
        else:
            continuation_length = len(full_ids) - len(prompt_ids)

        prompt_length = len(prompt_ids)
        response_content_length = len(response_ids)
        total_length = len(full_ids)
        prompt_lengths.append(prompt_length)
        response_content_lengths.append(response_content_length)
        continuation_lengths.append(continuation_length)
        total_lengths.append(total_length)

        identifier = _row_identifier(row, row_index)
        exceeded: list[str] = []
        if prompt_length > max_prompt_tokens:
            exceeded.append("prompt")
        if continuation_length > max_response_tokens:
            exceeded.append("response")
        if total_length > max_total_tokens:
            exceeded.append("total")
        if not is_prefix:
            exceeded.append("chat_prefix")
        record = {
            "sample_id": identifier,
            "prompt_tokens": prompt_length,
            "response_content_tokens": response_content_length,
            "assistant_continuation_tokens": continuation_length,
            "total_tokens": total_length,
        }
        if exceeded and len(violations) < violation_limit:
            violations.append({**record, "violations": exceeded})
        longest.append(record)

    longest.sort(key=lambda record: (record["total_tokens"], record["prompt_tokens"]), reverse=True)
    violation_count = sum(
        prompt > max_prompt_tokens or continuation > max_response_tokens or total > max_total_tokens
        for prompt, continuation, total in zip(prompt_lengths, continuation_lengths, total_lengths)
    )
    # A chat-prefix mismatch is a consistency failure even if its token counts
    # happen to remain below all configured limits.
    passed = violation_count == 0 and prefix_mismatch_count == 0
    return {
        "path": str(data_path.resolve()),
        "rows_in_file": table.num_rows,
        "rows_audited": len(rows),
        "passed": passed,
        "limits": {
            "max_prompt_tokens": max_prompt_tokens,
            "max_response_tokens": max_response_tokens,
            "max_total_tokens": max_total_tokens,
        },
        "lengths": {
            "prompt": _length_summary(prompt_lengths),
            "response_content": _length_summary(response_content_lengths),
            "assistant_continuation": _length_summary(continuation_lengths),
            "total": _length_summary(total_lengths),
        },
        "length_violation_count": violation_count,
        "chat_prefix_mismatch_count": prefix_mismatch_count,
        "violation_examples": violations,
        "longest_examples": longest[:violation_limit],
    }


def _load_hf_artifact(
    reference: str,
    *,
    revision: str | None,
    trust_remote_code: bool,
    local_files_only: bool,
    use_fast: bool,
) -> tuple[Any, Any]:
    try:
        from transformers import AutoConfig, AutoTokenizer
    except ImportError as error:
        raise RuntimeError("transformers is required; install the project SFT/verl dependencies first") from error

    kwargs: dict[str, Any] = {
        "trust_remote_code": trust_remote_code,
        "local_files_only": local_files_only,
    }
    if revision is not None:
        kwargs["revision"] = revision
    tokenizer = AutoTokenizer.from_pretrained(reference, use_fast=use_fast, **kwargs)
    config = AutoConfig.from_pretrained(reference, **kwargs)
    return tokenizer, config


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
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", required=True, help="Student HF directory or Hub model ID")
    parser.add_argument("--teacher", required=True, help="Teacher HF directory or Hub model ID")
    parser.add_argument("--student-revision", default=None)
    parser.add_argument("--teacher-revision", default=None)
    parser.add_argument("--data", type=Path, action="append", default=None, help="direct_v1 parquet; repeat as needed")
    parser.add_argument("--max-prompt-tokens", type=int, default=8192)
    parser.add_argument("--max-response-tokens", type=int, default=2048)
    parser.add_argument(
        "--max-total-tokens",
        type=int,
        default=None,
        help="Defaults to --max-prompt-tokens + --max-response-tokens.",
    )
    parser.add_argument("--sample-limit", type=int, default=None, help="Debug-only row limit per parquet")
    parser.add_argument("--difference-limit", type=int, default=20)
    parser.add_argument("--violation-limit", type=int, default=20)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Disable Hub downloads; Hub IDs must already exist in the local HF cache.",
    )
    parser.add_argument("--use-slow-tokenizer", action="store_true")
    parser.add_argument(
        "--allow-config-vocab-mismatch",
        action="store_true",
        help=(
            "Pass when tokenizer vocab/chat_template match but config.json vocab_size "
            "differs only by embedding padding (e.g. Qwen2.5-Coder-3B 151936 vs 7B 152064)."
        ),
    )
    parser.add_argument("--report", type=Path, default=None, help="Optional atomically written JSON report")
    args = parser.parse_args(argv)

    for option in ("max_prompt_tokens", "max_response_tokens", "difference_limit", "violation_limit"):
        if getattr(args, option) <= 0:
            parser.error(f"--{option.replace('_', '-')} must be positive")
    if args.max_total_tokens is None:
        args.max_total_tokens = args.max_prompt_tokens + args.max_response_tokens
    elif args.max_total_tokens <= 0:
        parser.error("--max-total-tokens must be positive")
    if args.max_total_tokens < max(args.max_prompt_tokens, args.max_response_tokens):
        parser.error("--max-total-tokens cannot be smaller than the prompt or response limit")
    if args.sample_limit is not None and args.sample_limit <= 0:
        parser.error("--sample-limit must be positive")
    if args.data is None:
        args.data = list(DEFAULT_DATA_FILES)
    return args


def run(args: argparse.Namespace) -> dict[str, Any]:
    student_tokenizer, student_config = _load_hf_artifact(
        args.student,
        revision=args.student_revision,
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_files_only,
        use_fast=not args.use_slow_tokenizer,
    )
    teacher_tokenizer, teacher_config = _load_hf_artifact(
        args.teacher,
        revision=args.teacher_revision,
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_files_only,
        use_fast=not args.use_slow_tokenizer,
    )
    compatibility = compare_artifacts(
        student_tokenizer,
        teacher_tokenizer,
        student_config,
        teacher_config,
        difference_limit=args.difference_limit,
    )
    data_audits = [
        audit_data_file(
            data_path.resolve(),
            student_tokenizer,
            max_prompt_tokens=args.max_prompt_tokens,
            max_response_tokens=args.max_response_tokens,
            max_total_tokens=args.max_total_tokens,
            sample_limit=args.sample_limit,
            violation_limit=args.violation_limit,
        )
        for data_path in args.data
    ]
    compatible = bool(compatibility["compatible"])
    allowed_config_vocab_mismatch = False
    if (
        args.allow_config_vocab_mismatch
        and not compatible
        and compatibility["vocabulary"]["equal"]
        and compatibility["special_tokens"]["equal"]
        and compatibility["chat_template"]["equal"]
        and compatibility["model_config"]["token_ids_equal"]
        and not compatibility["per_model_issues"]
        and not compatibility["model_config"]["vocab_size_equal"]
    ):
        # Tokenizer space matches; only HF config embedding padding differs.
        compatible = True
        allowed_config_vocab_mismatch = True
        compatibility = dict(compatibility)
        compatibility["compatible"] = True
        compatibility["allowed_config_vocab_mismatch"] = True
    passed = compatible and all(audit["passed"] for audit in data_audits)
    return {
        "schema_version": 1,
        "passed": passed,
        "student": args.student,
        "teacher": args.teacher,
        "offline": bool(args.local_files_only),
        "allow_config_vocab_mismatch": bool(args.allow_config_vocab_mismatch),
        "allowed_config_vocab_mismatch": allowed_config_vocab_mismatch,
        "compatibility": compatibility,
        "data_audits": data_audits,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = run(args)
        if args.report is not None:
            _atomic_write_json(report, args.report.resolve())
    except (FileNotFoundError, OSError, RuntimeError, TypeError, ValueError, ProtocolError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
