#!/usr/bin/env python3
"""Generate and score deterministic Text-to-SQL predictions.

The GPU-only dependency (vLLM) is imported lazily by the ``generate`` and
``run`` subcommands.  The ``score`` and ``select-best`` subcommands therefore
work in a CPU-only environment and share exactly the same SQLite executor as
GRPO training.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATABASE_ROOT = PROJECT_ROOT / "data" / "skysql" / "databases"
DEFAULT_REWARD_MODULE = (
    PROJECT_ROOT / "verl" / "verl" / "utils" / "reward_score" / "text2sql_execution.py"
)

PROTOCOLS = {
    "direct_v1": {
        "data_dir": PROJECT_ROOT / "data" / "skysql" / "direct_v1",
        "reward_function": "compute_score",
        "default_max_tokens": 1024,
    },
    "agent_v1": {
        "data_dir": PROJECT_ROOT / "data" / "skysql" / "agent_v1",
        "reward_function": "compute_score_multiturn",
        "default_max_tokens": 4096,
    },
}

SPLIT_FILES = {
    "dev": "test_spider_dev.parquet",
    "test": "test_spider_test.parquet",
    "dk": "test_spider_dk.parquet",
    "realistic": "test_spider_realistic.parquet",
    "syn": "test_spider_syn.parquet",
}


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Cannot JSON serialize {type(value).__name__}")


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, default=_json_default)
        stream.write("\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_splits(raw: str) -> list[str]:
    values = [part.strip() for part in raw.split(",") if part.strip()]
    unknown = sorted(set(values).difference(SPLIT_FILES))
    if unknown:
        raise argparse.ArgumentTypeError(
            f"Unknown split(s) {unknown}; choose from {sorted(SPLIT_FILES)}"
        )
    if not values:
        raise argparse.ArgumentTypeError("At least one split is required")
    return values


def model_slug(model_path: str) -> str:
    stripped = model_path.rstrip("/")
    leaf = Path(stripped).name or "model"
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", leaf).strip("-") or "model"


def load_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing Text-to-SQL parquet: {path}. Prepare the selected protocol dataset first."
        )
    table = pq.read_table(path)
    required = {"data_source", "prompt", "extra_info", "reward_model"}
    missing = required.difference(table.column_names)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return table.to_pylist()


def validate_dataset_rows(
    rows: Sequence[Mapping[str, Any]], protocol: str, path: Path
) -> None:
    mismatched_protocols = []
    mismatched_agents = []
    for position, row in enumerate(rows):
        if row.get("protocol") != protocol:
            mismatched_protocols.append((position, row.get("protocol")))
        if protocol == "agent_v1" and row.get("agent_name") != "skysql_agent":
            mismatched_agents.append((position, row.get("agent_name")))
    if mismatched_protocols:
        raise ValueError(
            f"{path} does not match --protocol {protocol}; first row/protocol values: "
            f"{mismatched_protocols[:10]}"
        )
    if mismatched_agents:
        raise ValueError(
            f"{path} contains invalid agent_name values for agent_v1; first values: "
            f"{mismatched_agents[:10]}"
        )


def row_id(row: Mapping[str, Any]) -> int:
    extra_info = row.get("extra_info") or {}
    if "index" not in extra_info:
        raise ValueError("Dataset row is missing extra_info.index")
    return int(extra_info["index"])


def normalize_chat(raw_prompt: Any) -> list[dict[str, str]]:
    if hasattr(raw_prompt, "tolist"):
        raw_prompt = raw_prompt.tolist()
    if not isinstance(raw_prompt, (list, tuple)) or not raw_prompt:
        raise ValueError(f"Expected a non-empty chat prompt, got {type(raw_prompt).__name__}")
    messages = []
    for message in raw_prompt:
        if hasattr(message, "as_py"):
            message = message.as_py()
        if not isinstance(message, Mapping):
            raise ValueError(f"Invalid chat message: {message!r}")
        role = str(message.get("role", ""))
        content = str(message.get("content", ""))
        if role not in {"system", "user", "assistant"} or not content:
            raise ValueError(f"Invalid chat message: {message!r}")
        messages.append({"role": role, "content": content})
    if messages[-1]["role"] == "assistant":
        raise ValueError("Evaluation prompt must not end with an assistant response")
    return messages


def load_existing_predictions(path: Path) -> tuple[dict[int, dict[str, Any]], int]:
    records: dict[int, dict[str, Any]] = {}
    duplicates = 0
    if not path.exists():
        return records, duplicates
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                index = int(record["index"])
            except Exception as exc:
                raise ValueError(f"Invalid JSONL record at {path}:{line_number}: {exc}") from exc
            if index in records:
                duplicates += 1
            records[index] = record
    return records, duplicates


def validate_prediction_protocol(
    records: Mapping[int, Mapping[str, Any]], protocol: str, path: Path
) -> None:
    """Prevent one JSONL from silently mixing direct and agent trajectories."""

    mismatches = []
    missing = []
    for index, record in records.items():
        recorded_protocol = record.get("protocol")
        if recorded_protocol is None:
            missing.append(index)
        elif recorded_protocol != protocol:
            mismatches.append((index, recorded_protocol))
    if mismatches:
        raise ValueError(
            f"{path} contains predictions for a different protocol; first values: {mismatches[:10]}"
        )
    # Legacy direct-v1 JSONL files predate the protocol field and remain
    # scoreable. Agent trajectories must always be explicit because scoring a
    # one-shot response as a multi-turn transcript would be misleading.
    if protocol == "agent_v1" and missing:
        raise ValueError(
            f"{path} contains {len(missing)} prediction(s) without protocol metadata; "
            "refusing to treat them as agent_v1"
        )


def append_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, default=_json_default))
            stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _load_reward_function(module_path: Path, protocol: str = "direct_v1"):
    if not module_path.is_file():
        raise FileNotFoundError(f"Text-to-SQL reward module does not exist: {module_path}")
    module_name = f"opd_text2sql_reward_{hashlib.sha1(str(module_path).encode()).hexdigest()[:10]}"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import reward module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    function_name = str(PROTOCOLS[protocol]["reward_function"])
    try:
        return getattr(module, function_name)
    except AttributeError as exc:
        raise AttributeError(f"{module_path} does not define {function_name}") from exc


def _score_one(
    compute_score,
    row: Mapping[str, Any],
    response: str,
    database_root: Path,
    timeout_ms: int,
    empty_gold_policy: str,
) -> dict[str, Any]:
    extra_info = dict(row.get("extra_info") or {})
    reward_model = row.get("reward_model") or {}
    ground_truth = str(reward_model.get("ground_truth") or extra_info.get("gt_sql") or "")
    result = compute_score(
        data_source=str(row.get("data_source", "text2sql")),
        solution_str=response,
        ground_truth=ground_truth,
        extra_info=extra_info,
        database_root=str(database_root),
        timeout_ms=timeout_ms,
        empty_gold_policy=empty_gold_policy,
        require_solution_tag=True,
    )
    if not isinstance(result, Mapping) or "score" not in result:
        raise TypeError("Text-to-SQL compute_score must return a mapping containing 'score'")
    return dict(result)


def _empty_result(error_type: str) -> dict[str, Any]:
    return {
        "score": 0.0,
        "acc": 0.0,
        "format_correct": 0.0,
        "pred_sql_valid": 0.0,
        "gold_sql_valid": 0.0,
        "gold_empty": 0.0,
        "reward_valid": 0.0,
        "order_sensitive": 0.0,
        "error_type": error_type,
        "pred_sql": "",
    }


class MetricAccumulator:
    def __init__(self) -> None:
        self.total = 0
        self.present = 0
        self.safe_correct = 0.0
        self.raw_correct = 0.0
        self.nonempty_total = 0
        self.nonempty_correct = 0.0
        self.format_correct = 0.0
        self.pred_sql_valid = 0.0
        self.gold_sql_valid = 0.0
        self.gold_empty = 0.0
        self.reward_valid = 0.0
        self.order_sensitive = 0.0
        self.errors: Counter[str] = Counter()

    def add(self, safe: Mapping[str, Any], raw: Mapping[str, Any], present: bool) -> None:
        self.total += 1
        self.present += int(present)
        self.safe_correct += float(safe.get("score", 0.0))
        self.raw_correct += float(raw.get("score", 0.0))
        gold_empty = bool(safe.get("gold_empty", 0.0))
        if not gold_empty:
            self.nonempty_total += 1
            self.nonempty_correct += float(safe.get("score", 0.0))
        self.format_correct += float(safe.get("format_correct", 0.0))
        self.pred_sql_valid += float(safe.get("pred_sql_valid", 0.0))
        self.gold_sql_valid += float(safe.get("gold_sql_valid", 0.0))
        self.gold_empty += float(safe.get("gold_empty", 0.0))
        self.reward_valid += float(safe.get("reward_valid", 0.0))
        self.order_sensitive += float(safe.get("order_sensitive", 0.0))
        error_type = str(safe.get("error_type", "") or "ok")
        self.errors[error_type] += 1

    @staticmethod
    def _ratio(numerator: float, denominator: int) -> float | None:
        return numerator / denominator if denominator else None

    def summary(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "predictions_present": self.present,
            "missing_predictions": self.total - self.present,
            "safe_correct": self.safe_correct,
            "safe_ex": self._ratio(self.safe_correct, self.total),
            "raw_correct": self.raw_correct,
            "raw_ex": self._ratio(self.raw_correct, self.total),
            "nonempty_total": self.nonempty_total,
            "nonempty_correct": self.nonempty_correct,
            "nonempty_ex": self._ratio(self.nonempty_correct, self.nonempty_total),
            "format_rate": self._ratio(self.format_correct, self.total),
            "sql_valid_rate": self._ratio(self.pred_sql_valid, self.total),
            "gold_sql_valid": int(self.gold_sql_valid),
            "gold_empty": int(self.gold_empty),
            "reward_valid": int(self.reward_valid),
            "order_sensitive": int(self.order_sensitive),
            "errors": dict(sorted(self.errors.items())),
        }


class AgentMetricAccumulator:
    def __init__(self) -> None:
        self.observed = 0
        self.tool_calls = 0.0
        self.num_turns = 0.0
        self.successful_tool_calls = 0.0
        self.failed_tool_calls = 0.0
        self.total_latency_seconds = 0.0
        self.generation_latency_seconds = 0.0
        self.tool_latency_seconds = 0.0
        self.max_tool_calls = 0.0
        self.max_num_turns = 0.0
        self.terminations: Counter[str] = Counter()

    def add(self, metrics: Any) -> None:
        if not isinstance(metrics, Mapping):
            return
        self.observed += 1
        tool_calls = float(metrics.get("tool_calls", 0.0))
        num_turns = float(metrics.get("num_turns", 0.0))
        self.tool_calls += tool_calls
        self.num_turns += num_turns
        self.successful_tool_calls += float(metrics.get("successful_tool_calls", 0.0))
        self.failed_tool_calls += float(metrics.get("failed_tool_calls", 0.0))
        self.total_latency_seconds += float(metrics.get("total_latency_seconds", 0.0))
        self.generation_latency_seconds += float(metrics.get("generation_latency_seconds", 0.0))
        self.tool_latency_seconds += float(metrics.get("tool_latency_seconds", 0.0))
        self.max_tool_calls = max(self.max_tool_calls, tool_calls)
        self.max_num_turns = max(self.max_num_turns, num_turns)
        self.terminations[str(metrics.get("termination_reason", "unknown"))] += 1

    def summary(self) -> dict[str, Any]:
        denominator = self.observed

        def mean(value: float) -> float | None:
            return value / denominator if denominator else None

        return {
            "records_observed": denominator,
            "mean_tool_calls": mean(self.tool_calls),
            "max_tool_calls": self.max_tool_calls if denominator else None,
            "mean_num_turns": mean(self.num_turns),
            "max_num_turns": self.max_num_turns if denominator else None,
            "successful_tool_calls": self.successful_tool_calls,
            "failed_tool_calls": self.failed_tool_calls,
            "mean_generation_latency_seconds": mean(self.generation_latency_seconds),
            "mean_tool_latency_seconds": mean(self.tool_latency_seconds),
            "mean_total_latency_seconds": mean(self.total_latency_seconds),
            "termination_reasons": dict(sorted(self.terminations.items())),
        }


def score_split(
    split: str,
    data_path: Path,
    predictions_path: Path,
    output_dir: Path,
    compute_score,
    database_root: Path,
    timeout_ms: int,
    safe_empty_policy: str,
    raw_empty_policy: str,
    fail_on_missing: bool,
    protocol: str = "direct_v1",
    max_samples: int = -1,
) -> dict[str, Any]:
    rows = load_rows(data_path)
    validate_dataset_rows(rows, protocol, data_path)
    if max_samples > 0:
        rows = rows[:max_samples]
    predictions, duplicates = load_existing_predictions(predictions_path)
    validate_prediction_protocol(predictions, protocol, predictions_path)
    expected_ids = {row_id(row) for row in rows}
    unknown_ids = sorted(set(predictions).difference(expected_ids))
    if duplicates:
        raise ValueError(f"{predictions_path} contains {duplicates} duplicate prediction id(s)")
    if unknown_ids:
        raise ValueError(f"{predictions_path} contains unknown ids, first values: {unknown_ids[:10]}")

    aggregate = MetricAccumulator()
    agent_aggregate = AgentMetricAccumulator()
    by_source: dict[str, MetricAccumulator] = defaultdict(MetricAccumulator)
    details_path = output_dir / f"{split}.details.jsonl"
    temporary_details = details_path.with_suffix(details_path.suffix + ".tmp")
    missing_ids = []

    output_dir.mkdir(parents=True, exist_ok=True)
    with temporary_details.open("w", encoding="utf-8") as stream:
        for row in rows:
            index = row_id(row)
            prediction = predictions.get(index)
            present = prediction is not None
            if present:
                response = str(prediction.get("response", ""))
                agent_metrics = prediction.get("agent_metrics")
                agent_aggregate.add(agent_metrics)
                safe = _score_one(
                    compute_score, row, response, database_root, timeout_ms, safe_empty_policy
                )
                raw = _score_one(
                    compute_score, row, response, database_root, timeout_ms, raw_empty_policy
                )
            else:
                missing_ids.append(index)
                response = ""
                safe = _empty_result("missing_prediction")
                raw = dict(safe)
                agent_metrics = None

            source = str(row.get("data_source", split))
            aggregate.add(safe, raw, present)
            by_source[source].add(safe, raw, present)
            detail = {
                "protocol": protocol,
                "split": split,
                "index": index,
                "data_source": source,
                "db_id": str((row.get("extra_info") or {}).get("db_id", "")),
                "response": response,
                "agent_metrics": agent_metrics,
                "safe": safe,
                "raw": raw,
            }
            stream.write(json.dumps(detail, ensure_ascii=False, default=_json_default) + "\n")
    temporary_details.replace(details_path)

    if fail_on_missing and missing_ids:
        raise ValueError(
            f"{predictions_path} is missing {len(missing_ids)} predictions; first ids: {missing_ids[:10]}"
        )

    return {
        "protocol": protocol,
        "split": split,
        "data_file": str(data_path.resolve()),
        "data_sha256": sha256(data_path),
        "predictions_file": str(predictions_path.resolve()),
        "safe_empty_policy": safe_empty_policy,
        "raw_empty_policy": raw_empty_policy,
        "overall": aggregate.summary(),
        "agent_metrics": agent_aggregate.summary() if protocol == "agent_v1" else None,
        "by_data_source": {name: metrics.summary() for name, metrics in sorted(by_source.items())},
    }


def command_score(args: argparse.Namespace) -> Path:
    compute_score = _load_reward_function(args.reward_module.resolve(), args.protocol)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries = {}
    started = time.time()
    for split in args.splits:
        data_path = args.data_dir / SPLIT_FILES[split]
        predictions_path = args.predictions_dir / f"{split}.jsonl"
        summaries[split] = score_split(
            split=split,
            data_path=data_path,
            predictions_path=predictions_path,
            output_dir=args.output_dir,
            compute_score=compute_score,
            database_root=args.database_root.resolve(),
            timeout_ms=args.timeout_ms,
            safe_empty_policy=args.safe_empty_policy,
            raw_empty_policy=args.raw_empty_policy,
            fail_on_missing=args.fail_on_missing,
            protocol=args.protocol,
            max_samples=args.max_samples,
        )

    payload = {
        "schema_version": 2,
        "protocol": args.protocol,
        "max_samples": args.max_samples,
        "created_at_unix": time.time(),
        "elapsed_seconds": time.time() - started,
        "reward_module": str(args.reward_module.resolve()),
        "database_root": str(args.database_root.resolve()),
        "splits": summaries,
    }
    summary_path = args.output_dir / "summary.json"
    atomic_write_json(summary_path, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default))
    return summary_path


def _load_agent_helpers():
    """Load the exact text protocol and SQLite executor used during training."""

    project_root = str(PROJECT_ROOT)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    try:
        return importlib.import_module("experiments.text2sql.agent.skysql_agent_loop")
    except ImportError as exc:
        raise RuntimeError(
            "agent_v1 evaluation requires the vendored VeRL environment so it can reuse "
            "experiments.text2sql.agent.skysql_agent_loop"
        ) from exc


@dataclass
class _AgentEvalState:
    row: Mapping[str, Any]
    prompt_ids: list[int]
    started_at: float
    response: str = ""
    response_ids: list[int] = field(default_factory=list)
    assistant_turns: int = 0
    tool_calls: int = 0
    successful_tool_calls: int = 0
    failed_tool_calls: int = 0
    generation_latency_seconds: float = 0.0
    tool_latency_seconds: float = 0.0
    termination_reason: str = "assistant_turn_limit"
    tool_call_limit_reached: bool = False
    done: bool = False


def _encode_length(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def _generated_text_and_ids(output: Any, tokenizer) -> tuple[str, list[int]]:
    candidates = getattr(output, "outputs", None)
    if not candidates:
        raise RuntimeError("vLLM returned a request without a completion candidate")
    candidate = candidates[0]
    text = str(getattr(candidate, "text", ""))
    token_ids = getattr(candidate, "token_ids", None)
    generated_ids = (
        list(token_ids)
        if token_ids is not None
        else list(tokenizer.encode(text, add_special_tokens=False))
    )
    return text, generated_ids


def _agent_sampling_params(SamplingParams, args: argparse.Namespace, max_tokens: int, helpers):
    return SamplingParams(
        temperature=0.0,
        top_p=1.0,
        n=1,
        max_tokens=max_tokens,
        seed=args.seed,
        stop=[helpers.SQL_CLOSE, helpers.SOLUTION_CLOSE],
        include_stop_str_in_output=True,
    )


def _missing_database_observation(helpers, remaining_tool_calls: int, max_result_bytes: int) -> str:
    return helpers._fit_payload_to_bytes(
        {
            "error": "database_path_missing",
            "ok": False,
            "remaining_tool_calls": remaining_tool_calls,
        },
        max_result_bytes,
    )


def _run_agent_batch(
    *,
    llm,
    tokenizer,
    SamplingParams,
    rows: Sequence[Mapping[str, Any]],
    args: argparse.Namespace,
    split: str,
    helpers=None,
) -> list[dict[str, Any]]:
    """Run a batched greedy SkySQL loop and return one terminal trajectory per row."""

    helpers = helpers or _load_agent_helpers()
    states = []
    for row in rows:
        prompt_ids = tokenizer.apply_chat_template(
            normalize_chat(row["prompt"]),
            tokenize=True,
            add_generation_prompt=True,
        )
        if hasattr(prompt_ids, "tolist"):
            prompt_ids = prompt_ids.tolist()
        if not isinstance(prompt_ids, list) or not all(isinstance(token, int) for token in prompt_ids):
            raise TypeError("tokenizer.apply_chat_template(..., tokenize=True) must return token ids")
        state = _AgentEvalState(
            row=row,
            prompt_ids=prompt_ids,
            started_at=time.monotonic(),
        )
        if len(prompt_ids) >= args.max_model_len:
            state.termination_reason = "prompt_exceeds_model_length"
            state.done = True
        states.append(state)

    # Five tool calls permit at most six assistant generations: five SQL
    # actions followed by one terminal solution. SamplingParams are per
    # request because observations make each remaining context budget differ.
    for _ in range(args.max_tool_calls + 1):
        active = []
        prompts = []
        sampling_params = []
        for state in states:
            if state.done:
                continue
            remaining_response = args.max_tokens - len(state.response_ids)
            remaining_context = args.max_model_len - len(state.prompt_ids) - len(state.response_ids)
            remaining = min(remaining_response, remaining_context)
            if remaining <= 0:
                state.termination_reason = "response_length"
                state.done = True
                continue
            active.append(state)
            # Match training exactly: generated token IDs and separately
            # encoded observation IDs are appended without decoding and
            # re-tokenizing across BPE boundaries.
            prompts.append({"prompt_token_ids": state.prompt_ids + state.response_ids})
            sampling_params.append(_agent_sampling_params(SamplingParams, args, remaining, helpers))

        if not active:
            break
        generation_started = time.monotonic()
        outputs = llm.generate(prompts, sampling_params, use_tqdm=False)
        generation_elapsed = time.monotonic() - generation_started
        if len(outputs) != len(active):
            raise RuntimeError(
                f"vLLM returned {len(outputs)} outputs for {len(active)} active agent trajectories"
            )

        sql_states: list[tuple[_AgentEvalState, str, int]] = []
        for state, output in zip(active, outputs):
            state.generation_latency_seconds += generation_elapsed
            generation, generated_ids = _generated_text_and_ids(output, tokenizer)
            if not generation or not generated_ids:
                state.termination_reason = "empty_generation"
                state.done = True
                continue
            state.response += generation
            state.response_ids.extend(generated_ids)
            state.assistant_turns += 1

            action = helpers._extract_action(generation)
            if action is None:
                state.termination_reason = "missing_complete_action_tag"
                state.done = True
                continue
            action_kind, sql = action
            if action_kind == "solution":
                state.termination_reason = "solution"
                state.done = True
                continue
            if state.tool_calls >= args.max_tool_calls:
                state.tool_call_limit_reached = True
                state.termination_reason = "tool_call_limit"
                state.done = True
                continue

            state.tool_calls += 1
            sql_states.append((state, sql, args.max_tool_calls - state.tool_calls))

        if not sql_states:
            continue

        tool_started = time.monotonic()

        def execute(item: tuple[_AgentEvalState, str, int]) -> tuple[str, bool]:
            state, sql, remaining_tool_calls = item
            extra_info = state.row.get("extra_info") or {}
            db_path = extra_info.get("db_path")
            if not isinstance(db_path, (str, Path)) or not str(db_path).strip():
                return (
                    _missing_database_observation(
                        helpers, remaining_tool_calls, args.max_result_bytes
                    ),
                    False,
                )
            return helpers._execute_readonly_sql(
                sql,
                db_path=db_path,
                database_root=args.database_root,
                timeout_ms=args.timeout_ms,
                max_result_rows=args.max_result_rows,
                max_result_bytes=args.max_result_bytes,
                max_sql_bytes=args.max_sql_bytes,
                remaining_tool_calls=remaining_tool_calls,
            )

        worker_count = min(args.tool_workers, len(sql_states))
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            observations = list(executor.map(execute, sql_states))
        tool_elapsed = time.monotonic() - tool_started

        for (state, _sql, _remaining), (observation_json, succeeded) in zip(
            sql_states, observations
        ):
            state.tool_latency_seconds += tool_elapsed
            state.successful_tool_calls += int(succeeded)
            state.failed_tool_calls += int(not succeeded)
            observation = (
                f"\n{helpers.OBSERVATION_OPEN}{observation_json}"
                f"{helpers.OBSERVATION_CLOSE}\n"
            )
            observation_ids = list(tokenizer.encode(observation, add_special_tokens=False))
            remaining_response = args.max_tokens - len(state.response_ids)
            remaining_context = args.max_model_len - len(state.prompt_ids) - len(state.response_ids)
            if len(observation_ids) > min(remaining_response, remaining_context):
                state.termination_reason = "observation_exceeds_response_length"
                state.done = True
                continue
            state.response += observation
            state.response_ids.extend(observation_ids)

    for state in states:
        if not state.done:
            state.termination_reason = "assistant_turn_limit"
            state.done = True

    records = []
    finished_at = time.monotonic()
    for state in states:
        extra_info = state.row.get("extra_info") or {}
        records.append(
            {
                "schema_version": 2,
                "protocol": "agent_v1",
                "split": split,
                "index": row_id(state.row),
                "data_source": str(state.row["data_source"]),
                "db_id": str(extra_info.get("db_id", "")),
                "response": state.response,
                "agent_metrics": {
                    "assistant_turns": state.assistant_turns,
                    "failed_tool_calls": state.failed_tool_calls,
                    "generation_latency_seconds": state.generation_latency_seconds,
                    "num_turns": 1 + state.assistant_turns + state.tool_calls,
                    "response_tokens": len(state.response_ids),
                    "successful_tool_calls": state.successful_tool_calls,
                    "termination_reason": state.termination_reason,
                    "tool_call_limit_reached": int(state.tool_call_limit_reached),
                    "tool_calls": state.tool_calls,
                    "tool_latency_seconds": state.tool_latency_seconds,
                    "total_latency_seconds": finished_at - state.started_at,
                },
            }
        )
    return records


def command_generate(args: argparse.Namespace) -> Path:
    try:
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        raise RuntimeError(
            "vLLM is required only for generation. Install the OPD/verl GPU environment on the training host."
        ) from exc

    run_name = args.run_name or model_slug(args.model)
    predictions_dir = args.output_dir / run_name / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)

    data_identity = {
        split: {
            "file": str((args.data_dir / SPLIT_FILES[split]).resolve()),
            "sha256": sha256(args.data_dir / SPLIT_FILES[split]),
        }
        for split in args.splits
    }
    agent_identity = None
    if args.protocol == "agent_v1":
        agent_identity = {
            "max_tool_calls": args.max_tool_calls,
            "max_result_rows": args.max_result_rows,
            "max_result_bytes": args.max_result_bytes,
            "max_sql_bytes": args.max_sql_bytes,
            "timeout_ms": args.timeout_ms,
            "tool_workers": args.tool_workers,
            "action_tags": ["sql", "solution"],
        }
    metadata = {
        "schema_version": 2,
        "protocol": args.protocol,
        "model": args.model,
        "tokenizer": args.tokenizer or args.model,
        "run_name": run_name,
        "splits": args.splits,
        "selection": {"max_samples_per_split": args.max_samples},
        "data": data_identity,
        "database_root": str(args.database_root.resolve()),
        "sampling": {
            "temperature": 0.0,
            "top_p": 1.0,
            "n": 1,
            "max_tokens": args.max_tokens,
            "seed": args.seed,
            "stop": (["</sql>", "</solution>"] if args.protocol == "agent_v1" else None),
        },
        "engine": {
            "tensor_parallel_size": args.tensor_parallel_size,
            "dtype": args.dtype,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "max_model_len": args.max_model_len,
            "max_num_seqs": args.max_num_seqs,
            "enable_prefix_caching": args.enable_prefix_caching,
            "enforce_eager": args.enforce_eager,
        },
        "agent": agent_identity,
    }
    generation_path = predictions_dir.parent / "generation.json"
    if generation_path.is_file() and not args.overwrite:
        try:
            previous_metadata = json.loads(generation_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Cannot resume from invalid metadata {generation_path}: {exc}") from exc
        identity_keys = (
            "protocol",
            "model",
            "tokenizer",
            "data",
            "selection",
            "database_root",
            "sampling",
            "engine",
            "agent",
        )
        mismatches = [
            key for key in identity_keys if previous_metadata.get(key) != metadata.get(key)
        ]
        if mismatches:
            raise ValueError(
                f"Refusing to mix predictions in run {run_name!r}; generation metadata differs in "
                f"{mismatches}. Choose a new --run-name or pass --overwrite."
            )
    if args.overwrite:
        # ``--overwrite`` resets the whole named run. Keeping unselected split
        # files from an older model would make a later resume silently mix
        # checkpoints under one generation.json identity.
        for prediction_path in predictions_dir.glob("*.jsonl"):
            prediction_path.unlink()

    # Import the training protocol before allocating GPU memory, so an invalid
    # agent environment fails cheaply. Model weights are likewise loaded only
    # after the resume identity has been validated.
    agent_helpers = _load_agent_helpers() if args.protocol == "agent_v1" else None
    llm = LLM(
        model=args.model,
        tokenizer=args.tokenizer or args.model,
        trust_remote_code=args.trust_remote_code,
        tensor_parallel_size=args.tensor_parallel_size,
        dtype=args.dtype,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        enable_prefix_caching=args.enable_prefix_caching,
        enforce_eager=args.enforce_eager,
    )
    tokenizer = llm.get_tokenizer()
    sampling = None
    if args.protocol == "direct_v1":
        sampling = SamplingParams(
            temperature=0.0,
            top_p=1.0,
            n=1,
            max_tokens=args.max_tokens,
            seed=args.seed,
        )
    atomic_write_json(generation_path, metadata)

    for split in args.splits:
        data_path = args.data_dir / SPLIT_FILES[split]
        rows = load_rows(data_path)
        validate_dataset_rows(rows, args.protocol, data_path)
        if args.max_samples > 0:
            rows = rows[: args.max_samples]
        output_path = predictions_dir / f"{split}.jsonl"
        if args.overwrite and output_path.exists():
            output_path.unlink()
        existing, duplicates = load_existing_predictions(output_path)
        if duplicates:
            raise ValueError(f"Cannot resume {output_path}: duplicate ids were found")
        validate_prediction_protocol(existing, args.protocol, output_path)
        expected_ids = {row_id(row) for row in rows}
        unknown_ids = sorted(set(existing).difference(expected_ids))
        if unknown_ids:
            raise ValueError(
                f"Cannot resume {output_path}: unknown ids were found, first values: {unknown_ids[:10]}"
            )

        pending = [row for row in rows if row_id(row) not in existing]
        print(f"[{split}] total={len(rows)} complete={len(existing)} pending={len(pending)}")
        for start in range(0, len(pending), args.batch_size):
            batch = pending[start : start + args.batch_size]
            if args.protocol == "direct_v1":
                rendered_prompts = [
                    tokenizer.apply_chat_template(
                        normalize_chat(row["prompt"]),
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    for row in batch
                ]
                outputs = llm.generate(rendered_prompts, sampling, use_tqdm=False)
                if len(outputs) != len(batch):
                    raise RuntimeError(
                        f"vLLM returned {len(outputs)} outputs for a batch of {len(batch)} prompts"
                    )
                records = [
                    {
                        "schema_version": 2,
                        "protocol": "direct_v1",
                        "split": split,
                        "index": row_id(row),
                        "data_source": str(row["data_source"]),
                        "db_id": str((row.get("extra_info") or {}).get("db_id", "")),
                        "response": output.outputs[0].text,
                    }
                    for row, output in zip(batch, outputs)
                ]
            else:
                records = _run_agent_batch(
                    llm=llm,
                    tokenizer=tokenizer,
                    SamplingParams=SamplingParams,
                    rows=batch,
                    args=args,
                    split=split,
                    helpers=agent_helpers,
                )
            append_jsonl(output_path, records)
            print(f"[{split}] generated {min(start + len(batch), len(pending))}/{len(pending)}")

    return predictions_dir


def command_run(args: argparse.Namespace) -> Path:
    predictions_dir = command_generate(args)
    score_args = argparse.Namespace(
        predictions_dir=predictions_dir,
        output_dir=predictions_dir.parent / "scores",
        data_dir=args.data_dir,
        database_root=args.database_root,
        reward_module=args.reward_module,
        splits=args.splits,
        timeout_ms=args.timeout_ms,
        safe_empty_policy=args.safe_empty_policy,
        raw_empty_policy=args.raw_empty_policy,
        fail_on_missing=True,
        protocol=args.protocol,
        max_samples=args.max_samples,
    )
    return command_score(score_args)


def command_select_best(args: argparse.Namespace) -> Path:
    candidates = []
    for summary_path in sorted(args.evaluations_dir.rglob("summary.json")):
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
            if args.protocol is not None and payload.get("protocol") != args.protocol:
                continue
            split_summary = payload["splits"][args.split]["overall"]
            metric = split_summary[args.metric]
            if metric is None:
                continue
            generation_path = summary_path.parent.parent / "generation.json"
            generation = (
                json.loads(generation_path.read_text(encoding="utf-8"))
                if generation_path.is_file()
                else {}
            )
            candidates.append(
                {
                    "metric": float(metric),
                    "summary": str(summary_path.resolve()),
                    "model": generation.get("model"),
                    "run_name": generation.get("run_name", summary_path.parent.parent.name),
                }
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
    if not candidates:
        raise ValueError(
            f"No summaries containing splits.{args.split}.overall.{args.metric} under {args.evaluations_dir}"
        )
    candidates.sort(key=lambda item: (-item["metric"], item["run_name"], item["summary"]))
    payload = {
        "protocol": args.protocol,
        "split": args.split,
        "metric": args.metric,
        "best": candidates[0],
        "ranking": candidates,
    }
    output_path = args.output or args.evaluations_dir / "best_checkpoint.json"
    atomic_write_json(output_path, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return output_path


def add_common_data_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--protocol", choices=tuple(PROTOCOLS), default="direct_v1")
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Defaults to data/skysql/<protocol>; an explicit override is recorded in resume metadata.",
    )
    parser.add_argument("--database-root", type=Path, default=DEFAULT_DATABASE_ROOT)
    parser.add_argument("--reward-module", type=Path, default=DEFAULT_REWARD_MODULE)
    parser.add_argument("--splits", type=parse_splits, default=parse_splits("dev"))
    parser.add_argument(
        "--max-samples",
        type=int,
        default=-1,
        help="Maximum rows per split; -1 evaluates the complete split.",
    )


def add_score_args(parser: argparse.ArgumentParser) -> None:
    add_common_data_args(parser)
    parser.add_argument("--timeout-ms", type=int, default=5000)
    parser.add_argument(
        "--safe-empty-policy",
        choices=("mask", "exact", "allow"),
        default="exact",
        help="How Safe-EX handles an empty gold result. 'exact' prevents arbitrary empty-query matches.",
    )
    parser.add_argument(
        "--raw-empty-policy",
        choices=("mask", "exact", "allow"),
        default="allow",
        help="'allow' reproduces raw execution-result comparison for reporting only.",
    )


def add_generation_args(parser: argparse.ArgumentParser) -> None:
    add_common_data_args(parser)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer")
    parser.add_argument("--run-name")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs" / "text2sql" / "eval")
    parser.add_argument("--tensor-parallel-size", type=int, default=4)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-model-len", type=int, default=9217)
    parser.add_argument(
        "--max-tokens",
        type=int,
        help="Complete response budget: default 1024 for direct_v1 and 4096 for agent_v1.",
    )
    parser.add_argument("--max-num-seqs", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout-ms", type=int, default=5000)
    parser.add_argument("--max-tool-calls", type=int, default=5)
    parser.add_argument("--max-result-rows", type=int, default=50)
    parser.add_argument("--max-result-bytes", type=int, default=4096)
    parser.add_argument("--max-sql-bytes", type=int, default=65536)
    parser.add_argument("--tool-workers", type=int, default=32)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--enable-prefix-caching", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--enforce-eager", action=argparse.BooleanOptionalAction, default=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate", help="Generate greedy predictions with vLLM")
    add_generation_args(generate)
    generate.set_defaults(handler=command_generate)

    score = subparsers.add_parser("score", help="Score existing prediction JSONL files on CPU")
    add_score_args(score)
    score.add_argument("--predictions-dir", type=Path, required=True)
    score.add_argument("--output-dir", type=Path, required=True)
    score.add_argument("--fail-on-missing", action=argparse.BooleanOptionalAction, default=True)
    score.set_defaults(handler=command_score)

    run = subparsers.add_parser("run", help="Generate with vLLM and immediately score")
    add_generation_args(run)
    run.add_argument("--safe-empty-policy", choices=("mask", "exact", "allow"), default="exact")
    run.add_argument("--raw-empty-policy", choices=("mask", "exact", "allow"), default="allow")
    run.set_defaults(handler=command_run)

    select = subparsers.add_parser("select-best", help="Select the best checkpoint from dev summaries")
    select.add_argument("--evaluations-dir", type=Path, required=True)
    select.add_argument("--protocol", choices=tuple(PROTOCOLS))
    select.add_argument("--split", choices=tuple(SPLIT_FILES), default="dev")
    select.add_argument("--metric", default="safe_ex")
    select.add_argument("--output", type=Path)
    select.set_defaults(handler=command_select_best)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if hasattr(args, "data_dir") and args.data_dir is None:
        args.data_dir = Path(PROTOCOLS[args.protocol]["data_dir"])
    if hasattr(args, "max_tokens") and args.max_tokens is None:
        args.max_tokens = int(PROTOCOLS[args.protocol]["default_max_tokens"])
    if hasattr(args, "timeout_ms") and args.timeout_ms <= 0:
        parser.error("--timeout-ms must be positive")
    if hasattr(args, "batch_size") and args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    for option in (
        "tensor_parallel_size",
        "max_model_len",
        "max_tokens",
        "max_num_seqs",
        "max_tool_calls",
        "max_result_rows",
        "max_result_bytes",
        "max_sql_bytes",
        "tool_workers",
    ):
        if hasattr(args, option) and getattr(args, option) <= 0:
            parser.error(f"--{option.replace('_', '-')} must be positive")
    if hasattr(args, "gpu_memory_utilization") and not 0 < args.gpu_memory_utilization <= 1:
        parser.error("--gpu-memory-utilization must be in (0, 1]")
    if hasattr(args, "seed") and args.seed < 0:
        parser.error("--seed must be non-negative")
    if hasattr(args, "max_samples") and (args.max_samples == 0 or args.max_samples < -1):
        parser.error("--max-samples must be -1 or a positive integer")
    args.handler(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
