#!/usr/bin/env python3
"""Sample Text-to-SQL answers on training prompts with vLLM.

Default models (one JSONL each under --output-dir):
  - Qwen2.5-Coder-3B-Instruct
  - Qwen2.5-Coder-7B-Instruct
  - SkyRL-SQL-7B
  - OmniSQL-7B

Example (inside opd-text2sql container)::

  # full train, n=4
  python scripts/text2sql/infer_train50_sample4.py \\
    --limit -1 \\
    --output-dir runs/text2sql/infer_train_all_sample4 \\
    --tensor-parallel-size 2
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRAIN = PROJECT_ROOT / "data" / "skysql" / "direct_v1" / "train.parquet"
DEFAULT_DATABASE_ROOT = PROJECT_ROOT / "data" / "skysql" / "databases"
DEFAULT_REWARD_MODULE = (
    PROJECT_ROOT / "verl" / "verl" / "utils" / "reward_score" / "text2sql_execution.py"
)

DEFAULT_MODELS = {
    "qwen25coder3b": "/models/Qwen/Qwen2.5-Coder-3B-Instruct",
    "qwen25coder7b": "/models/Qwen/Qwen2.5-Coder-7B-Instruct",
    "skyrlsql7b": "/models/SkyRL-SQL-7B",
    "omnisql7b": "/models/OmniSQL-7B",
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


def normalize_chat(raw_prompt: Any) -> list[dict[str, str]]:
    if hasattr(raw_prompt, "tolist"):
        raw_prompt = raw_prompt.tolist()
    if not isinstance(raw_prompt, (list, tuple)) or not raw_prompt:
        raise ValueError(f"Expected a non-empty chat prompt, got {type(raw_prompt).__name__}")
    messages: list[dict[str, str]] = []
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
        raise ValueError("Prompt must not end with an assistant response")
    return messages


def row_index(row: Mapping[str, Any], fallback: int) -> int:
    extra = row.get("extra_info") or {}
    if "index" in extra:
        return int(extra["index"])
    return fallback


def load_train_rows(path: Path, limit: int) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing train parquet: {path}")
    table = pq.read_table(path)
    required = {"prompt", "extra_info", "reward_model"}
    missing = required.difference(table.column_names)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    rows = table.to_pylist()
    if limit == -1:
        return rows
    if limit <= 0 or limit > len(rows):
        raise ValueError(f"--limit must be -1 (all) or in 1..{len(rows)}, got {limit}")
    return rows[:limit]


def _load_reward_function(module_path: Path):
    module_name = f"opd_infer_reward_{hashlib.sha1(str(module_path).encode()).hexdigest()[:10]}"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import reward module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module.compute_score


def score_response(
    compute_score,
    row: Mapping[str, Any],
    response: str,
    database_root: Path,
    timeout_ms: int,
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
        empty_gold_policy="exact",
        require_solution_tag=True,
    )
    return dict(result)


def run_one_model(
    *,
    model_key: str,
    model_path: str,
    rows: list[dict[str, Any]],
    output_path: Path,
    args: argparse.Namespace,
    compute_score,
) -> dict[str, Any]:
    from vllm import LLM, SamplingParams

    if not Path(model_path).is_dir():
        raise FileNotFoundError(f"Model path missing: {model_path}")

    print(f"\n=== [{model_key}] loading {model_path} ===", flush=True)
    llm = LLM(
        model=model_path,
        tokenizer=model_path,
        trust_remote_code=args.trust_remote_code,
        tensor_parallel_size=args.tensor_parallel_size,
        dtype=args.dtype,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        enable_prefix_caching=False,
        enforce_eager=args.enforce_eager,
    )
    tokenizer = llm.get_tokenizer()
    sampling = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        n=args.n,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )

    prompts: list[str] = []
    meta: list[dict[str, Any]] = []
    for offset, row in enumerate(rows):
        messages = normalize_chat(row["prompt"])
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        prompts.append(rendered)
        meta.append(
            {
                "index": row_index(row, offset),
                "row_offset": offset,
                "messages": messages,
                "db_id": (row.get("extra_info") or {}).get("db_id"),
                "db_path": (row.get("extra_info") or {}).get("db_path"),
                "ground_truth": str(
                    (row.get("reward_model") or {}).get("ground_truth")
                    or (row.get("extra_info") or {}).get("gt_sql")
                    or ""
                ),
            }
        )

    print(
        f"[{model_key}] generating: examples={len(prompts)} n={args.n} "
        f"temperature={args.temperature}",
        flush=True,
    )
    t0 = time.time()
    outputs = llm.generate(prompts, sampling)
    elapsed = time.time() - t0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    scores: list[float] = []
    format_ok = 0

    with output_path.open("w", encoding="utf-8") as stream:
        for req_out, info, row in zip(outputs, meta, rows):
            sample_texts = [o.text for o in req_out.outputs]
            sample_scores: list[dict[str, Any]] = []
            for sample_id, text in enumerate(sample_texts):
                score_info: dict[str, Any] | None = None
                if compute_score is not None:
                    score_info = score_response(
                        compute_score,
                        row,
                        text,
                        args.database_root,
                        args.timeout_ms,
                    )
                    scores.append(float(score_info.get("score", 0.0)))
                    format_ok += int(float(score_info.get("format_correct", 0.0)))
                sample_scores.append(score_info or {})

                record = {
                    "model_key": model_key,
                    "model_path": model_path,
                    "index": info["index"],
                    "row_offset": info["row_offset"],
                    "sample_id": sample_id,
                    "db_id": info["db_id"],
                    "db_path": info["db_path"],
                    "ground_truth": info["ground_truth"],
                    "prompt": info["messages"],
                    "output": text,
                    "finish_reason": getattr(req_out.outputs[sample_id], "finish_reason", None),
                    "score": score_info,
                }
                records.append(record)
                stream.write(json.dumps(record, ensure_ascii=False, default=_json_default))
                stream.write("\n")
            stream.flush()

    # free GPU before next model
    del llm
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass

    summary = {
        "model_key": model_key,
        "model_path": model_path,
        "output_path": str(output_path),
        "num_examples": len(rows),
        "n": args.n,
        "num_generations": len(records),
        "elapsed_seconds": elapsed,
        "sampling": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "n": args.n,
            "max_tokens": args.max_tokens,
            "seed": args.seed,
        },
    }
    if scores:
        summary["mean_score"] = sum(scores) / len(scores)
        summary["format_rate"] = format_ok / len(scores)
        # per-example: any-of-4 and mean-of-4
        by_ex: dict[int, list[float]] = {}
        for rec in records:
            sc = float((rec.get("score") or {}).get("score", 0.0))
            by_ex.setdefault(int(rec["index"]), []).append(sc)
        any_hit = sum(1 for xs in by_ex.values() if max(xs) >= 1.0)
        mean_ex = sum(sum(xs) / len(xs) for xs in by_ex.values()) / len(by_ex)
        summary["pass_at_n"] = any_hit / len(by_ex)
        summary["mean_ex_per_example"] = mean_ex

    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-parquet", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Use first N training examples; -1 = full train set",
    )
    parser.add_argument("--n", type=int, default=4, help="Samples per example")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "runs" / "text2sql" / "infer_train50_sample4",
    )
    parser.add_argument("--tensor-parallel-size", type=int, default=2)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-model-len", type=int, default=9216)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--no-score",
        action="store_true",
        help="Skip SQL execution scoring (default: score each sample)",
    )
    parser.add_argument("--database-root", type=Path, default=DEFAULT_DATABASE_ROOT)
    parser.add_argument("--reward-module", type=Path, default=DEFAULT_REWARD_MODULE)
    parser.add_argument("--timeout-ms", type=int, default=5000)
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Optional overrides as key=path (default: all three models)",
    )
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Run only these model keys (e.g. qwen25coder3b skyrlsql7b)",
    )
    return parser.parse_args()


def resolve_models(args: argparse.Namespace) -> dict[str, str]:
    models = dict(DEFAULT_MODELS)
    if args.models:
        for item in args.models:
            if "=" not in item:
                raise ValueError(f"--models entry must be key=path, got {item!r}")
            key, path = item.split("=", 1)
            models[key.strip()] = path.strip()
    if args.only:
        missing = [k for k in args.only if k not in models]
        if missing:
            raise ValueError(f"Unknown --only keys: {missing}; known={sorted(models)}")
        models = {k: models[k] for k in args.only}
    return models


def main() -> None:
    args = parse_args()
    do_score = not args.no_score
    models = resolve_models(args)
    rows = load_train_rows(args.train_parquet, args.limit)
    print(
        f"Loaded train (limit={args.limit}) from {args.train_parquet} "
        f"({len(rows)} rows); models={list(models)}",
        flush=True,
    )

    compute_score = None
    if do_score:
        compute_score = _load_reward_function(args.reward_module)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_meta = {
        "schema_version": 1,
        "created_at_unix": time.time(),
        "train_parquet": str(args.train_parquet.resolve()),
        "limit": args.limit,
        "n": args.n,
        "models": models,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    atomic_write_json(args.output_dir / "run_meta.json", run_meta)

    summaries = []
    for model_key, model_path in models.items():
        out_path = args.output_dir / f"{model_key}.jsonl"
        summary = run_one_model(
            model_key=model_key,
            model_path=model_path,
            rows=rows,
            output_path=out_path,
            args=args,
            compute_score=compute_score,
        )
        summaries.append(summary)
        atomic_write_json(args.output_dir / f"{model_key}.summary.json", summary)

    atomic_write_json(args.output_dir / "summary.json", {"models": summaries})
    print(f"\nDone. Outputs under {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
