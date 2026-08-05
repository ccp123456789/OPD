#!/usr/bin/env python3
"""Run deterministic Text-to-SQL generation with one vLLM replica per GPU."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVALUATE = PROJECT_ROOT / "experiments" / "text2sql" / "evaluate.py"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "skysql" / "direct_v1"
SPLIT_FILES = {
    "dev": "test_spider_dev.parquet",
    "test": "test_spider_test.parquet",
    "dk": "test_spider_dk.parquet",
    "realistic": "test_spider_realistic.parquet",
    "syn": "test_spider_syn.parquet",
}


def parse_splits(raw: str) -> list[str]:
    values = [part.strip() for part in raw.split(",") if part.strip()]
    unknown = sorted(set(values).difference(SPLIT_FILES))
    if not values or unknown:
        raise argparse.ArgumentTypeError(f"Invalid splits: {raw!r}; unknown={unknown}")
    return values


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
    return records


def worker_main(
    rank: int,
    world_size: int,
    gpu_ids: list[str],
    model: str,
    data_dir: str,
    shard_root: str,
    splits: list[str],
    max_model_len: int,
    max_tokens: int,
    max_num_seqs: int,
    batch_size: int,
    gpu_memory_utilization: float,
    seed: int,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids[rank]

    import pyarrow.parquet as pq
    from vllm import LLM, SamplingParams

    sys.path.insert(0, str(PROJECT_ROOT))
    from experiments.text2sql.evaluate import normalize_chat, row_id

    llm = LLM(
        model=model,
        tokenizer=model,
        tensor_parallel_size=1,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        enable_prefix_caching=False,
        enforce_eager=False,
    )
    tokenizer = llm.get_tokenizer()
    sampling = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        n=1,
        max_tokens=max_tokens,
        seed=seed,
    )

    for split in splits:
        rows = pq.read_table(Path(data_dir) / SPLIT_FILES[split]).to_pylist()
        assigned = [row for position, row in enumerate(rows) if position % world_size == rank]
        output_path = Path(shard_root) / f"rank-{rank:02d}" / f"{split}.jsonl"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = output_path.with_suffix(output_path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            for start in range(0, len(assigned), batch_size):
                batch = assigned[start : start + batch_size]
                rendered = [
                    tokenizer.apply_chat_template(
                        normalize_chat(row["prompt"]),
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    for row in batch
                ]
                outputs = llm.generate(rendered, sampling, use_tqdm=False)
                if len(outputs) != len(batch):
                    raise RuntimeError(
                        f"rank={rank} split={split}: expected {len(batch)} outputs, got {len(outputs)}"
                    )
                for row, output in zip(batch, outputs, strict=True):
                    record = {
                        "schema_version": 1,
                        "split": split,
                        "index": row_id(row),
                        "data_source": str(row["data_source"]),
                        "db_id": str((row.get("extra_info") or {}).get("db_id", "")),
                        "response": output.outputs[0].text,
                    }
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
        temporary.replace(output_path)
        print(
            f"[rank {rank}/{world_size}] {split}: generated {len(assigned)}",
            flush=True,
        )


def merge_shards(
    *,
    data_dir: Path,
    shard_root: Path,
    predictions_dir: Path,
    splits: list[str],
    world_size: int,
) -> None:
    import pyarrow.parquet as pq

    predictions_dir.mkdir(parents=True, exist_ok=True)
    for split in splits:
        rows = pq.read_table(data_dir / SPLIT_FILES[split]).to_pylist()
        expected_order = [int((row.get("extra_info") or {})["index"]) for row in rows]
        by_id: dict[int, dict[str, Any]] = {}
        for rank in range(world_size):
            shard_path = shard_root / f"rank-{rank:02d}" / f"{split}.jsonl"
            if not shard_path.is_file():
                raise FileNotFoundError(f"Missing worker shard: {shard_path}")
            for record in read_jsonl(shard_path):
                index = int(record["index"])
                if index in by_id:
                    raise ValueError(f"Duplicate prediction id {index} for split {split}")
                by_id[index] = record
        missing = [index for index in expected_order if index not in by_id]
        unknown = sorted(set(by_id).difference(expected_order))
        if missing or unknown:
            raise ValueError(
                f"split={split}: missing={missing[:10]} ({len(missing)}), "
                f"unknown={unknown[:10]} ({len(unknown)})"
            )
        output_path = predictions_dir / f"{split}.jsonl"
        temporary = output_path.with_suffix(output_path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            for index in expected_order:
                stream.write(json.dumps(by_id[index], ensure_ascii=False) + "\n")
        temporary.replace(output_path)
        print(f"[merge] {split}: {len(expected_order)} predictions", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--splits", type=parse_splits, default=parse_splits("dev,test,realistic"))
    parser.add_argument("--gpu-ids", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--max-model-len", type=int, default=9217)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    gpu_ids = [item.strip() for item in args.gpu_ids.split(",") if item.strip()]
    if not gpu_ids:
        raise ValueError("--gpu-ids must contain at least one GPU")

    run_dir = args.output_dir.resolve() / args.run_name
    predictions_dir = run_dir / "predictions"
    shard_root = run_dir / "_dp_shards"
    if predictions_dir.exists() or shard_root.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing predictions or shards under {run_dir}"
        )
    shard_root.mkdir(parents=True)

    context = mp.get_context("spawn")
    processes = []
    for rank in range(len(gpu_ids)):
        process = context.Process(
            target=worker_main,
            args=(
                rank,
                len(gpu_ids),
                gpu_ids,
                str(Path(args.model).resolve()),
                str(args.data_dir.resolve()),
                str(shard_root),
                args.splits,
                args.max_model_len,
                args.max_tokens,
                args.max_num_seqs,
                args.batch_size,
                args.gpu_memory_utilization,
                args.seed,
            ),
            name=f"text2sql-eval-rank-{rank}",
        )
        process.start()
        processes.append(process)

    failures = []
    for process in processes:
        process.join()
        if process.exitcode != 0:
            failures.append((process.name, process.exitcode))
    if failures:
        raise RuntimeError(f"Data-parallel workers failed: {failures}")

    merge_shards(
        data_dir=args.data_dir.resolve(),
        shard_root=shard_root,
        predictions_dir=predictions_dir,
        splits=args.splits,
        world_size=len(gpu_ids),
    )
    atomic_write_json(
        run_dir / "generation.json",
        {
            "schema_version": 1,
            "model": str(Path(args.model).resolve()),
            "tokenizer": str(Path(args.model).resolve()),
            "run_name": args.run_name,
            "splits": args.splits,
            "sampling": {
                "temperature": 0.0,
                "top_p": 1.0,
                "n": 1,
                "max_tokens": args.max_tokens,
                "seed": args.seed,
            },
            "engine": {
                "tensor_parallel_size": 1,
                "data_parallel_size": len(gpu_ids),
                "dtype": "bfloat16",
                "gpu_memory_utilization": args.gpu_memory_utilization,
                "max_model_len": args.max_model_len,
                "max_num_seqs": args.max_num_seqs,
                "enable_prefix_caching": False,
                "enforce_eager": False,
            },
        },
    )

    subprocess.run(
        [
            sys.executable,
            str(EVALUATE),
            "score",
            "--predictions-dir",
            str(predictions_dir),
            "--output-dir",
            str(run_dir / "scores"),
            "--data-dir",
            str(args.data_dir.resolve()),
            "--splits",
            ",".join(args.splits),
            "--timeout-ms",
            "5000",
            "--safe-empty-policy",
            "exact",
            "--raw-empty-policy",
            "allow",
        ],
        cwd=str(PROJECT_ROOT),
        check=True,
    )
    print(f"[done] scores: {run_dir / 'scores' / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
