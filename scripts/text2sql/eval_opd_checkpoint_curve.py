#!/usr/bin/env python3
"""Greedy Safe-EX curve over Text-to-SQL training checkpoints.

Supports:
  - ``lora``: merge ``actor/lora_adapter`` into ``--base-model`` then evaluate
  - ``hf``: evaluate ``actor/huggingface`` full weights directly (e.g. GRPO)
  - ``auto``: prefer ``lora_adapter`` when present, else ``huggingface``

Writes flat ``metrics.csv`` / ``metrics_wide.csv`` / ``metrics.jsonl`` for plotting.

Example (inside ``opd-text2sql``)::

  # OPD LoRA
  python scripts/text2sql/eval_opd_checkpoint_curve.py \\
    --run-dir runs/text2sql/direct_v1/qwen25coder3b_skyrlsql7b/opd/main200/seed-0042__cfg-a45da72a \\
    --output-dir runs/text2sql/evals/qwen25coder3b_skyrlsql7b__opd__main200__cfg-a45da72a \\
    --checkpoint-format lora --method opd --model-pair qwen25coder3b_skyrlsql7b \\
    --budget main200 --cfg a45da72a

  # GRPO full FT
  python scripts/text2sql/eval_opd_checkpoint_curve.py \\
    --run-dir runs/text2sql/direct_v1/qwen25coder3b/grpo_exec/main200/seed-0042__cfg-8c6fca60 \\
    --output-dir runs/text2sql/evals/qwen25coder3b__grpo_exec__main500__cfg-8c6fca60 \\
    --checkpoint-format hf --method grpo_exec --model-pair qwen25coder3b \\
    --budget main500 --cfg 8c6fca60 \\
    --steps 0,20,40,60,80,100,120,140,160,180,200,250,300,350,400,450,500
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE = Path("/models/Qwen/Qwen2.5-Coder-3B-Instruct")
DEFAULT_EVALUATE = PROJECT_ROOT / "experiments" / "text2sql" / "evaluate.py"
METRIC_KEYS = (
    "safe_ex",
    "raw_ex",
    "nonempty_ex",
    "format_rate",
    "sql_valid_rate",
    "total",
)


def parse_csv_ints(raw: str) -> list[int]:
    values = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        values.append(int(part))
    if not values:
        raise argparse.ArgumentTypeError("Expected at least one step")
    return values


def parse_splits(raw: str) -> list[str]:
    values = [part.strip() for part in raw.split(",") if part.strip()]
    if not values:
        raise argparse.ArgumentTypeError("Expected at least one split")
    return values


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def step_run_name(step: int) -> str:
    return f"step-{step:04d}"


def resolve_adapter(run_dir: Path, step: int) -> Path:
    adapter = run_dir / "checkpoints" / f"global_step_{step}" / "actor" / "lora_adapter"
    if not adapter.is_dir():
        raise FileNotFoundError(f"Missing LoRA adapter: {adapter}")
    if not (adapter / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing adapter_config.json under {adapter}")
    return adapter


def resolve_hf_checkpoint(run_dir: Path, step: int) -> Path:
    hf_dir = run_dir / "checkpoints" / f"global_step_{step}" / "actor" / "huggingface"
    if not hf_dir.is_dir():
        raise FileNotFoundError(f"Missing HF checkpoint: {hf_dir}")
    if not (hf_dir / "config.json").is_file():
        raise FileNotFoundError(f"Missing config.json under {hf_dir}")
    return hf_dir


def detect_checkpoint_format(run_dir: Path, step: int) -> str:
    actor = run_dir / "checkpoints" / f"global_step_{step}" / "actor"
    if (actor / "lora_adapter" / "adapter_config.json").is_file():
        return "lora"
    if (actor / "huggingface" / "config.json").is_file():
        return "hf"
    raise FileNotFoundError(
        f"Neither lora_adapter nor huggingface found under {actor}"
    )


def merge_lora(base_model: Path, adapter_dir: Path, merged_dir: Path) -> Path:
    if merged_dir.is_dir() and (merged_dir / "config.json").is_file():
        print(f"[merge] reuse existing {merged_dir}")
        return merged_dir

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    merged_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = merged_dir.with_name(merged_dir.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)

    print(f"[merge] base={base_model} adapter={adapter_dir} -> {temporary}")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(str(base_model), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(base_model),
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map="cpu",
    )
    model = PeftModel.from_pretrained(model, str(adapter_dir))
    model = model.merge_and_unload()
    model.save_pretrained(str(temporary), safe_serialization=True)
    tokenizer.save_pretrained(str(temporary))
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    temporary.rename(merged_dir)
    print(f"[merge] done in {time.time() - t0:.1f}s -> {merged_dir}")
    return merged_dir


def run_evaluate(
    *,
    model_path: Path,
    output_dir: Path,
    run_name: str,
    splits: list[str],
    protocol: str,
    tensor_parallel_size: int,
    gpu_memory_utilization: float,
    max_model_len: int,
    batch_size: int,
    max_num_seqs: int,
    seed: int,
    overwrite: bool,
) -> Path:
    cmd = [
        sys.executable,
        str(DEFAULT_EVALUATE),
        "run",
        "--protocol",
        protocol,
        "--model",
        str(model_path),
        "--run-name",
        run_name,
        "--splits",
        ",".join(splits),
        "--output-dir",
        str(output_dir),
        "--tensor-parallel-size",
        str(tensor_parallel_size),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--max-model-len",
        str(max_model_len),
        "--batch-size",
        str(batch_size),
        "--max-num-seqs",
        str(max_num_seqs),
        "--seed",
        str(seed),
    ]
    if overwrite:
        cmd.append("--overwrite")
    print("[eval]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT))
    return output_dir / run_name / "scores" / "summary.json"


def collect_rows(output_dir: Path, meta: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for summary_path in sorted(output_dir.glob("step-*/scores/summary.json")):
        step_name = summary_path.parent.parent.name
        try:
            step = int(step_name.split("-", 1)[1])
        except (IndexError, ValueError):
            continue
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        generation_path = summary_path.parent.parent / "generation.json"
        generation = (
            json.loads(generation_path.read_text(encoding="utf-8"))
            if generation_path.is_file()
            else {}
        )
        for split, split_payload in (payload.get("splits") or {}).items():
            overall = split_payload.get("overall") or {}
            row = {
                "method": meta.get("method", "opd"),
                "model_pair": meta.get("model_pair", ""),
                "budget": meta.get("budget", ""),
                "cfg": meta.get("cfg", ""),
                "seed": meta.get("seed", 42),
                "step": step,
                "run_name": step_name,
                "split": split,
                "model_path": generation.get("model", ""),
                "summary_path": str(summary_path.resolve()),
            }
            for key in METRIC_KEYS:
                row[key] = overall.get(key)
            rows.append(row)
    rows.sort(key=lambda item: (int(item["step"]), str(item["split"])))
    return rows


def write_metrics_tables(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    jsonl_path = output_dir / "metrics.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    fieldnames = [
        "method",
        "model_pair",
        "budget",
        "cfg",
        "seed",
        "step",
        "run_name",
        "split",
        *METRIC_KEYS,
        "model_path",
        "summary_path",
    ]
    csv_path = output_dir / "metrics.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})

    # Wide table: one row per step, columns split.metric
    splits = sorted({str(row["split"]) for row in rows})
    wide_fields = ["step", "run_name"]
    for split in splits:
        for metric in ("safe_ex", "format_rate", "sql_valid_rate", "raw_ex", "nonempty_ex"):
            wide_fields.append(f"{split}.{metric}")
    by_step: dict[int, dict[str, Any]] = {}
    for row in rows:
        step = int(row["step"])
        item = by_step.setdefault(step, {"step": step, "run_name": row["run_name"]})
        for metric in ("safe_ex", "format_rate", "sql_valid_rate", "raw_ex", "nonempty_ex"):
            item[f"{row['split']}.{metric}"] = row.get(metric)
    wide_path = output_dir / "metrics_wide.csv"
    with wide_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=wide_fields)
        writer.writeheader()
        for step in sorted(by_step):
            writer.writerow({key: by_step[step].get(key, "") for key in wide_fields})

    print(f"[metrics] wrote {csv_path}")
    print(f"[metrics] wrote {jsonl_path}")
    print(f"[metrics] wrote {wide_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Training run directory containing checkpoints/global_step_*/actor/...",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, default=DEFAULT_BASE)
    parser.add_argument(
        "--checkpoint-format",
        choices=("auto", "lora", "hf"),
        default="auto",
        help="Weight source under each global_step_*/actor/",
    )
    parser.add_argument("--method", default="opd")
    parser.add_argument("--model-pair", default="")
    parser.add_argument("--budget", default="")
    parser.add_argument("--cfg", default="")
    parser.add_argument(
        "--protocol",
        choices=("direct_v1", "agent_v1"),
        default="direct_v1",
        help="Evaluation protocol; agent_v1 runs the SkySQL tool loop in evaluate.py.",
    )
    parser.add_argument("--splits", type=parse_splits, default=parse_splits("dev,test,realistic"))
    parser.add_argument(
        "--steps",
        type=parse_csv_ints,
        default=parse_csv_ints("0,20,40,60,80,100,120,140,160,180,200"),
    )
    parser.add_argument("--tensor-parallel-size", type=int, default=2)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-model-len", type=int, default=9217)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Generation batch size (default 256 for direct_v1, 16 for agent_v1).",
    )
    parser.add_argument(
        "--max-num-seqs",
        type=int,
        default=None,
        help="vLLM max_num_seqs (default 128 for direct_v1, 32 for agent_v1).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--keep-merged",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Keep merged HF weights under output-dir/merged/step-XXXX (disk heavy)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Force regenerate predictions for each step run-name",
    )
    parser.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.batch_size is None:
        args.batch_size = 16 if args.protocol == "agent_v1" else 256
    if args.max_num_seqs is None:
        args.max_num_seqs = 32 if args.protocol == "agent_v1" else 128
    run_dir = args.run_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    merged_root = output_dir / "merged"
    scratch_root = output_dir / "_merge_scratch"
    scratch_root.mkdir(parents=True, exist_ok=True)

    meta = {
        "schema_version": 1,
        "method": args.method,
        "model_pair": args.model_pair,
        "budget": args.budget,
        "cfg": args.cfg,
        "seed": args.seed,
        "run_dir": str(run_dir),
        "base_model": str(args.base_model),
        "checkpoint_format": args.checkpoint_format,
        "protocol": args.protocol,
        "splits": args.splits,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "max_num_seqs": args.max_num_seqs,
        "sampling": "greedy (temperature=0, n=1) via evaluate.py",
        "metric_primary": "safe_ex",
    }
    atomic_write_json(output_dir / "meta.json", meta)
    title = f"# Offline eval: {args.method} ({args.model_pair or run_dir.name})"
    (output_dir / "README.md").write_text(
        "\n".join(
            [
                title,
                "",
                f"- Train run: `{run_dir}`",
                f"- Checkpoint format: `{args.checkpoint_format}`",
                f"- Eval protocol: `{args.protocol}`",
                f"- Splits: `{', '.join(args.splits)}`",
                f"- Steps: `{', '.join(str(s) for s in args.steps)}` (0 = base Student)",
                "- Scoring: greedy Safe-EX via `experiments/text2sql/evaluate.py`",
                "- Plot-friendly tables: `metrics.csv`, `metrics_wide.csv`, `metrics.jsonl`",
                "",
                "Primary metric: **safe_ex**.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    for step in args.steps:
        run_name = step_run_name(step)
        summary_path = output_dir / run_name / "scores" / "summary.json"
        if args.skip_existing and summary_path.is_file() and not args.overwrite:
            print(f"[skip] {run_name} already has {summary_path}")
            continue

        merged_path: Path | None = None
        try:
            if step == 0:
                model_path = args.base_model
                fmt = "base"
            else:
                fmt = (
                    detect_checkpoint_format(run_dir, step)
                    if args.checkpoint_format == "auto"
                    else args.checkpoint_format
                )
                if fmt == "lora":
                    adapter = resolve_adapter(run_dir, step)
                    target = (
                        merged_root / run_name
                        if args.keep_merged
                        else scratch_root / run_name
                    )
                    merged_path = merge_lora(args.base_model, adapter, target)
                    model_path = merged_path
                elif fmt == "hf":
                    model_path = resolve_hf_checkpoint(run_dir, step)
                else:
                    raise ValueError(f"Unsupported checkpoint format: {fmt}")
            print(f"[step {step}] format={fmt} model={model_path}", flush=True)

            run_evaluate(
                model_path=model_path,
                output_dir=output_dir,
                run_name=run_name,
                splits=args.splits,
                protocol=args.protocol,
                tensor_parallel_size=args.tensor_parallel_size,
                gpu_memory_utilization=args.gpu_memory_utilization,
                max_model_len=args.max_model_len,
                batch_size=args.batch_size,
                max_num_seqs=args.max_num_seqs,
                seed=args.seed,
                overwrite=args.overwrite,
            )
        finally:
            if merged_path is not None and not args.keep_merged and merged_path.exists():
                print(f"[cleanup] remove {merged_path}")
                shutil.rmtree(merged_path, ignore_errors=True)

        rows = collect_rows(output_dir, meta)
        write_metrics_tables(output_dir, rows)

    rows = collect_rows(output_dir, meta)
    write_metrics_tables(output_dir, rows)
    atomic_write_json(
        output_dir / "status.json",
        {
            "completed_steps": sorted({int(row["step"]) for row in rows}),
            "n_rows": len(rows),
            "splits": args.splits,
        },
    )
    print(f"[done] metrics under {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
