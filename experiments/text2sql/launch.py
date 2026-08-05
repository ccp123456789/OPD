#!/usr/bin/env python3
"""Compose and launch the minimal declarative Text-to-SQL experiments.

The launcher is intentionally dry-run by default. It writes a fully resolved
configuration and an argv-based command record, but executes the command only
when ``--run`` is supplied.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from backends import CommandSpec, build_ppo_command, build_sft_command


SCRIPT_PATH = Path(__file__).resolve()
TEXT2SQL_ROOT = SCRIPT_PATH.parent
REPO_ROOT = SCRIPT_PATH.parents[2]
CONFIG_ROOT = TEXT2SQL_ROOT / "configs"
SELECTION_GROUPS = ("protocol", "model", "hardware", "budget", "method")
HF_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")


class ConfigError(ValueError):
    """Raised when a composed experiment configuration is invalid."""


def _validate_teacher_batch_divisibility(
    method: dict[str, Any],
    training: dict[str, Any],
    rollout: dict[str, Any],
    hardware: dict[str, Any],
) -> None:
    """Reject Teacher DP layouts that cannot evenly split the rollout batch."""
    if not method["requires_teacher"]:
        return

    rollout_n = rollout.get("n")
    if isinstance(rollout_n, bool) or not isinstance(rollout_n, int) or rollout_n <= 0:
        raise ConfigError("rollout.n must be a positive integer for Teacher-backed training")

    teacher_gpus = hardware.get("teacher_gpus_per_node")
    if isinstance(teacher_gpus, bool) or not isinstance(teacher_gpus, int) or teacher_gpus <= 0:
        raise ConfigError("hardware.teacher_gpus_per_node must be a positive integer")

    global_batch_size = training["global_batch_size"]
    effective_rollout_batch = global_batch_size * rollout_n
    if effective_rollout_batch % teacher_gpus != 0:
        raise ConfigError(
            "Teacher data parallelism requires an equal rollout batch per worker: "
            f"training.global_batch_size ({global_batch_size}) × rollout.n ({rollout_n}) "
            f"= {effective_rollout_batch}, which is not divisible by "
            f"hardware.teacher_gpus_per_node ({teacher_gpus})"
        )


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"Configuration file does not exist: {path}")
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ConfigError(f"Configuration must contain a YAML mapping: {path}")
    return value


def _deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _parse_override(raw: str) -> tuple[str, Any]:
    if "=" not in raw:
        raise ConfigError(f"Override must use key=value syntax: {raw!r}")
    key, value_text = raw.split("=", 1)
    key = key.strip()
    if not key or any(not part for part in key.split(".")):
        raise ConfigError(f"Invalid override key: {key!r}")
    try:
        value = yaml.safe_load(value_text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML value in override {raw!r}: {exc}") from exc
    return key, value


def _set_existing(config: dict[str, Any], dotted_key: str, value: Any) -> None:
    cursor: Any = config
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        if not isinstance(cursor, dict) or part not in cursor:
            raise ConfigError(f"Unknown override key: {dotted_key}")
        cursor = cursor[part]
    leaf = parts[-1]
    if not isinstance(cursor, dict) or leaf not in cursor:
        raise ConfigError(f"Unknown override key: {dotted_key}")
    cursor[leaf] = value


def _selection_path(group: str, name: str) -> Path:
    if not name or Path(name).name != name:
        raise ConfigError(f"Invalid {group} selection: {name!r}")
    return CONFIG_ROOT / group / f"{name}.yaml"


def compose_config(args: argparse.Namespace) -> dict[str, Any]:
    config = _load_yaml(CONFIG_ROOT / "base.yaml")
    selections = {
        "protocol": args.protocol,
        "model": args.model,
        "hardware": args.hardware,
        "budget": args.budget,
        "method": args.method,
    }
    for group in SELECTION_GROUPS:
        config = _deep_merge(config, _load_yaml(_selection_path(group, selections[group])))
    for raw_override in args.overrides:
        key, value = _parse_override(raw_override)
        _set_existing(config, key, value)

    config["runtime"] = {
        "seed": args.seed,
        "selections": selections,
    }
    return config


def _resolve_repo_path(value: str, *, field: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{field} must be a non-empty path string")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def _model_location(entry: dict[str, Any], *, field: str) -> tuple[str, Path | None]:
    raw_path = entry.get("path")
    source = entry.get("source")
    if not isinstance(raw_path, str) or not raw_path:
        raise ConfigError(f"{field}.path must be a non-empty string")
    expanded = Path(raw_path).expanduser()
    if expanded.is_absolute() or raw_path.startswith(".") or source == "local":
        local_path = expanded if expanded.is_absolute() else REPO_ROOT / expanded
        local_path = local_path.resolve()
        if not local_path.is_dir():
            raise ConfigError(f"Local {field} directory does not exist: {local_path}")
        if not (local_path / "config.json").is_file():
            raise ConfigError(f"Local {field} is missing config.json: {local_path}")
        return str(local_path), local_path
    if source != "huggingface" or not HF_REPO_RE.fullmatch(raw_path):
        raise ConfigError(
            f"{field}.path must be an existing local model directory or a Hugging Face org/repo id: {raw_path!r}"
        )
    return raw_path, None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_local_tokenizers(student: Path, teacher: Path) -> None:
    candidates = ("tokenizer.json", "tokenizer.model", "vocab.json", "merges.txt")
    compared = 0
    for filename in candidates:
        student_file = student / filename
        teacher_file = teacher / filename
        if student_file.is_file() and teacher_file.is_file():
            compared += 1
            if _sha256(student_file) != _sha256(teacher_file):
                raise ConfigError(f"OPD requires exact tokenizer alignment, but {filename} differs")
    if compared == 0:
        raise ConfigError(
            "Could not verify exact tokenizer alignment for local OPD models; no common tokenizer artifact was found"
        )


def _validate_reward_module(path: Path, function_name: str) -> None:
    if not path.is_file():
        raise ConfigError(f"SQL reward module does not exist: {path}")
    try:
        module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError) as exc:
        raise ConfigError(f"Cannot parse SQL reward module {path}: {exc}") from exc
    functions = {node.name for node in module.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    if function_name not in functions:
        raise ConfigError(f"Reward function {function_name!r} is not defined in {path}")


def _validate_parquet(config: dict[str, Any], warnings: list[str]) -> None:
    if not config["validation"]["inspect_parquet"]:
        warnings.append("Parquet schema inspection was disabled by configuration")
        return
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ConfigError("pyarrow is required to validate Text-to-SQL parquet files") from exc

    required = set(config["data"]["required_columns"])
    paths_to_check = {
        "train": Path(config["data"]["train_path"]),
        **{name: Path(path) for name, path in config["data"]["split_paths"].items()},
    }
    train_rows = 0
    for split_name, path in paths_to_check.items():
        parquet = pq.ParquetFile(path)
        columns = set(parquet.schema_arrow.names)
        missing = sorted(required - columns)
        if missing:
            raise ConfigError(
                f"{path} is missing required {config['protocol']['name']} columns: {missing}"
            )
        if split_name == "train" and parquet.metadata.num_rows != config["data"]["expected_train_rows"]:
            raise ConfigError(
                f"Expected {config['data']['expected_train_rows']} training rows, found {parquet.metadata.num_rows}: {path}"
            )
        if split_name == "train":
            train_rows = parquet.metadata.num_rows

    selected_train_rows = train_rows
    if 0 < config["data"]["train_max_samples"] < train_rows:
        selected_train_rows = config["data"]["train_max_samples"]
    steps_per_epoch = selected_train_rows // config["training"]["global_batch_size"]
    if steps_per_epoch < 1:
        raise ConfigError("Selected training rows do not fill one global batch")
    available_steps = steps_per_epoch * config["training"]["total_epochs"]
    if config["training"]["total_steps"] > available_steps:
        raise ConfigError(
            f"Requested {config['training']['total_steps']} steps, but drop_last=True provides only "
            f"{available_steps} across {config['training']['total_epochs']} epochs"
        )
    config["runtime"]["steps_per_epoch"] = steps_per_epoch
    config["runtime"]["available_steps"] = available_steps

    train_path = Path(config["data"]["train_path"])
    sample_columns = ["prompt", "messages", "response", "protocol"]
    if config.get("agent", {}).get("enabled", False):
        sample_columns.append("agent_name")
    sample = pq.read_table(train_path, columns=sample_columns).slice(0, 1).to_pylist()
    if not sample:
        raise ConfigError(f"Training parquet is empty: {train_path}")
    row = sample[0]
    if row["protocol"] != config["protocol"]["name"]:
        raise ConfigError(
            f"Dataset protocol {row['protocol']!r} does not match configured protocol {config['protocol']['name']!r}"
        )
    prompt = row["prompt"]
    messages = row["messages"]
    if not isinstance(prompt, list) or [message.get("role") for message in prompt] != ["system", "user"]:
        raise ConfigError(
            f"{config['protocol']['name']} prompt must contain exactly system and user messages"
        )
    if not isinstance(messages, list) or messages[:-1] != prompt or messages[-1].get("role") != "assistant":
        raise ConfigError(
            f"{config['protocol']['name']} messages must equal prompt plus one assistant message"
        )
    if messages[-1].get("content") != row["response"]:
        raise ConfigError(
            f"{config['protocol']['name']} response must equal the final assistant message content"
        )
    if config.get("agent", {}).get("enabled", False):
        expected_agent = config["agent"]["name"]
        if row.get("agent_name") != expected_agent:
            raise ConfigError(
                f"Dataset agent_name {row.get('agent_name')!r} does not match configured agent {expected_agent!r}"
            )


def validate_and_resolve(config: dict[str, Any], *, execute: bool = False) -> list[str]:
    warnings: list[str] = []
    method = config["method"]
    hardware = config["hardware"]
    sequence = config["sequence"]
    training = config["training"]
    uses_split_gpu_pool = method["requires_teacher"] or method.get("reserves_teacher_gpus", False)
    actor_gpus_per_node = (
        hardware["actor_gpus_per_node"]
        if uses_split_gpu_pool
        else hardware["standalone_actor_gpus_per_node"]
    )

    agent = config.get("agent", {})
    if agent.get("enabled", False):
        if method["backend"] != "verl_ppo":
            raise ConfigError(
                f"Protocol {config['protocol']['name']} requires online PPO-style rollout; "
                f"{method['name']} is an offline backend"
            )
        if config["rollout"]["engine"] != "vllm" or config["rollout"]["mode"] != "async":
            raise ConfigError("Online Text-to-SQL agent rollout requires rollout.engine=vllm and rollout.mode=async")
        if not isinstance(agent.get("max_tool_calls"), int) or agent["max_tool_calls"] < 1:
            raise ConfigError("agent.max_tool_calls must be a positive integer")
        if not isinstance(agent.get("num_workers"), int) or agent["num_workers"] < 1:
            raise ConfigError("agent.num_workers must be a positive integer")
        agent_loop_path = _resolve_repo_path(agent["config_path"], field="agent.config_path")
        if not agent_loop_path.is_file():
            raise ConfigError(f"Agent-loop config does not exist: {agent_loop_path}")
        config["agent"]["config_path"] = str(agent_loop_path)
        if config["reward"]["function"] != "compute_score_multiturn":
            raise ConfigError("Online Text-to-SQL agent protocol requires reward.function=compute_score_multiturn")

    for field in ("train_path", "eval_path"):
        path = _resolve_repo_path(config["data"][field], field=f"data.{field}")
        if not path.is_file():
            raise ConfigError(f"Dataset path does not exist: {path}")
        config["data"][field] = str(path)

    for split_name, raw_path in config["data"]["split_paths"].items():
        split_path = _resolve_repo_path(raw_path, field=f"data.split_paths.{split_name}")
        if not split_path.is_file():
            raise ConfigError(f"Dataset split path does not exist: {split_path}")
        config["data"]["split_paths"][split_name] = str(split_path)

    reward_path = _resolve_repo_path(config["reward"]["path"], field="reward.path")
    config["reward"]["path"] = str(reward_path)
    database_root = _resolve_repo_path(config["reward"]["kwargs"]["database_root"], field="reward.kwargs.database_root")
    if not database_root.is_dir():
        raise ConfigError(f"SQL database root does not exist: {database_root}")
    config["reward"]["kwargs"]["database_root"] = str(database_root)
    if method["backend"] == "verl_ppo":
        _validate_reward_module(reward_path, config["reward"]["function"])

    student_ref, student_local = _model_location(config["model"]["student"], field="model.student")
    config["model"]["student"]["path"] = student_ref
    teacher_local: Path | None = None
    if method["requires_teacher"]:
        teacher_ref, teacher_local = _model_location(config["model"]["teacher"], field="model.teacher")
        config["model"]["teacher"]["path"] = teacher_ref
        if config["validation"]["require_exact_tokenizer_for_opd"]:
            compatibility = config["model"].get("compatibility", {})
            if compatibility.get("tokenizer") != "exact" or compatibility.get("vocabulary") != "exact":
                raise ConfigError("OPD model profile must declare exact tokenizer and vocabulary compatibility")
            if student_local is not None and teacher_local is not None:
                _validate_local_tokenizers(student_local, teacher_local)
            else:
                warnings.append(
                    "Exact OPD tokenizer compatibility is declared but deferred because at least one model is a remote id"
                )

    if sequence["max_model_length"] < sequence["max_prompt_length"] + sequence["max_response_length"] + 1:
        raise ConfigError("sequence.max_model_length must cover prompt + response + one token")
    if sequence["max_tokens_per_gpu"] < sequence["max_model_length"]:
        raise ConfigError("sequence.max_tokens_per_gpu must be at least sequence.max_model_length")
    for key in ("global_batch_size", "micro_batch_size_per_gpu", "total_steps", "total_epochs", "save_freq"):
        if not isinstance(training[key], int) or training[key] <= 0:
            raise ConfigError(f"training.{key} must be a positive integer")
    training_workers = hardware["sft"]["gpus_per_node"] if method["backend"] == "verl_sft" else actor_gpus_per_node
    if training["global_batch_size"] % training_workers != 0:
        raise ConfigError(
            f"training.global_batch_size must be divisible by the {training_workers} student training workers"
        )
    tensor_parallel_size = hardware["actor"]["tensor_parallel_size"]
    if tensor_parallel_size <= 0 or actor_gpus_per_node % tensor_parallel_size != 0:
        raise ConfigError("hardware.actor.tensor_parallel_size must be positive and divide the actor GPU count")
    if method["backend"] == "verl_ppo":
        if training["ppo_mini_batch_size"] > training["global_batch_size"]:
            raise ConfigError("training.ppo_mini_batch_size cannot exceed training.global_batch_size")
        if method["name"] in {"grpo_exec", "ropd"} and config["rollout"]["n"] < 2:
            raise ConfigError(f"{method['name']} requires rollout.n >= 2")
    _validate_teacher_batch_divisibility(method, training, config["rollout"], hardware)
    if uses_split_gpu_pool:
        requested = actor_gpus_per_node + hardware["teacher_gpus_per_node"]
        if requested > hardware["total_gpus_per_node"]:
            raise ConfigError(
                f"{method['name']} requests {requested} actor/teacher-or-judge GPUs, "
                f"but hardware profile provides {hardware['total_gpus_per_node']}"
            )
    elif actor_gpus_per_node > hardware["total_gpus_per_node"]:
        raise ConfigError("Actor GPU count exceeds the hardware profile")
    if hardware["sft"]["gpus_per_node"] > hardware["total_gpus_per_node"]:
        raise ConfigError("SFT GPU count exceeds the hardware profile")
    if method["name"] == "gold_sft" and "hf_model" not in training["checkpoint"]["save_contents"]:
        raise ConfigError("Gold-SFT checkpoints must include hf_model")
    if method["name"] == "ropd":
        ropd = config.get("ropd")
        if not isinstance(ropd, dict):
            raise ConfigError("ROPD method config must define a ropd mapping")
        if ropd["teacher_provider"] not in {"openai_compatible", "offline_index"}:
            raise ConfigError("ropd.teacher_provider must be openai_compatible or offline_index")
        if ropd["judge_profile"] not in {"openai_default", "dashscope", "local_vllm"}:
            raise ConfigError("ropd.judge_profile must be openai_default, dashscope, or local_vllm")
        if not isinstance(ropd["teacher_answer_count"], int) or ropd["teacher_answer_count"] < 1:
            raise ConfigError("ropd.teacher_answer_count must be a positive integer")
        if not isinstance(ropd["max_concurrency"], int) or ropd["max_concurrency"] < 1:
            raise ConfigError("ropd.max_concurrency must be a positive integer")
        visible_actor_gpus = [
            item.strip()
            for item in str(hardware.get("ropd_actor_cuda_visible_devices", "")).split(",")
            if item.strip()
        ]
        if len(visible_actor_gpus) != actor_gpus_per_node or len(set(visible_actor_gpus)) != len(
            visible_actor_gpus
        ):
            raise ConfigError(
                "hardware.ropd_actor_cuda_visible_devices must list exactly "
                f"{actor_gpus_per_node} unique actor GPUs"
            )
        for role_model in ("teacher_model", "rubricator_model", "verifier_model"):
            if not isinstance(ropd[role_model], str) or not ropd[role_model].strip():
                raise ConfigError(f"ropd.{role_model} must be a non-empty model name")
        if ropd["teacher_provider"] == "offline_index":
            index_path = ropd.get("teacher_index_path")
            if not index_path:
                raise ConfigError("ropd.teacher_index_path is required for offline_index")
            resolved_index_path = _resolve_repo_path(index_path, field="ropd.teacher_index_path")
            if not resolved_index_path.is_file():
                raise ConfigError(f"ROPD teacher index does not exist: {resolved_index_path}")
            ropd["teacher_index_path"] = str(resolved_index_path)
        if ropd["judge_profile"] == "openai_default" and not os.environ.get("OPENAI_API_KEY"):
            message = "ROPD openai_default requires OPENAI_API_KEY when the training command executes"
            if execute:
                raise ConfigError(message)
            warnings.append(message)
        if ropd["judge_profile"] == "dashscope" and not os.environ.get("DASHSCOPE_API_KEY"):
            message = "ROPD dashscope requires DASHSCOPE_API_KEY when the training command executes"
            if execute:
                raise ConfigError(message)
            warnings.append(message)
        if ropd["judge_profile"] == "local_vllm":
            base_url = os.environ.get("ROPD_VLLM_BASE_URL", "http://127.0.0.1:18080/v1")
            warnings.append(f"ROPD local_vllm judge must be reachable at {base_url} before --run")

    _validate_parquet(config, warnings)
    return warnings


def _hashable_config(config: dict[str, Any]) -> dict[str, Any]:
    value = copy.deepcopy(config)
    value.pop("runtime", None)
    # Launch-time controls: must not change run identity / output directory.
    value["run"].pop("output_root", None)
    value["run"].pop("tag", None)
    value["run"].pop("resume_mode", None)
    value["run"].pop("resume_from_path", None)
    value["run"].pop("reuse_output_dir", None)
    return value


def _safe_name(value: str) -> str:
    return SAFE_NAME_RE.sub("-", value).strip("-")


def add_runtime_identity(config: dict[str, Any]) -> None:
    canonical = json.dumps(_hashable_config(config), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    config_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:8]
    selections = config["runtime"]["selections"]
    seed = config["runtime"]["seed"]
    run_leaf = f"seed-{seed:04d}__cfg-{config_hash}"
    tag = config["run"].get("tag")
    if tag:
        run_leaf += f"__{_safe_name(str(tag))}"
    output_root = _resolve_repo_path(config["run"]["output_root"], field="run.output_root")
    output_dir = (
        output_root
        / _safe_name(config["protocol"]["name"])
        / _safe_name(selections["model"])
        / _safe_name(selections["method"])
        / _safe_name(selections["budget"])
        / run_leaf
    )
    reuse = config["run"].get("reuse_output_dir")
    if reuse:
        reuse_path = _resolve_repo_path(str(reuse), field="run.reuse_output_dir")
        if not reuse_path.is_dir():
            raise ConfigError(f"run.reuse_output_dir does not exist: {reuse_path}")
        output_dir = reuse_path
        # Prefer the cfg hash encoded in the reused directory name when present.
        leaf = reuse_path.name
        if "__cfg-" in leaf:
            config_hash = leaf.split("__cfg-")[-1].split("__")[0]
    config["runtime"].update(
        {
            "config_hash": config_hash,
            "run_name": (
                f"{config['protocol']['name']}__{selections['model']}__{selections['method']}__"
                f"{selections['budget']}__seed-{seed:04d}__cfg-{config_hash}"
            ),
            "output_dir": str(output_dir),
            "repo_root": str(REPO_ROOT),
        }
    )


def build_command(config: dict[str, Any]) -> CommandSpec:
    backend = config["method"]["backend"]
    if backend == "verl_sft":
        return build_sft_command(config, REPO_ROOT)
    if backend == "verl_ppo":
        return build_ppo_command(config, REPO_ROOT)
    raise ConfigError(f"Unsupported backend: {backend!r}")


def _git_metadata() -> dict[str, Any]:
    def git(*args: str) -> str:
        result = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False
        )
        return result.stdout.strip() if result.returncode == 0 else ""

    status = git("status", "--short")
    return {
        "commit": git("rev-parse", "HEAD"),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status),
        "status": status.splitlines(),
    }


def write_metadata(config: dict[str, Any], command: CommandSpec, *, execute: bool) -> Path:
    output_dir = Path(config["runtime"]["output_dir"])
    resolved_path = output_dir / "resolved.yaml"
    command_path = output_dir / "command.json"
    existing_command: dict[str, Any] | None = None
    if command_path.is_file():
        try:
            existing_command = json.loads(command_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"Cannot read existing command record {command_path}: {exc}") from exc
    has_training_state = (output_dir / "checkpoints").exists()
    prepared_dry_run = bool(existing_command) and not existing_command.get("execute_requested") and not has_training_state
    resume_mode = config["run"].get("resume_mode", "disable")
    if execute and output_dir.exists() and resume_mode == "disable" and not prepared_dry_run:
        raise ConfigError(
            f"Run directory already exists and resume is disabled: {output_dir}. "
            "Pass run.resume_mode=auto (or resume_path) to continue, or change seed/config/tag."
        )
    if execute and resume_mode in {"auto", "resume_path"} and not has_training_state and output_dir.exists() and not prepared_dry_run:
        # Allow resume flags on a fresh dir (falls back to scratch), but warn via stdout later.
        pass
    output_dir.mkdir(parents=True, exist_ok=True)
    serialized = yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
    if resolved_path.exists() and resolved_path.read_text(encoding="utf-8") != serialized:
        if resume_mode == "disable":
            raise ConfigError(f"Existing resolved config differs despite identical run identity: {resolved_path}")
        # Resume launches may flip run.resume_mode / paths without changing experiment identity.
    if not execute and existing_command and existing_command.get("execute_requested"):
        return output_dir
    resolved_path.write_text(serialized, encoding="utf-8")
    command_payload = command.as_dict()
    command_payload["execute_requested"] = execute
    command_path.write_text(
        json.dumps(command_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "git.json").write_text(
        json.dumps(_git_metadata(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return output_dir


def execute_command(command: CommandSpec) -> None:
    executable = command.argv[0]
    if shutil.which(executable) is None:
        raise ConfigError(f"Executable is not available on PATH: {executable}")
    env = os.environ.copy()
    for key, value in command.env.items():
        if key == "PYTHONPATH" and env.get(key):
            env[key] = value + os.pathsep + env[key]
        else:
            env[key] = value
    subprocess.run(command.argv, cwd=command.cwd, env=env, check=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("gold_sft", "opd", "ropd", "grpo_exec"), default="opd")
    parser.add_argument("--protocol", choices=("direct_v1", "agent_v1"), default="direct_v1")
    parser.add_argument("--budget", choices=("smoke", "main", "main200", "main500"), default="smoke")
    parser.add_argument("--model", default="qwen25coder7b_skyrlsql7b")
    parser.add_argument("--hardware", default="rtx5090x8")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run", action="store_true", help="Execute after validation; default is metadata-only dry-run")
    parser.add_argument("overrides", nargs="*", metavar="key=value")
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = compose_config(args)
        warnings = validate_and_resolve(config, execute=args.run)
        add_runtime_identity(config)
        command = build_command(config)
        output_dir = write_metadata(config, command, execute=args.run)
        for warning in warnings:
            print(f"WARNING: {warning}", file=sys.stderr)
        print(f"Resolved config: {output_dir / 'resolved.yaml'}")
        print(f"Command record: {output_dir / 'command.json'}")
        print(f"Command: {shlex.join(command.argv)}")
        if args.run:
            execute_command(command)
        else:
            print("Dry-run only. Pass --run to execute.")
        return 0
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    except subprocess.CalledProcessError as exc:
        print(f"Training command failed with exit code {exc.returncode}", file=sys.stderr)
        return exc.returncode or 1


if __name__ == "__main__":
    raise SystemExit(main())
