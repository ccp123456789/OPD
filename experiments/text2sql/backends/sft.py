from __future__ import annotations

from pathlib import Path
from typing import Any

from .common import CommandSpec, base_env, override


def build_sft_command(config: dict[str, Any], repo_root: Path) -> CommandSpec:
    data = config["data"]
    hardware = config["hardware"]
    method = config["method"]
    model = config["model"]
    optimizer = config["optimizer"]
    protocol = config["protocol"]
    runtime = config["runtime"]
    sequence = config["sequence"]
    training = config["training"]

    sft_hardware = hardware["sft"]
    argv = [
        "torchrun",
        "--standalone",
        f"--nnodes={hardware['nnodes']}",
        f"--nproc_per_node={sft_hardware['gpus_per_node']}",
        "-m",
        "verl.trainer.fsdp_sft_trainer",
        override("data.train_files", str(data["train_path"])),
        override("data.val_files", str(data["eval_path"])),
        override("data.train_batch_size", training["global_batch_size"]),
        override("data.micro_batch_size_per_gpu", training["micro_batch_size_per_gpu"]),
        override("data.train_max_samples", data["train_max_samples"]),
        override("data.val_max_samples", data["eval_max_samples"]),
        override("data.multiturn.enable", True),
        override("data.multiturn.messages_key", protocol["messages_key"]),
        override("data.max_length", sequence["max_prompt_length"] + sequence["max_response_length"]),
        override("data.truncation", data["truncation"]),
        override("data.shuffle", data["shuffle"], add=True),
        override("data.seed", runtime["seed"], add=True),
        override("model.partial_pretrain", model["student"]["path"]),
        override("model.fsdp_config.model_dtype", model["dtype"]),
        override("model.fsdp_config.cpu_offload", sft_hardware["cpu_offload"]),
        override("model.fsdp_config.offload_params", sft_hardware["offload_params"]),
        override("model.enable_gradient_checkpointing", sft_hardware["gradient_checkpointing"]),
        override("model.trust_remote_code", model["trust_remote_code"]),
        override("model.strategy", sft_hardware["strategy"]),
        override("use_remove_padding", sft_hardware["use_remove_padding"]),
        override("optim.lr", method["learning_rate"]),
        override("optim.betas", optimizer["betas"]),
        override("optim.weight_decay", optimizer["weight_decay"]),
        override("optim.clip_grad", optimizer["grad_clip"]),
        override("optim.lr_warmup_steps_ratio", optimizer["warmup_steps"] / max(training["total_steps"], 1)),
        override("optim.lr_scheduler", method["scheduler"]),
        override("trainer.project_name", config["project"]["name"]),
        override("trainer.experiment_name", runtime["run_name"]),
        override("trainer.default_local_dir", str(Path(runtime["output_dir"]) / "checkpoints")),
        override("trainer.total_training_steps", training["total_steps"]),
        override("trainer.total_epochs", training["total_epochs"]),
        override("trainer.save_freq", training["save_freq"]),
        override("trainer.test_freq", training["test_freq"]),
        override("trainer.seed", runtime["seed"]),
        override("trainer.nnodes", hardware["nnodes"]),
        override("trainer.n_gpus_per_node", sft_hardware["gpus_per_node"]),
        override("trainer.max_ckpt_to_keep", training["checkpoint"]["max_to_keep"]),
        override("trainer.resume_mode", config["run"]["resume_mode"]),
        override("trainer.logger", config["logging"]["backends"]),
        override("trainer.checkpoint.save_contents", training["checkpoint"]["save_contents"]),
    ]
    return CommandSpec(argv=argv, cwd=repo_root, env=base_env(config, repo_root))
