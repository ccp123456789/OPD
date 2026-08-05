from __future__ import annotations

from pathlib import Path
from typing import Any

from .common import CommandSpec, base_env, override


def build_ppo_command(config: dict[str, Any], repo_root: Path) -> CommandSpec:
    agent = config.get("agent", {"enabled": False})
    data = config["data"]
    evaluation = config["evaluation"]
    hardware = config["hardware"]
    method = config["method"]
    model = config["model"]
    optimizer = config["optimizer"]
    reward = config["reward"]
    rollout = config["rollout"]
    runtime = config["runtime"]
    sequence = config["sequence"]
    training = config["training"]
    actor_hw = hardware["actor"]
    uses_split_gpu_pool = method["requires_teacher"] or method.get("reserves_teacher_gpus", False)
    actor_gpus_per_node = (
        hardware["actor_gpus_per_node"]
        if uses_split_gpu_pool
        else hardware["standalone_actor_gpus_per_node"]
    )

    # Checkpoint selection must use Spider-dev only. The final and robustness
    # splits are intentionally unavailable to the trainer so they cannot be
    # consulted repeatedly during optimization.
    development_sources = evaluation.get("development_sources")
    if development_sources != ["spider_dev"]:
        raise ValueError(
            "PPO trainer validation must contain only evaluation.development_sources=[spider_dev]"
        )
    validation_files = [str(data["split_paths"][source]) for source in development_sources]

    argv = [
        "python3",
        "-m",
        "verl.trainer.main_ppo",
        *(["--config-name", "ropd"] if method["name"] == "ropd" else []),
        override("algorithm.adv_estimator", method["advantage_estimator"]),
        override("algorithm.use_kl_in_reward", False),
        override("data.train_files", [str(data["train_path"])]),
        override("data.val_files", validation_files),
        override("data.train_batch_size", training["global_batch_size"]),
        override("data.train_max_samples", data["train_max_samples"]),
        override("data.val_max_samples", data["eval_max_samples"]),
        override("data.val_batch_size", evaluation["batch_size"]),
        override("data.validation_shuffle", evaluation["shuffle"]),
        override("data.max_prompt_length", sequence["max_prompt_length"]),
        override("data.max_response_length", sequence["max_response_length"]),
        override("data.filter_overlong_prompts", False),
        override("data.truncation", data["truncation"]),
        override("data.shuffle", data["shuffle"]),
        override("data.seed", runtime["seed"]),
        override("data.return_raw_chat", True),
        override("actor_rollout_ref.model.path", model["student"]["path"]),
        override("actor_rollout_ref.model.trust_remote_code", model["trust_remote_code"]),
        override("actor_rollout_ref.model.use_remove_padding", actor_hw["use_remove_padding"]),
        override("actor_rollout_ref.model.enable_gradient_checkpointing", actor_hw["gradient_checkpointing"]),
        override("actor_rollout_ref.model.enable_activation_offload", actor_hw["activation_offload"]),
        override("actor_rollout_ref.model.lora_rank", model.get("lora", {}).get("rank", 0)),
        override("actor_rollout_ref.model.lora_alpha", model.get("lora", {}).get("alpha", 16)),
        override("actor_rollout_ref.model.target_modules", model.get("lora", {}).get("target_modules", "all-linear")),
        override("actor_rollout_ref.actor.use_torch_compile", actor_hw["use_torch_compile"]),
        override("actor_rollout_ref.actor.optim.lr", method["learning_rate"]),
        override("actor_rollout_ref.actor.optim.betas", optimizer["betas"]),
        override("actor_rollout_ref.actor.optim.weight_decay", optimizer["weight_decay"]),
        override("actor_rollout_ref.actor.optim.lr_warmup_steps", optimizer["warmup_steps"]),
        override("actor_rollout_ref.actor.optim.lr_scheduler_type", method["scheduler"]),
        override("actor_rollout_ref.actor.grad_clip", optimizer["grad_clip"]),
        override("actor_rollout_ref.actor.ppo_mini_batch_size", training["ppo_mini_batch_size"]),
        override("actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu", training["micro_batch_size_per_gpu"]),
        override("actor_rollout_ref.actor.use_dynamic_bsz", True),
        override("actor_rollout_ref.actor.ppo_max_token_len_per_gpu", sequence["max_tokens_per_gpu"]),
        override("actor_rollout_ref.actor.fsdp_config.param_offload", actor_hw["param_offload"]),
        override("actor_rollout_ref.actor.fsdp_config.optimizer_offload", actor_hw["optimizer_offload"]),
        override("actor_rollout_ref.actor.fsdp_config.model_dtype", model["dtype"]),
        override("actor_rollout_ref.rollout.name", rollout["engine"]),
        override("actor_rollout_ref.rollout.mode", rollout["mode"]),
        override("actor_rollout_ref.rollout.tensor_model_parallel_size", actor_hw["tensor_parallel_size"]),
        override("actor_rollout_ref.rollout.gpu_memory_utilization", actor_hw["rollout_gpu_memory_utilization"]),
        override("actor_rollout_ref.rollout.n", rollout["n"]),
        override("actor_rollout_ref.rollout.temperature", rollout["temperature"]),
        override("actor_rollout_ref.rollout.top_p", rollout["top_p"]),
        override("actor_rollout_ref.rollout.top_k", rollout["top_k"]),
        override("actor_rollout_ref.rollout.repetition_penalty", rollout["repetition_penalty"]),
        override("actor_rollout_ref.rollout.max_model_len", sequence["max_model_length"]),
        override("actor_rollout_ref.rollout.max_num_batched_tokens", sequence["max_tokens_per_gpu"]),
        override("actor_rollout_ref.rollout.max_num_seqs", actor_hw["max_num_seqs"]),
        override("actor_rollout_ref.rollout.log_prob_use_dynamic_bsz", True),
        override("actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu", sequence["max_tokens_per_gpu"]),
        override("actor_rollout_ref.rollout.calculate_log_probs", rollout["calculate_log_probs"]),
        override("actor_rollout_ref.rollout.enable_prefix_caching", rollout["enable_prefix_caching"]),
    ]

    if agent["enabled"]:
        # The custom SkySQL loop uses textual <sql>/<observation>/<solution>
        # boundaries rather than OpenAI function calls.  Async mode is still
        # required because each trajectory alternates model generation and
        # live SQLite execution.
        argv.extend(
            [
                override("actor_rollout_ref.rollout.multi_turn.enable", True),
                override(
                    "actor_rollout_ref.rollout.multi_turn.max_assistant_turns",
                    agent["max_tool_calls"] + 1,
                ),
                override(
                    "actor_rollout_ref.rollout.multi_turn.max_user_turns",
                    agent["max_tool_calls"],
                ),
                override("actor_rollout_ref.rollout.agent.num_workers", agent["num_workers"]),
                override("data.dataloader_num_workers", agent["dataloader_num_workers"]),
                override("actor_rollout_ref.rollout.agent.default_agent_loop", agent["name"]),
                override(
                    "actor_rollout_ref.rollout.agent.agent_loop_config_path",
                    str(agent["config_path"]),
                ),
                override(
                    "actor_rollout_ref.rollout.agent.compute_reward_in_agent_loop",
                    agent["compute_reward_in_agent_loop"],
                ),
            ]
        )

    lora = model.get("lora") or {}
    if int(lora.get("rank", 0) or 0) > 0:
        # Required for vLLM + LoRA hybrid (see verl grpo_lora examples).
        argv.extend(
            [
                override("actor_rollout_ref.rollout.load_format", lora.get("load_format", "safetensors")),
                override("actor_rollout_ref.rollout.layered_summon", lora.get("layered_summon", True)),
            ]
        )

    argv.extend(
        [
            override("actor_rollout_ref.rollout.val_kwargs.do_sample", evaluation["do_sample"]),
            override("actor_rollout_ref.rollout.val_kwargs.n", evaluation["n"]),
            override("actor_rollout_ref.rollout.val_kwargs.temperature", evaluation["temperature"]),
            override("actor_rollout_ref.rollout.val_kwargs.top_p", evaluation["top_p"]),
            override("actor_rollout_ref.rollout.val_kwargs.top_k", evaluation["top_k"]),
            override("actor_rollout_ref.rollout.val_kwargs.max_tokens", sequence["max_response_length"], add=True),
            override("actor_rollout_ref.ref.fsdp_config.param_offload", True),
            override("custom_reward_function.path", str(reward["path"])),
            override("custom_reward_function.name", reward["function"]),
            override(
                "custom_reward_function.reward_kwargs.database_root",
                str(reward["kwargs"]["database_root"]),
                add=True,
            ),
            override("custom_reward_function.reward_kwargs.timeout_ms", reward["kwargs"]["timeout_ms"], add=True),
            override(
                "custom_reward_function.reward_kwargs.empty_gold_policy",
                reward["kwargs"]["empty_gold_policy"],
                add=True,
            ),
            override(
                "custom_reward_function.reward_kwargs.require_solution_tag",
                reward["kwargs"]["require_solution_tag"],
                add=True,
            ),
            # Validation is executable SQL correctness for every method. In
            # particular, it cannot reuse OPD Teacher logits or instantiate
            # ROPD Teacher/Rubricator/Verifier clients.
            # Hydra's override grammar does not accept JSON mappings with
            # quoted keys here.  Add the two scalar leaves independently so
            # this works both for the ordinary PPO config (where the mapping
            # is absent) and the dedicated ROPD config (where it exists).
            override("val_reward_manager.source", "register", force=True),
            override("val_reward_manager.name", evaluation["reward_manager"], force=True),
            override("reward_model.val_reward_kwargs", evaluation["reward_kwargs"], force=True),
            override("reward_model.reward_manager", reward["manager"]),
            override("reward_model.launch_reward_fn_async", reward["launch_async"]),
            override("trainer.project_name", config["project"]["name"]),
            override("trainer.experiment_name", runtime["run_name"]),
            override("trainer.default_local_dir", str(Path(runtime["output_dir"]) / "checkpoints")),
            override("trainer.rollout_data_dir", str(Path(runtime["output_dir"]) / "rollouts")),
            override("trainer.validation_data_dir", str(Path(runtime["output_dir"]) / "validation")),
            override("trainer.total_training_steps", training["total_steps"]),
            override("trainer.total_epochs", training["total_epochs"]),
            override("trainer.save_freq", training["save_freq"]),
            override("trainer.test_freq", training["test_freq"]),
            override("trainer.val_before_train", training["val_before_train"]),
            override("trainer.n_gpus_per_node", actor_gpus_per_node),
            override("trainer.nnodes", hardware["nnodes"]),
            override("trainer.logger", config["logging"]["backends"]),
            override("actor_rollout_ref.actor.checkpoint.save_contents", training["checkpoint"]["save_contents"]),
            override("trainer.max_actor_ckpt_to_keep", training["checkpoint"]["max_to_keep"]),
            override("trainer.resume_mode", config["run"]["resume_mode"]),
        ]
    )
    resume_from_path = config["run"].get("resume_from_path")
    if resume_from_path:
        argv.append(override("trainer.resume_from_path", resume_from_path))

    # Hardcoded (not in hashed YAML): raise PG watchdog above the 600s default that
    # killed this host during long teacher compute_rm_score ALLREDUCE stalls.
    # Use ++ because verl defaults may already define these keys.
    argv.append(override("actor_rollout_ref.nccl_timeout", 1800, force=True))

    if method["name"] == "opd":
        teacher_hw = hardware["teacher"]
        argv.extend(
            [
                override("actor_rollout_ref.rollout.log_prob_top_k", method["log_prob_top_k"], add=True),
                override("actor_rollout_ref.rollout.top_k_strategy", method["top_k_strategy"], add=True),
                override("actor_rollout_ref.rollout.reward_weight_mode", method["reward_weight_mode"], add=True),
                override("actor_rollout_ref.rollout.teacher_temperature", method["teacher_temperature"], add=True),
                override("reward_model.enable", True),
                override("reward_model.enable_resource_pool", method["reward_model_resource_pool"]),
                override("reward_model.n_gpus_per_node", hardware["teacher_gpus_per_node"]),
                override("reward_model.nnodes", hardware["nnodes"]),
                override("reward_model.model.path", model["teacher"]["path"]),
                override("reward_model.model.input_tokenizer", None),
                override("reward_model.model.trust_remote_code", model["trust_remote_code"]),
                override("reward_model.model.use_remove_padding", teacher_hw["use_remove_padding"]),
                override("reward_model.model.fsdp_config.param_offload", teacher_hw["param_offload"]),
                override("reward_model.model.dtype", model["dtype"], add=True),
                override("reward_model.micro_batch_size_per_gpu", teacher_hw["micro_batch_size_per_gpu"]),
                override("reward_model.max_length", sequence["max_model_length"]),
                override("reward_model.use_dynamic_bsz", teacher_hw["use_dynamic_batching"]),
                override("reward_model.forward_max_token_len_per_gpu", sequence["max_tokens_per_gpu"]),
                override(
                    "reward_model.compute_teacher_entropy",
                    method["compute_teacher_entropy"],
                    add=True,
                ),
                override(
                    "reward_model.teacher_entropy_chunk_size",
                    method["teacher_entropy_chunk_size"],
                    add=True,
                ),
                override("reward_model.nccl_timeout", 1800, force=True),
            ]
        )
    else:
        argv.extend(
            [
                override("actor_rollout_ref.rollout.log_prob_top_k", method["log_prob_top_k"], add=True),
                override("reward_model.enable", False),
            ]
        )
        if method["name"] == "ropd":
            ropd = config["ropd"]
            argv.extend(
                [
                    override(
                        "reward_model.reward_kwargs.ropd.teacher_answer_count",
                        ropd["teacher_answer_count"],
                    ),
                    override("reward_model.reward_kwargs.ropd.max_concurrency", ropd["max_concurrency"]),
                    override(
                        "reward_model.reward_kwargs.ropd.provider_resolution.overrides.global.profile",
                        ropd["judge_profile"],
                        add=True,
                    ),
                    override(
                        "reward_model.reward_kwargs.ropd.provider_resolution.overrides.teacher.provider",
                        ropd["teacher_provider"],
                    ),
                    override(
                        "reward_model.reward_kwargs.ropd.provider_resolution.overrides.teacher.model",
                        ropd["teacher_model"],
                        add=True,
                    ),
                    override(
                        "reward_model.reward_kwargs.ropd.provider_resolution.overrides.rubricator.model",
                        ropd["rubricator_model"],
                        add=True,
                    ),
                    override(
                        "reward_model.reward_kwargs.ropd.provider_resolution.overrides.verifier.model",
                        ropd["verifier_model"],
                        add=True,
                    ),
                    override(
                        "reward_model.reward_kwargs.ropd.debug.output_dir",
                        str(Path(runtime["output_dir"]) / "ropd_debug"),
                        add=True,
                    ),
                ]
            )
            if ropd.get("teacher_index_path"):
                argv.append(
                    override(
                        "reward_model.reward_kwargs.ropd.provider_resolution.overrides.teacher.index_path",
                        ropd["teacher_index_path"],
                        add=True,
                    )
                )

    env = base_env(config, repo_root)
    if method["name"] == "ropd":
        # The judge server is an external process. Hide its GPUs from Ray so
        # actor workers cannot be scheduled onto the judge pool.
        env["CUDA_VISIBLE_DEVICES"] = hardware["ropd_actor_cuda_visible_devices"]
    return CommandSpec(argv=argv, cwd=repo_root, env=env)
