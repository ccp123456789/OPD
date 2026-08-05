from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
import yaml


TEXT2SQL_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = TEXT2SQL_ROOT / "configs"
sys.path.insert(0, str(TEXT2SQL_ROOT))

from backends.ppo import build_ppo_command  # noqa: E402


def _deep_merge(base, update):
    merged = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _load(group: str, name: str):
    path = CONFIG_ROOT / group / f"{name}.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _config(*, protocol: str, method: str, budget: str = "main"):
    model = "qwen25coder3b_qwen25coder7b" if method == "opd" else "qwen25coder3b"
    config = yaml.safe_load((CONFIG_ROOT / "base.yaml").read_text(encoding="utf-8"))
    for group, name in (
        ("protocol", protocol),
        ("model", model),
        ("hardware", "rtx5090x8"),
        ("budget", budget),
        ("method", method),
    ):
        config = _deep_merge(config, _load(group, name))
    config["runtime"] = {
        "seed": 42,
        "run_name": "validation-test",
        "output_dir": "/tmp/validation-test",
    }
    return config


def _argument(argv: list[str], key: str) -> str:
    prefixes = (f"{key}=", f"+{key}=", f"++{key}=")
    matches = [value for value in argv if value.startswith(prefixes)]
    assert len(matches) == 1, (key, matches)
    return matches[0].split("=", 1)[1]


@pytest.mark.parametrize("protocol", ["direct_v1", "agent_v1"])
@pytest.mark.parametrize("method", ["grpo_exec", "opd", "ropd"])
def test_trainer_validation_is_spider_dev_execution_only(protocol, method):
    config = _config(protocol=protocol, method=method)
    command = build_ppo_command(config, Path("/repo"))

    expected_dev = [config["data"]["split_paths"]["spider_dev"]]
    assert json.loads(_argument(command.argv, "data.val_files")) == expected_dev
    rendered_command = "\n".join(command.argv)
    for source in ("spider_test", "spider_dk", "spider_realistic", "spider_syn"):
        assert config["data"]["split_paths"][source] not in rendered_command

    assert _argument(command.argv, "val_reward_manager.source") == "register"
    assert _argument(command.argv, "val_reward_manager.name") == "naive"
    assert json.loads(_argument(command.argv, "reward_model.val_reward_kwargs")) == {}
    assert _argument(command.argv, "custom_reward_function.name") == config["reward"]["function"]
    assert _argument(command.argv, "custom_reward_function.reward_kwargs.database_root") == str(
        config["reward"]["kwargs"]["database_root"]
    )
    assert _argument(command.argv, "data.val_batch_size") == "32"
    assert _argument(command.argv, "data.validation_shuffle") == "false"
    assert _argument(command.argv, "trainer.val_before_train") == "true"
    assert _argument(command.argv, "trainer.test_freq") == "20"
    assert _argument(command.argv, "trainer.save_freq") == "20"


def test_smoke_runs_small_real_validation_at_each_checkpoint():
    config = _config(protocol="agent_v1", method="grpo_exec", budget="smoke")
    command = build_ppo_command(config, Path("/repo"))

    assert _argument(command.argv, "data.val_max_samples") == "8"
    assert _argument(command.argv, "trainer.val_before_train") == "true"
    assert _argument(command.argv, "trainer.test_freq") == "1"
    assert _argument(command.argv, "trainer.save_freq") == "1"
    assert _argument(command.argv, "actor_rollout_ref.rollout.multi_turn.enable") == "true"


def test_opd_disables_teacher_entropy_with_a_safe_opt_in_chunk():
    config = _config(protocol="agent_v1", method="opd")
    command = build_ppo_command(config, Path("/repo"))

    assert config["method"]["compute_teacher_entropy"] is False
    assert config["method"]["teacher_entropy_chunk_size"] == 64
    assert _argument(command.argv, "reward_model.compute_teacher_entropy") == "false"
    assert _argument(command.argv, "reward_model.teacher_entropy_chunk_size") == "64"


@pytest.mark.parametrize(
    ("budget", "expected_frequency"),
    [("main", 20), ("main200", 20), ("main500", 50)],
)
def test_production_validation_and_checkpoint_frequencies_match(budget, expected_frequency):
    config = _config(protocol="direct_v1", method="grpo_exec", budget=budget)

    assert config["training"]["test_freq"] == expected_frequency
    assert config["training"]["save_freq"] == expected_frequency
    assert config["data"]["eval_max_samples"] == -1


def test_trainer_rejects_final_or_robustness_splits():
    config = _config(protocol="direct_v1", method="grpo_exec")
    config["evaluation"]["development_sources"] = ["spider_dev", "spider_test"]

    with pytest.raises(ValueError, match="Spider-dev only|spider_dev"):
        build_ppo_command(config, Path("/repo"))
