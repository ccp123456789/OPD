from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CommandSpec:
    argv: list[str]
    cwd: Path
    env: dict[str, str]

    def as_dict(self) -> dict[str, Any]:
        return {
            "argv": self.argv,
            "cwd": str(self.cwd),
            "env": self.env,
        }


def hydra_value(value: Any) -> str:
    """Serialize a Python value as a shell-free Hydra override value."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return str(value)


def override(key: str, value: Any, *, add: bool = False, force: bool = False) -> str:
    if force:
        prefix = "++"
    elif add:
        prefix = "+"
    else:
        prefix = ""
    return f"{prefix}{key}={hydra_value(value)}"


def base_env(config: dict[str, Any], repo_root: Path) -> dict[str, str]:
    current_pythonpath = str(repo_root / "verl")
    return {
        "CUDA_VISIBLE_DEVICES": config["hardware"]["cuda_visible_devices"],
        "PYTHONPATH": current_pythonpath,
        "PYTHONUNBUFFERED": "1",
        "TOKENIZERS_PARALLELISM": "true",
        "NCCL_DEBUG": "WARN",
        "HYDRA_FULL_ERROR": "1",
    }

