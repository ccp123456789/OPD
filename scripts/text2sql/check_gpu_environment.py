#!/usr/bin/env python3
"""Fail-fast checks for the OPD Text-to-SQL GPU training environment.

This script never downloads or loads model weights.  Run it after copying the
repository to the 8-GPU host and installing the local verl environment.
"""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import sys
from pathlib import Path
from typing import Any, Sequence


def import_version(module_name: str) -> tuple[Any | None, dict[str, Any]]:
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        return None, {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return module, {"ok": True, "version": str(getattr(module, "__version__", "unknown"))}


def atomic_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-python", default="3.12", help="Minimum Python version as MAJOR.MINOR.")
    parser.add_argument("--min-gpus", type=int, default=8)
    parser.add_argument("--required-name", default="RTX 5090")
    parser.add_argument(
        "--required-capability",
        default="12.0",
        help="Minimum CUDA compute capability as MAJOR.MINOR.",
    )
    parser.add_argument("--json-out", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    required_python = tuple(int(part) for part in args.min_python.split(".", maxsplit=1))
    if len(required_python) != 2:
        raise ValueError("--min-python must be formatted as MAJOR.MINOR")
    required_capability = tuple(int(part) for part in args.required_capability.split(".", maxsplit=1))
    if len(required_capability) != 2:
        raise ValueError("--required-capability must be formatted as MAJOR.MINOR")

    report: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {},
        "cuda": {},
        "errors": [],
    }
    if sys.version_info[:2] < required_python:
        report["errors"].append(
            f"Python {sys.version_info.major}.{sys.version_info.minor} is below "
            f"the required {required_python[0]}.{required_python[1]}"
        )
    modules = {}
    for name in ("torch", "transformers", "vllm", "ray", "pyarrow", "yaml"):
        module, status = import_version(name)
        modules[name] = module
        report["packages"][name] = status
        if not status["ok"]:
            report["errors"].append(f"Cannot import required package {name}: {status['error']}")

    torch = modules.get("torch")
    if torch is not None:
        cuda_available = bool(torch.cuda.is_available())
        device_count = int(torch.cuda.device_count()) if cuda_available else 0
        report["cuda"].update(
            {
                "available": cuda_available,
                "device_count": device_count,
                "torch_cuda_version": str(getattr(torch.version, "cuda", None)),
                "compiled_arch_list": list(torch.cuda.get_arch_list()) if cuda_available else [],
                "devices": [],
            }
        )
        if not cuda_available:
            report["errors"].append("torch.cuda.is_available() is false")
        if device_count < args.min_gpus:
            report["errors"].append(f"Expected at least {args.min_gpus} GPUs, found {device_count}")
        for index in range(device_count):
            name = str(torch.cuda.get_device_name(index))
            capability = tuple(int(value) for value in torch.cuda.get_device_capability(index))
            device = {
                "index": index,
                "name": name,
                "capability": f"{capability[0]}.{capability[1]}",
                "total_memory_bytes": int(torch.cuda.get_device_properties(index).total_memory),
            }
            report["cuda"]["devices"].append(device)
            if args.required_name and args.required_name.lower() not in name.lower():
                report["errors"].append(
                    f"GPU {index} is {name!r}; expected name containing {args.required_name!r}"
                )
            if capability < required_capability:
                report["errors"].append(
                    f"GPU {index} capability {capability[0]}.{capability[1]} is below "
                    f"{required_capability[0]}.{required_capability[1]}"
                )

        required_arch = f"sm_{required_capability[0]}{required_capability[1]}"
        arch_list = report["cuda"].get("compiled_arch_list", [])
        if cuda_available and required_arch not in arch_list:
            report["errors"].append(
                f"PyTorch was not compiled with {required_arch}; get_arch_list()={arch_list}"
            )

    report["ok"] = not report["errors"]
    if args.json_out:
        atomic_write(args.json_out, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
