"""Shared protocol contract for the direct, single-turn Text-to-SQL task.

``direct_v1`` deliberately has no tool calls and no hidden/synthetic chain of
thought.  A model receives one system message and one user message, then emits
one executable SQLite query enclosed by a single ``<solution>`` block.

This module has no third-party dependencies so data preparation, training,
reward code, and evaluation can import the exact same formatter/parser.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import PurePosixPath
from typing import Any


PROTOCOL_NAME = "direct_v1"
SOLUTION_OPEN = "<solution>"
SOLUTION_CLOSE = "</solution>"

SYSTEM_PROMPT = """You are an expert Text-to-SQL system.
Given a SQLite database schema and a natural-language question, return exactly one executable SQLite query that answers the question.
Do not use tools. Do not include reasoning, analysis, explanations, comments about the answer, or Markdown code fences.
Your entire response must be exactly one <solution>...</solution> block containing only the SQL query."""

_SOLUTION_PATTERN = re.compile(
    rf"\A{re.escape(SOLUTION_OPEN)}\s*(?P<sql>.*?)\s*{re.escape(SOLUTION_CLOSE)}\Z",
    flags=re.DOTALL,
)
_FORBIDDEN_ROLES = frozenset({"tool", "function", "observation"})


class ProtocolError(ValueError):
    """Raised when a row or model response violates ``direct_v1``."""


def _require_text(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise ProtocolError(f"{field} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ProtocolError(f"{field} must not be empty")
    return value


def format_solution(sql: str) -> str:
    """Return the canonical direct response for a gold SQL query."""

    normalized_sql = _require_text(sql, "sql").strip()
    if SOLUTION_OPEN in normalized_sql or SOLUTION_CLOSE in normalized_sql:
        raise ProtocolError("sql must not contain solution protocol tags")
    return f"{SOLUTION_OPEN}\n{normalized_sql}\n{SOLUTION_CLOSE}"


def parse_solution(response: str, *, require_canonical: bool = False) -> str:
    """Extract SQL from a response containing exactly one solution block.

    Whitespace inside the outer tags is accepted for model evaluation.  Data
    generation can set ``require_canonical=True`` to require byte-for-byte
    equality with :func:`format_solution`.
    """

    text = _require_text(response, "response")
    match = _SOLUTION_PATTERN.fullmatch(text)
    if match is None:
        raise ProtocolError("response must contain exactly one <solution>...</solution> block and no other text")

    sql = match.group("sql").strip()
    if not sql:
        raise ProtocolError("solution SQL must not be empty")
    if SOLUTION_OPEN in sql or SOLUTION_CLOSE in sql:
        raise ProtocolError("nested or repeated solution tags are not allowed")
    if require_canonical and text != format_solution(sql):
        raise ProtocolError("response is not in canonical direct_v1 formatting")
    return sql


def build_prompt(user_content: str) -> list[dict[str, str]]:
    """Build the two-message, tool-free prompt used by every consumer."""

    content = _require_text(user_content, "user_content")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def build_messages(prompt: Sequence[Mapping[str, Any]], response: str) -> list[dict[str, str]]:
    """Build a supervised conversation from a validated direct prompt."""

    normalized_prompt = validate_prompt(prompt)
    parse_solution(response, require_canonical=True)
    return normalized_prompt + [{"role": "assistant", "content": response}]


def validate_prompt(prompt: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    """Validate and normalize the direct system/user prompt."""

    if isinstance(prompt, (str, bytes)) or not isinstance(prompt, Sequence):
        raise ProtocolError("prompt must be a sequence of message mappings")
    if len(prompt) != 2:
        raise ProtocolError(f"direct_v1 prompt must contain exactly 2 messages, got {len(prompt)}")

    normalized: list[dict[str, str]] = []
    expected_roles = ("system", "user")
    for index, (message, expected_role) in enumerate(zip(prompt, expected_roles)):
        if not isinstance(message, Mapping):
            raise ProtocolError(f"prompt[{index}] must be a mapping")
        role = message.get("role")
        content = message.get("content")
        if role != expected_role:
            raise ProtocolError(f"prompt[{index}].role must be {expected_role!r}, got {role!r}")
        normalized.append({"role": role, "content": _require_text(content, f"prompt[{index}].content")})

    if normalized[0]["content"] != SYSTEM_PROMPT:
        raise ProtocolError("prompt system content does not match the direct_v1 system prompt")
    return normalized


def validate_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    """Validate a supervised system/user/assistant conversation."""

    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence):
        raise ProtocolError("messages must be a sequence of message mappings")
    if len(messages) != 3:
        raise ProtocolError(f"direct_v1 messages must contain exactly 3 messages, got {len(messages)}")

    prompt = validate_prompt(messages[:2])
    assistant = messages[2]
    if not isinstance(assistant, Mapping):
        raise ProtocolError("messages[2] must be a mapping")
    if assistant.get("role") != "assistant":
        raise ProtocolError(f"messages[2].role must be 'assistant', got {assistant.get('role')!r}")
    response = _require_text(assistant.get("content"), "messages[2].content")
    parse_solution(response, require_canonical=True)

    roles = {message["role"] for message in prompt} | {"assistant"}
    if roles & _FORBIDDEN_ROLES:
        raise ProtocolError("direct_v1 must not contain tool/function/observation roles")
    return prompt + [{"role": "assistant", "content": response}]


def validate_training_row(row: Mapping[str, Any]) -> None:
    """Validate cross-field invariants for a prepared direct_v1 row."""

    if row.get("protocol") != PROTOCOL_NAME:
        raise ProtocolError(f"protocol must be {PROTOCOL_NAME!r}, got {row.get('protocol')!r}")

    prompt = validate_prompt(row.get("prompt"))
    response = _require_text(row.get("response"), "response")
    sql = parse_solution(response, require_canonical=True)
    messages = validate_messages(row.get("messages"))
    if messages != prompt + [{"role": "assistant", "content": response}]:
        raise ProtocolError("messages must equal prompt followed by the response assistant message")

    extra_info = row.get("extra_info")
    if not isinstance(extra_info, Mapping):
        raise ProtocolError("extra_info must be a mapping")
    gt_sql = _require_text(extra_info.get("gt_sql"), "extra_info.gt_sql").strip()
    if sql != gt_sql:
        raise ProtocolError("response SQL must exactly match extra_info.gt_sql after outer whitespace stripping")

    db_path = _require_text(extra_info.get("db_path"), "extra_info.db_path")
    portable_db_path = PurePosixPath(db_path)
    if portable_db_path.is_absolute() or ".." in portable_db_path.parts or "\\" in db_path:
        raise ProtocolError("extra_info.db_path must be a relative POSIX path contained by database_root")
    if str(portable_db_path) != db_path or db_path in {".", ""}:
        raise ProtocolError("extra_info.db_path must use normalized relative POSIX syntax")
    _require_text(extra_info.get("source_db_path"), "extra_info.source_db_path")

    reward_model = row.get("reward_model")
    if not isinstance(reward_model, Mapping):
        raise ProtocolError("reward_model must be a mapping")
    ground_truth = _require_text(reward_model.get("ground_truth"), "reward_model.ground_truth").strip()
    if ground_truth != gt_sql:
        raise ProtocolError("reward_model.ground_truth must match extra_info.gt_sql")

    source_prompt = row.get("source_prompt")
    if isinstance(source_prompt, (str, bytes)) or not isinstance(source_prompt, Sequence) or not source_prompt:
        raise ProtocolError("source_prompt must preserve the non-empty canonical prompt")
    for index, message in enumerate(source_prompt):
        if not isinstance(message, Mapping):
            raise ProtocolError(f"source_prompt[{index}] must be a mapping")
        _require_text(message.get("role"), f"source_prompt[{index}].role")
        _require_text(message.get("content"), f"source_prompt[{index}].content")
