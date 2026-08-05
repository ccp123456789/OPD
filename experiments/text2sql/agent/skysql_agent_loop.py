# Copyright 2026 The OPD Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Text-tag multi-turn AgentLoop for the SkySQL SQLite environment.

The model may emit ``<sql>...</sql>`` up to ``max_tool_calls`` times.  Each
query is executed locally against the sample's database and a compact
``<observation>...</observation>`` block is appended to the same trajectory.
The model finishes with ``<solution>...</solution>``.

Only model-generated tokens are policy actions (``response_mask == 1``).
Environment observations remain in ``input_ids``/``attention_mask`` so later
student and teacher forwards condition on them, but use
``response_mask == 0`` and therefore never become policy targets.

This environment intentionally uses no generic function-call parser or remote
tool server.  SkySQL's original protocol is text-tag based, and keeping the
SQLite executor in-process makes database-path containment and read-only
guarantees explicit.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import sqlite3
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput
from verl.utils.profiler import simple_timer


logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

SQL_OPEN = "<sql>"
SQL_CLOSE = "</sql>"
SOLUTION_OPEN = "<solution>"
SOLUTION_CLOSE = "</solution>"
OBSERVATION_OPEN = "<observation>"
OBSERVATION_CLOSE = "</observation>"

_ACTION_PATTERN = re.compile(
    r"<(?P<kind>sql|solution)>(?P<body>.*?)</(?P=kind)>",
    flags=re.IGNORECASE | re.DOTALL,
)
_ALLOWED_FIRST_KEYWORDS = frozenset({"SELECT", "VALUES", "WITH"})


class _SQLToolError(Exception):
    """Internal error with a stable code suitable for model observations."""

    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(message or code)
        self.code = code


def _first_sql_keyword(sql: str) -> str:
    """Return the first SQL word, ignoring leading whitespace and comments."""

    index = 0
    while index < len(sql):
        if sql[index].isspace():
            index += 1
            continue
        if sql.startswith("--", index):
            newline = sql.find("\n", index + 2)
            index = len(sql) if newline < 0 else newline + 1
            continue
        if sql.startswith("/*", index):
            end = sql.find("*/", index + 2)
            if end < 0:
                return ""
            index = end + 2
            continue
        match = re.match(r"[A-Za-z_][A-Za-z0-9_]*", sql[index:])
        return match.group(0).upper() if match else ""
    return ""


_DENIED_AUTHORIZER_ACTIONS = frozenset(
    getattr(sqlite3, name)
    for name in (
        "SQLITE_ALTER_TABLE",
        "SQLITE_ANALYZE",
        "SQLITE_ATTACH",
        "SQLITE_CREATE_INDEX",
        "SQLITE_CREATE_TABLE",
        "SQLITE_CREATE_TEMP_INDEX",
        "SQLITE_CREATE_TEMP_TABLE",
        "SQLITE_CREATE_TEMP_TRIGGER",
        "SQLITE_CREATE_TEMP_VIEW",
        "SQLITE_CREATE_TRIGGER",
        "SQLITE_CREATE_VIEW",
        "SQLITE_CREATE_VTABLE",
        "SQLITE_DELETE",
        "SQLITE_DETACH",
        "SQLITE_DROP_INDEX",
        "SQLITE_DROP_TABLE",
        "SQLITE_DROP_TEMP_INDEX",
        "SQLITE_DROP_TEMP_TABLE",
        "SQLITE_DROP_TEMP_TRIGGER",
        "SQLITE_DROP_TEMP_VIEW",
        "SQLITE_DROP_TRIGGER",
        "SQLITE_DROP_VIEW",
        "SQLITE_DROP_VTABLE",
        "SQLITE_INSERT",
        "SQLITE_PRAGMA",
        "SQLITE_REINDEX",
        "SQLITE_SAVEPOINT",
        "SQLITE_TRANSACTION",
        "SQLITE_UPDATE",
    )
    if hasattr(sqlite3, name)
)
_DENIED_FUNCTIONS = frozenset({"edit", "fts3_tokenizer", "load_extension", "readfile", "writefile"})


def _sqlite_authorizer(
    action: int,
    arg1: str | None,
    arg2: str | None,
    _database: str | None,
    _source: str | None,
) -> int:
    if action in _DENIED_AUTHORIZER_ACTIONS:
        return sqlite3.SQLITE_DENY
    if action == getattr(sqlite3, "SQLITE_FUNCTION", -1):
        function_name = (arg2 or arg1 or "").casefold()
        if function_name in _DENIED_FUNCTIONS:
            return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def _resolve_database_path(database_root: str | Path, db_path: str | Path) -> Path:
    try:
        root = Path(database_root).expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise _SQLToolError("database_root_invalid") from error
    if not root.is_dir():
        raise _SQLToolError("database_root_invalid")

    raw_path = Path(db_path).expanduser()
    if raw_path.is_absolute() or ".." in raw_path.parts:
        raise _SQLToolError("database_path_not_relative")
    try:
        resolved = (root / raw_path).resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise _SQLToolError("database_not_found") from error
    try:
        resolved.relative_to(root)
    except ValueError as error:
        raise _SQLToolError("database_path_outside_root") from error
    if not resolved.is_file():
        raise _SQLToolError("database_not_file")
    return resolved


def _json_value(value: Any) -> Any:
    """Convert SQLite values to deterministic, JSON-safe values."""

    if value is None or isinstance(value, (str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, bytes):
        return {"blob_hex": value.hex()}
    return str(value)


def _json_bytes(payload: Mapping[str, Any]) -> bytes:
    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    # A database value or student-controlled column alias may itself contain
    # protocol-looking text. JSON's equivalent unicode escapes preserve the
    # value while preventing it from closing an observation or masquerading as
    # a terminal solution in the decoded trajectory.
    serialized = serialized.replace("<", "\\u003c").replace(">", "\\u003e")
    return serialized.encode("utf-8")


def _fit_payload_to_bytes(payload: dict[str, Any], max_result_bytes: int) -> str:
    """Serialize a payload while enforcing an exact UTF-8 byte ceiling."""

    rows = payload.get("rows")
    encoded = _json_bytes(payload)
    while len(encoded) > max_result_bytes and isinstance(rows, list) and rows:
        rows.pop()
        payload["rows_returned"] = len(rows)
        payload["truncated"] = True
        encoded = _json_bytes(payload)

    if len(encoded) > max_result_bytes:
        compact = {
            "error": "result_exceeds_byte_limit",
            "ok": False,
            "truncated": True,
        }
        encoded = _json_bytes(compact)
    if len(encoded) > max_result_bytes:
        # Configuration validation normally makes this unreachable.  Retain a
        # hard guarantee even if the helper is called directly in isolation.
        encoded = b'{"ok":false}'
    return encoded.decode("utf-8")


def _execute_readonly_sql(
    sql: str,
    *,
    db_path: str | Path,
    database_root: str | Path,
    timeout_ms: int,
    max_result_rows: int,
    max_result_bytes: int,
    max_sql_bytes: int,
    remaining_tool_calls: int,
) -> tuple[str, bool]:
    """Execute one bounded read-only query and return JSON plus success flag."""

    payload: dict[str, Any]
    connection: sqlite3.Connection | None = None
    try:
        if not isinstance(sql, str) or not sql.strip():
            raise _SQLToolError("empty_sql")
        if len(sql.encode("utf-8")) > max_sql_bytes:
            raise _SQLToolError("sql_too_long")
        if _first_sql_keyword(sql) not in _ALLOWED_FIRST_KEYWORDS:
            raise _SQLToolError("unsafe_statement", "only SELECT, WITH, and VALUES queries are allowed")

        resolved_path = _resolve_database_path(database_root, db_path)
        uri = f"file:{quote(str(resolved_path), safe='/')}?mode=ro&immutable=1"
        connection = sqlite3.connect(uri, uri=True, timeout=timeout_ms / 1000, check_same_thread=False)
        connection.execute("PRAGMA query_only = ON")
        if hasattr(connection, "enable_load_extension"):
            connection.enable_load_extension(False)
        if hasattr(connection, "setlimit") and hasattr(sqlite3, "SQLITE_LIMIT_LENGTH"):
            # Prevent one giant TEXT/BLOB cell from defeating the observation
            # byte budget before Python has a chance to truncate rows.
            connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, max(max_result_bytes * 2, 4096))
        connection.set_authorizer(_sqlite_authorizer)

        deadline = time.monotonic() + timeout_ms / 1000
        connection.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1_000)
        cursor = connection.execute(sql)
        if cursor.description is None:
            raise _SQLToolError("query_returned_no_columns")
        columns = [str(description[0]) for description in cursor.description]
        raw_rows = cursor.fetchmany(max_result_rows + 1)
        row_limited = len(raw_rows) > max_result_rows
        rows = [[_json_value(value) for value in row] for row in raw_rows[:max_result_rows]]
        payload = {
            "columns": columns,
            "ok": True,
            "remaining_tool_calls": remaining_tool_calls,
            "rows": rows,
            "rows_returned": len(rows),
            "truncated": row_limited,
        }
        success = True
    except _SQLToolError as error:
        payload = {
            "error": error.code,
            "ok": False,
            "remaining_tool_calls": remaining_tool_calls,
        }
        success = False
    except sqlite3.Error as error:
        message = str(error)
        timed_out = "interrupted" in message.casefold()
        payload = {
            "error": "query_timeout" if timed_out else "sqlite_error",
            "message": ("query exceeded the execution deadline" if timed_out else message[:512]),
            "ok": False,
            "remaining_tool_calls": remaining_tool_calls,
        }
        success = False
    except (OSError, RuntimeError, UnicodeError) as error:
        payload = {
            "error": "execution_error",
            "message": str(error)[:512],
            "ok": False,
            "remaining_tool_calls": remaining_tool_calls,
        }
        success = False
    finally:
        if connection is not None:
            connection.set_progress_handler(None, 0)
            connection.close()

    return _fit_payload_to_bytes(payload, max_result_bytes), success


def _extract_action(generation: str) -> tuple[str, str] | None:
    """Return the first complete SQL/solution action from one generation."""

    match = _ACTION_PATTERN.search(generation)
    if match is None:
        return None
    return match.group("kind").casefold(), match.group("body").strip()


def _merge_stop_strings(existing: Any) -> list[str]:
    if existing is None:
        stops: list[str] = []
    elif isinstance(existing, str):
        stops = [existing]
    elif isinstance(existing, Sequence):
        stops = [str(item) for item in existing]
    else:
        raise TypeError(f"sampling_params.stop must be a string or sequence, got {type(existing).__name__}")
    for stop in (SQL_CLOSE, SOLUTION_CLOSE):
        if stop not in stops:
            stops.append(stop)
    return stops


def _nested_config_value(config: Any, *path: str) -> Any:
    """Read a value from nested DictConfig/dict/object configurations."""

    current = config
    for key in path:
        if current is None:
            return None
        if isinstance(current, Mapping):
            current = current.get(key)
        else:
            current = getattr(current, key, None)
    return current


class SkySQLAgentLoop(AgentLoopBase):
    """SkySQL text-tag loop compatible with VeRL 0.7 async AgentLoop."""

    @classmethod
    def init_class(
        cls,
        config,
        tokenizer,
        processor,
        *,
        database_root: str | None = None,
        max_tool_calls: int | None = None,
        query_timeout_ms: int | None = None,
        max_result_rows: int = 50,
        max_result_bytes: int = 32_768,
        max_sql_bytes: int = 65_536,
        **_kwargs,
    ) -> None:
        if cls._class_initialized:
            return

        # The launcher already publishes these values to VeRL.  Reading the
        # same composed config here keeps the live tool and terminal reward on
        # one database root/timeout and makes `agent.max_tool_calls` (mapped to
        # multi_turn.max_user_turns) effective.  Explicit YAML arguments remain
        # available as intentional per-AgentLoop overrides.
        configured_database_root = _nested_config_value(
            config, "custom_reward_function", "reward_kwargs", "database_root"
        )
        configured_timeout_ms = _nested_config_value(
            config, "custom_reward_function", "reward_kwargs", "timeout_ms"
        )
        configured_max_tool_calls = _nested_config_value(
            config, "actor_rollout_ref", "rollout", "multi_turn", "max_user_turns"
        )
        database_root = database_root if database_root is not None else configured_database_root
        max_tool_calls = max_tool_calls if max_tool_calls is not None else configured_max_tool_calls
        query_timeout_ms = query_timeout_ms if query_timeout_ms is not None else configured_timeout_ms
        if max_tool_calls is None:
            max_tool_calls = 5
        if query_timeout_ms is None:
            query_timeout_ms = 5_000

        integer_options = {
            "max_tool_calls": max_tool_calls,
            "query_timeout_ms": query_timeout_ms,
            "max_result_rows": max_result_rows,
            "max_result_bytes": max_result_bytes,
            "max_sql_bytes": max_sql_bytes,
        }
        for name, value in integer_options.items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if max_result_bytes < len(b'{"ok":false}'):
            raise ValueError("max_result_bytes is too small for a valid observation")
        if not isinstance(database_root, (str, Path)) or not str(database_root).strip():
            raise ValueError(
                "database_root must be supplied either by custom_reward_function.reward_kwargs.database_root "
                "or the AgentLoop YAML"
            )

        cls.tokenizer = tokenizer
        cls.processor = processor
        cls.database_root = str(database_root)
        cls.max_tool_calls = max_tool_calls
        cls.query_timeout_ms = query_timeout_ms
        cls.max_result_rows = max_result_rows
        cls.max_result_bytes = max_result_bytes
        cls.max_sql_bytes = max_sql_bytes
        cls.prompt_length = int(config.actor_rollout_ref.rollout.prompt_length)
        cls.response_length = int(config.actor_rollout_ref.rollout.response_length)
        cls.rollout_backend = str(config.actor_rollout_ref.rollout.name).casefold()
        cls.apply_chat_template_kwargs = config.data.get("apply_chat_template_kwargs", {})
        cls._class_initialized = True

    async def _encode_initial_prompt(self, messages: list[dict[str, Any]]) -> list[int]:
        if self.processor is not None:
            raw_prompt = await self.loop.run_in_executor(
                None,
                lambda: self.processor.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=False,
                    **self.apply_chat_template_kwargs,
                ),
            )
            model_inputs = self.processor(text=[raw_prompt], images=None, return_tensors="pt")
            return model_inputs["input_ids"].squeeze(0).tolist()
        return await self.loop.run_in_executor(
            None,
            lambda: self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                **self.apply_chat_template_kwargs,
            ),
        )

    def _sampling_params_for_turn(
        self,
        sampling_params: Mapping[str, Any],
        *,
        max_tokens: int,
    ) -> dict[str, Any]:
        params = dict(sampling_params)
        # The backend adapter consumes this explicit per-turn ceiling. It must
        # shrink after every action/observation pair; otherwise one malformed
        # turn can generate to the model-length limit before this loop gets a
        # chance to apply its response mask and truncate.
        params["max_tokens"] = max_tokens
        params["stop"] = _merge_stop_strings(params.get("stop"))
        # Both engines otherwise trim the matched closing tag, which would
        # corrupt the text protocol stored in the trajectory.
        if self.rollout_backend == "vllm":
            params["include_stop_str_in_output"] = True
        elif self.rollout_backend == "sglang":
            params["no_stop_trim"] = True
        else:
            logger.warning(
                "Unknown rollout backend %r; closing stop strings may be trimmed",
                self.rollout_backend,
            )
        return params

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        raw_prompt = kwargs.get("raw_prompt")
        if raw_prompt is None or isinstance(raw_prompt, (str, bytes)):
            raise ValueError("SkySQLAgentLoop requires raw_prompt chat messages; set data.return_raw_chat=True")
        try:
            # VeRL may expose one row as either a Python list or a NumPy object
            # array; both are intentionally accepted here.
            messages = [dict(message) for message in raw_prompt]
        except (TypeError, ValueError) as error:
            raise ValueError("raw_prompt must be an iterable of chat-message mappings") from error
        if not messages:
            raise ValueError("raw_prompt must contain at least one chat message")
        prompt_ids = await self._encode_initial_prompt(messages)
        if len(prompt_ids) > self.prompt_length:
            raise ValueError(
                f"SkySQL prompt has {len(prompt_ids)} tokens, exceeding rollout.prompt_length={self.prompt_length}"
            )

        extra_info = kwargs.get("extra_info")
        if not isinstance(extra_info, Mapping):
            extra_info = {}
        db_path = extra_info.get("db_path")

        request_id = uuid4().hex
        response_ids: list[int] = []
        response_mask: list[int] = []
        response_logprobs: list[float] | None = None
        metrics: dict[str, float] = {}
        assistant_turns = 0
        tool_call_count = 0
        successful_tool_calls = 0
        failed_tool_calls = 0
        limit_reached = False
        termination_reason = "assistant_turn_limit"

        # Five tool calls require at most six model generations: five actions
        # and one final answer.  A sixth SQL action is never executed.
        for _ in range(self.max_tool_calls + 1):
            if len(response_ids) >= self.response_length:
                termination_reason = "response_length"
                break

            available = self.response_length - len(response_ids)
            params = self._sampling_params_for_turn(sampling_params, max_tokens=available)
            with simple_timer("generate_sequences", metrics):
                output = await self.server_manager.generate(
                    request_id=request_id,
                    prompt_ids=prompt_ids + response_ids,
                    sampling_params=params,
                    image_data=None,
                )

            generated_ids = list(output.token_ids)
            available = self.response_length - len(response_ids)
            if len(generated_ids) > available:
                generated_ids = generated_ids[:available]
                termination_reason = "response_length"
            if not generated_ids:
                termination_reason = "empty_generation"
                break

            previous_response_length = len(response_ids)
            response_ids.extend(generated_ids)
            response_mask.extend([1] * len(generated_ids))
            assistant_turns += 1

            if output.log_probs is not None:
                if response_logprobs is None:
                    response_logprobs = [0.0] * previous_response_length
                generated_logprobs = list(output.log_probs)[: len(generated_ids)]
                generated_logprobs.extend([0.0] * (len(generated_ids) - len(generated_logprobs)))
                response_logprobs.extend(generated_logprobs)
            elif response_logprobs is not None:
                response_logprobs.extend([0.0] * len(generated_ids))

            generation = self.tokenizer.decode(generated_ids, skip_special_tokens=False)
            action = _extract_action(generation)
            if action is None:
                termination_reason = "missing_complete_action_tag"
                break
            action_kind, sql = action
            if action_kind == "solution":
                termination_reason = "solution"
                break

            if tool_call_count >= self.max_tool_calls:
                limit_reached = True
                termination_reason = "tool_call_limit"
                break

            tool_call_count += 1
            remaining_tool_calls = self.max_tool_calls - tool_call_count
            with simple_timer("tool_calls", metrics):
                if not isinstance(db_path, (str, Path)) or not str(db_path).strip():
                    observation_json = _fit_payload_to_bytes(
                        {
                            "error": "database_path_missing",
                            "ok": False,
                            "remaining_tool_calls": remaining_tool_calls,
                        },
                        self.max_result_bytes,
                    )
                    succeeded = False
                else:
                    observation_json, succeeded = await asyncio.to_thread(
                        _execute_readonly_sql,
                        sql,
                        db_path=db_path,
                        database_root=self.database_root,
                        timeout_ms=self.query_timeout_ms,
                        max_result_rows=self.max_result_rows,
                        max_result_bytes=self.max_result_bytes,
                        max_sql_bytes=self.max_sql_bytes,
                        remaining_tool_calls=remaining_tool_calls,
                    )
            successful_tool_calls += int(succeeded)
            failed_tool_calls += int(not succeeded)

            observation = f"\n{OBSERVATION_OPEN}{observation_json}{OBSERVATION_CLOSE}\n"
            observation_ids = self.tokenizer.encode(observation, add_special_tokens=False)
            available = self.response_length - len(response_ids)
            if len(observation_ids) > available:
                termination_reason = "observation_exceeds_response_length"
                break
            response_ids.extend(observation_ids)
            response_mask.extend([0] * len(observation_ids))
            if response_logprobs is not None:
                response_logprobs.extend([0.0] * len(observation_ids))

        if len(response_ids) >= self.response_length and termination_reason != "solution":
            termination_reason = "response_length"

        extra_fields = {
            # These are deliberately namespaced so reward-manager diagnostics
            # such as `tool_call_count` cannot be overwritten in postprocess.
            "skysql_failed_tool_calls": failed_tool_calls,
            "skysql_successful_tool_calls": successful_tool_calls,
            "skysql_termination_reason": termination_reason,
            "skysql_tool_call_count": tool_call_count,
            "skysql_tool_call_limit_reached": int(limit_reached),
        }
        return AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            response_mask=response_mask,
            response_logprobs=response_logprobs,
            multi_modal_data={},
            num_turns=1 + assistant_turns + tool_call_count,
            metrics=metrics,
            extra_fields=extra_fields,
        )
