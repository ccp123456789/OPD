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

"""Safe, single-database execution reward for Text-to-SQL.

The public ``compute_score`` function matches verl's custom reward function
interface for the strict single-turn protocol.  ``compute_score_multiturn``
implements the corresponding entry point for an agent trajectory whose last
assistant action is a single ``<solution>`` block.  ``evaluate_sql_prediction``
is the reusable, formatting-agnostic entry point for offline evaluators.

This module intentionally uses only Python's standard library.  It does not
provide an SQL tool to the model and never mutates a database.
"""

from __future__ import annotations

import math
import re
import sqlite3
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import quote


DEFAULT_TIMEOUT_MS = 5_000
DEFAULT_MAX_ROWS = 100_000
DEFAULT_MAX_RESULT_BYTES = 16 * 1024 * 1024
_EMPTY_GOLD_POLICIES = frozenset({"mask", "exact", "allow"})
_STRICT_SOLUTION_RE = re.compile(r"\A\s*<solution>(?P<sql>.*?)</solution>\s*\Z", re.DOTALL)
_COMPLETE_SQL_CALL_RE = re.compile(r"<sql>.*?</sql>", re.DOTALL)
_COMPLETE_OBSERVATION_RE = re.compile(r"<observation>.*?</observation>", re.DOTALL)

_RESULT_KEYS = (
    "score",
    "acc",
    "format_correct",
    "pred_sql_valid",
    "gold_sql_valid",
    "gold_empty",
    "reward_valid",
    "order_sensitive",
    "error_type",
    "pred_sql",
)


class _SqlRewardError(Exception):
    """Internal exception carrying a stable, machine-readable error code."""

    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(message or code)
        self.code = code


@dataclass(frozen=True)
class _QueryResult:
    rows: tuple[tuple[Any, ...], ...]
    column_count: int


def _empty_result(*, pred_sql: str = "", format_correct: float = 0.0) -> dict[str, Any]:
    result: dict[str, Any] = {
        "score": 0.0,
        "acc": 0.0,
        "format_correct": float(format_correct),
        "pred_sql_valid": 0.0,
        "gold_sql_valid": 0.0,
        "gold_empty": 0.0,
        "reward_valid": 0.0,
        "order_sensitive": 0.0,
        "error_type": "",
        "pred_sql": pred_sql,
    }
    assert tuple(result) == _RESULT_KEYS
    return result


def _extract_strict_solution(text: str) -> tuple[str, bool]:
    if not isinstance(text, str):
        return "", False
    match = _STRICT_SOLUTION_RE.fullmatch(text)
    if match is None:
        return "", False
    sql = match.group("sql").strip()
    if not sql or "<solution>" in sql or "</solution>" in sql:
        return "", False
    return sql, True


def _extract_final_solution(text: str) -> tuple[str, bool, str]:
    """Extract exactly one terminal solution block from an agent trajectory.

    Unlike :func:`_extract_strict_solution`, arbitrary reasoning, SQL tool
    calls, and tool observations are allowed *before* the solution.  The
    solution itself must still be unique, non-empty, and terminal: only
    whitespace may follow ``</solution>``.  Returning the prefix separately
    lets the public reward entry point report trajectory diagnostics without
    letting tool-call SQL leak into final-answer scoring.
    """

    if not isinstance(text, str):
        return "", False, ""
    solution_close = text.rfind("</solution>")
    solution_open = text.rfind("<solution>", 0, solution_close)
    if solution_open < 0 or solution_close < 0:
        return "", False, text
    if text[solution_close + len("</solution>") :].strip():
        return "", False, text[:solution_open]

    prefix = text[:solution_open]
    # The prefix is opaque trajectory context: reasoning, SQL, or database
    # values may legitimately contain protocol-looking literal strings.  The
    # only repeated-final form that can be identified without token-role masks
    # is another complete solution immediately before this terminal block.
    if prefix.rstrip().endswith("</solution>"):
        return "", False, prefix

    sql = text[solution_open + len("<solution>") : solution_close].strip()
    if not sql or "<solution>" in sql or "</solution>" in sql:
        return "", False, prefix
    return sql, True, prefix


def _multiturn_diagnostics(prefix: str) -> dict[str, float]:
    """Return scalar diagnostics safe for VeRL reward metric aggregation."""

    tool_call_count = len(_COMPLETE_SQL_CALL_RE.findall(prefix))
    observation_count = len(_COMPLETE_OBSERVATION_RE.findall(prefix))
    return {
        "tool_call_count": float(tool_call_count),
        "observation_count": float(observation_count),
        "multiturn_used": float(tool_call_count > 0 and observation_count > 0),
    }


def _first_sql_keyword(sql: str) -> str:
    """Return the first token while ignoring whitespace and SQL comments."""

    i = 0
    length = len(sql)
    while i < length:
        if sql[i].isspace():
            i += 1
            continue
        if sql.startswith("--", i):
            newline = sql.find("\n", i + 2)
            i = length if newline < 0 else newline + 1
            continue
        if sql.startswith("/*", i):
            end = sql.find("*/", i + 2)
            if end < 0:
                return ""
            i = end + 2
            continue
        match = re.match(r"[A-Za-z_][A-Za-z0-9_]*", sql[i:])
        return match.group(0).upper() if match else ""
    return ""


def _top_level_words(sql: str):
    """Yield unquoted words at parenthesis depth zero."""

    i = 0
    depth = 0
    length = len(sql)
    while i < length:
        char = sql[i]
        if sql.startswith("--", i):
            newline = sql.find("\n", i + 2)
            i = length if newline < 0 else newline + 1
            continue
        if sql.startswith("/*", i):
            end = sql.find("*/", i + 2)
            i = length if end < 0 else end + 2
            continue
        if char in ("'", '"', "`"):
            delimiter = char
            i += 1
            while i < length:
                if sql[i] == delimiter:
                    if i + 1 < length and sql[i + 1] == delimiter:
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            continue
        if char == "[":
            end = sql.find("]", i + 1)
            i = length if end < 0 else end + 1
            continue
        if char == "(":
            depth += 1
            i += 1
            continue
        if char == ")":
            depth = max(0, depth - 1)
            i += 1
            continue
        if depth == 0 and (char.isalpha() or char == "_"):
            end = i + 1
            while end < length and (sql[end].isalnum() or sql[end] == "_"):
                end += 1
            yield sql[i:end].upper()
            i = end
            continue
        i += 1


def _has_top_level_order_by(sql: str) -> bool:
    previous = ""
    for word in _top_level_words(sql):
        if previous == "ORDER" and word == "BY":
            return True
        previous = word
    return False


def _resolve_database_path(db_path: str | Path, database_root: str | Path | None) -> Path:
    if database_root is None or not str(database_root).strip():
        raise _SqlRewardError("database_root_missing")
    try:
        root = Path(database_root).expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise _SqlRewardError("database_root_invalid", str(exc)) from exc
    if not root.is_dir():
        raise _SqlRewardError("database_root_invalid")

    raw_path = Path(db_path).expanduser()
    candidate = raw_path if raw_path.is_absolute() else root / raw_path
    try:
        resolved = candidate.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise _SqlRewardError("database_not_found", str(exc)) from exc
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise _SqlRewardError("path_outside_database_root") from exc
    if not resolved.is_file():
        raise _SqlRewardError("database_not_file")
    return resolved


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


def _authorizer(action: int, arg1: str | None, arg2: str | None, _db: str | None, _source: str | None) -> int:
    if action in _DENIED_AUTHORIZER_ACTIONS:
        return sqlite3.SQLITE_DENY
    if action == getattr(sqlite3, "SQLITE_FUNCTION", -1):
        function_name = (arg2 or arg1 or "").casefold()
        if function_name in _DENIED_FUNCTIONS:
            return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def _canonical_value(value: Any) -> Any:
    if isinstance(value, float):
        if math.isnan(value):
            return ("__float__", "nan")
        if math.isinf(value):
            return ("__float__", "inf" if value > 0 else "-inf")
        if value == 0:
            return 0.0
    return value


def _value_size(value: Any) -> int:
    if value is None:
        return 1
    if isinstance(value, bytes):
        return len(value)
    if isinstance(value, str):
        return len(value.encode("utf-8", errors="replace"))
    return len(repr(value).encode("utf-8", errors="replace"))


def _execute_query(
    database_path: Path,
    sql: str,
    *,
    timeout_ms: int,
    max_rows: int,
    max_result_bytes: int,
) -> _QueryResult:
    if _first_sql_keyword(sql) not in {"SELECT", "WITH"}:
        raise _SqlRewardError("unsafe_statement")
    if timeout_ms <= 0 or max_rows <= 0 or max_result_bytes <= 0:
        raise _SqlRewardError("invalid_execution_limit")

    quoted_path = quote(database_path.as_posix(), safe="/")
    uri = f"file:{quoted_path}?mode=ro&immutable=1"
    connection: sqlite3.Connection | None = None
    deadline = time.monotonic() + timeout_ms / 1000.0
    timed_out = False

    def progress_handler() -> int:
        nonlocal timed_out
        if time.monotonic() >= deadline:
            timed_out = True
            return 1
        return 0

    try:
        connection = sqlite3.connect(uri, uri=True, timeout=0, check_same_thread=False)
        connection.text_factory = lambda raw: raw.decode("utf-8", errors="replace")
        # Some Python/SQLite builds omit extension-loading support entirely.
        # When present, keep it explicitly disabled as an additional guard.
        if hasattr(connection, "enable_load_extension"):
            connection.enable_load_extension(False)
        connection.execute("PRAGMA query_only=ON")
        connection.set_authorizer(_authorizer)
        connection.set_progress_handler(progress_handler, 100 if timeout_ms <= 100 else 1_000)

        cursor = connection.cursor()
        cursor.execute(sql)
        if cursor.description is None:
            raise _SqlRewardError("non_query_statement")
        column_count = len(cursor.description)
        rows: list[tuple[Any, ...]] = []
        result_bytes = 0
        while True:
            chunk = cursor.fetchmany(512)
            if not chunk:
                break
            if len(rows) + len(chunk) > max_rows:
                raise _SqlRewardError("result_row_limit")
            for raw_row in chunk:
                row = tuple(_canonical_value(value) for value in raw_row)
                result_bytes += sum(_value_size(value) for value in row)
                if result_bytes > max_result_bytes:
                    raise _SqlRewardError("result_byte_limit")
                rows.append(row)
        cursor.close()
        return _QueryResult(tuple(rows), column_count)
    except _SqlRewardError:
        raise
    # Python 3.9 raises ``sqlite3.Warning`` (rather than DatabaseError) when
    # ``execute`` receives more than one statement.  Treat both branches as a
    # normal, zero-reward validation failure so a malformed rollout can never
    # abort the training batch.
    except (sqlite3.DatabaseError, sqlite3.Warning) as exc:
        if timed_out or "interrupted" in str(exc).casefold():
            raise _SqlRewardError("sql_timeout", str(exc)) from exc
        if "not authorized" in str(exc).casefold() or "readonly" in str(exc).casefold():
            raise _SqlRewardError("unsafe_statement", str(exc)) from exc
        if "one statement at a time" in str(exc).casefold():
            raise _SqlRewardError("multiple_statements", str(exc)) from exc
        raise _SqlRewardError("sql_execution_error", str(exc)) from exc
    finally:
        if connection is not None:
            try:
                connection.set_progress_handler(None, 0)
            finally:
                connection.close()


@lru_cache(maxsize=4_096)
def _execute_gold_cached(
    database_path: str,
    gold_sql: str,
    timeout_ms: int,
    max_rows: int,
    max_result_bytes: int,
    mtime_ns: int,
    file_size: int,
) -> _QueryResult:
    del mtime_ns, file_size  # They intentionally participate in the cache key.
    return _execute_query(
        Path(database_path),
        gold_sql,
        timeout_ms=timeout_ms,
        max_rows=max_rows,
        max_result_bytes=max_result_bytes,
    )


def clear_gold_cache() -> None:
    """Clear cached gold-query results (mainly useful for tests)."""

    _execute_gold_cached.cache_clear()


def gold_cache_info():
    """Return the standard-library LRU cache statistics."""

    return _execute_gold_cached.cache_info()


def _results_equal(gold: _QueryResult, predicted: _QueryResult, *, order_sensitive: bool) -> bool:
    """Compare execution results with Spider-style set equality.

    Row order and duplicate multiplicity are ignored (``set`` of row tuples),
    matching the common evaluation snippet::

        set(predicted_res) == set(ground_truth_res)

    ``order_sensitive`` is retained only as a diagnostic flag from the gold SQL
    and does not affect the match.
    """

    del order_sensitive
    return set(gold.rows) == set(predicted.rows)


def evaluate_sql_prediction(
    predicted_sql: str,
    ground_truth_sql: str,
    db_path: str | Path,
    *,
    database_root: str | Path | None,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
    max_rows: int = DEFAULT_MAX_ROWS,
    max_result_bytes: int = DEFAULT_MAX_RESULT_BYTES,
    empty_gold_policy: str = "mask",
) -> dict[str, Any]:
    """Execute and compare a SQL prediction without applying output-format rules."""

    result = _empty_result(pred_sql=str(predicted_sql).strip(), format_correct=1.0)
    if empty_gold_policy not in _EMPTY_GOLD_POLICIES:
        result["error_type"] = "invalid_empty_gold_policy"
        return result
    if not isinstance(predicted_sql, str) or not predicted_sql.strip():
        result["error_type"] = "empty_prediction"
        return result
    if not isinstance(ground_truth_sql, str) or not ground_truth_sql.strip():
        result["error_type"] = "empty_ground_truth"
        return result

    try:
        resolved_path = _resolve_database_path(db_path, database_root)
    except _SqlRewardError as exc:
        result["error_type"] = exc.code
        return result

    order_sensitive = _has_top_level_order_by(ground_truth_sql)
    result["order_sensitive"] = float(order_sensitive)
    try:
        stat = resolved_path.stat()
        gold = _execute_gold_cached(
            str(resolved_path),
            ground_truth_sql.strip(),
            int(timeout_ms),
            int(max_rows),
            int(max_result_bytes),
            stat.st_mtime_ns,
            stat.st_size,
        )
        result["gold_sql_valid"] = 1.0
    except (_SqlRewardError, OSError) as exc:
        result["error_type"] = f"gold_{exc.code}" if isinstance(exc, _SqlRewardError) else "gold_database_error"
        return result

    result["gold_empty"] = float(not gold.rows)
    try:
        predicted = _execute_query(
            resolved_path,
            predicted_sql.strip(),
            timeout_ms=int(timeout_ms),
            max_rows=int(max_rows),
            max_result_bytes=int(max_result_bytes),
        )
        result["pred_sql_valid"] = 1.0
    except _SqlRewardError as exc:
        result["error_type"] = exc.code
        return result

    if not gold.rows and empty_gold_policy == "mask":
        result["error_type"] = "gold_empty_masked"
        return result

    result["reward_valid"] = 1.0
    # Spider-style set equality on executed rows (order / multiplicity ignored).
    correct = _results_equal(gold, predicted, order_sensitive=order_sensitive)
    result["acc"] = float(correct)
    result["score"] = float(correct)
    if not correct:
        result["error_type"] = "result_mismatch"
    return result


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """verl custom reward entry point.

    ``data_source`` is accepted for interface compatibility.  Database routing
    comes exclusively from trusted ``extra_info`` plus ``database_root``.
    """

    del data_source
    require_solution_tag = bool(kwargs.get("require_solution_tag", True))
    if require_solution_tag:
        predicted_sql, format_correct = _extract_strict_solution(solution_str)
    else:
        predicted_sql = solution_str.strip() if isinstance(solution_str, str) else ""
        format_correct = bool(predicted_sql)
    if not format_correct:
        result = _empty_result(pred_sql=predicted_sql, format_correct=0.0)
        result["error_type"] = "format_error"
        return result

    info = dict(extra_info or {})
    db_path = info.get("db_path")
    if not db_path:
        result = _empty_result(pred_sql=predicted_sql, format_correct=1.0)
        result["error_type"] = "database_path_missing"
        return result
    gold_sql = ground_truth or info.get("gt_sql", "")
    result = evaluate_sql_prediction(
        predicted_sql,
        gold_sql,
        db_path,
        database_root=kwargs.get("database_root"),
        timeout_ms=int(kwargs.get("timeout_ms", DEFAULT_TIMEOUT_MS)),
        max_rows=int(kwargs.get("max_rows", DEFAULT_MAX_ROWS)),
        max_result_bytes=int(kwargs.get("max_result_bytes", DEFAULT_MAX_RESULT_BYTES)),
        empty_gold_policy=str(kwargs.get("empty_gold_policy", "mask")),
    )
    result["format_correct"] = 1.0
    return result


def compute_score_multiturn(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """VeRL reward entry point for a multi-turn SQL-tool trajectory.

    The decoded response may contain any number of earlier ``<think>``,
    ``<sql>``, and ``<observation>`` blocks.  Only the unique, terminal
    ``<solution>`` block is execution-scored.  This is intentionally a
    separate entry point so the strict single-turn :func:`compute_score`
    contract and its return keys remain byte-for-byte compatible.

    In addition to the normal execution metrics, three scalar diagnostics are
    returned: ``tool_call_count``, ``observation_count``, and
    ``multiturn_used``.  Scalars are used so VeRL can aggregate them directly.
    """

    predicted_sql, format_correct, prefix = _extract_final_solution(solution_str)
    diagnostics = _multiturn_diagnostics(prefix)
    if not format_correct:
        result = _empty_result(pred_sql=predicted_sql, format_correct=0.0)
        result["error_type"] = "format_error"
        result.update(diagnostics)
        return result

    # Reuse the unchanged single-turn execution path after isolating the final
    # SQL.  Force its strict tag parser even if a caller accidentally forwards
    # ``require_solution_tag=False`` from a legacy config.
    forwarded_kwargs = dict(kwargs)
    forwarded_kwargs["require_solution_tag"] = True
    result = compute_score(
        data_source=data_source,
        solution_str=f"<solution>{predicted_sql}</solution>",
        ground_truth=ground_truth,
        extra_info=extra_info,
        **forwarded_kwargs,
    )
    result.update(diagnostics)
    return result


__all__ = [
    "clear_gold_cache",
    "compute_score",
    "compute_score_multiturn",
    "evaluate_sql_prediction",
    "gold_cache_info",
]
