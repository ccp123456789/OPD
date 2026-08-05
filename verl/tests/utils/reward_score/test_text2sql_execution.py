# Copyright 2026 The OPD Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from verl.utils.reward_score.text2sql_execution import (
    clear_gold_cache,
    compute_score,
    compute_score_multiturn,
    evaluate_sql_prediction,
    gold_cache_info,
)


EXPECTED_KEYS = {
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
}

MULTITURN_DIAGNOSTIC_KEYS = {
    "tool_call_count",
    "observation_count",
    "multiturn_used",
}


class Text2SQLExecutionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name) / "databases"
        self.root.mkdir()
        self.db_path = self.root / "sample.sqlite"
        connection = sqlite3.connect(self.db_path)
        connection.executescript(
            """
            CREATE TABLE items(id INTEGER PRIMARY KEY, value TEXT);
            INSERT INTO items(id, value) VALUES (1, 'a'), (2, 'b'), (3, 'b');
            CREATE TABLE invalid_text(value TEXT);
            INSERT INTO invalid_text(value) VALUES (CAST(X'80' AS TEXT));
            """
        )
        connection.commit()
        connection.close()
        clear_gold_cache()

    def tearDown(self) -> None:
        clear_gold_cache()
        self.temp_dir.cleanup()

    def evaluate(self, predicted: str, gold: str, **kwargs):
        return evaluate_sql_prediction(
            predicted,
            gold,
            self.db_path,
            database_root=self.root,
            timeout_ms=kwargs.pop("timeout_ms", 1_000),
            **kwargs,
        )

    def test_compute_score_requires_exactly_one_solution_block(self) -> None:
        common = {
            "data_source": "spider",
            "ground_truth": "SELECT id FROM items",
            "extra_info": {"db_path": "sample.sqlite"},
            "database_root": self.root,
        }
        valid = compute_score(solution_str="  <solution>SELECT id FROM items</solution>\n", **common)
        self.assertEqual(set(valid), EXPECTED_KEYS)
        self.assertEqual(valid["format_correct"], 1.0)
        self.assertEqual(valid["score"], 1.0)

        for malformed in (
            "SELECT id FROM items",
            "prefix <solution>SELECT id FROM items</solution>",
            "<solution>SELECT id FROM items</solution> suffix",
            "<solution>SELECT 1</solution><solution>SELECT 1</solution>",
            "<solution></solution>",
        ):
            with self.subTest(malformed=malformed):
                result = compute_score(solution_str=malformed, **common)
                self.assertEqual(set(result), EXPECTED_KEYS)
                self.assertEqual(result["score"], 0.0)
                self.assertEqual(result["format_correct"], 0.0)
                self.assertEqual(result["error_type"], "format_error")

    def test_multiturn_scores_only_unique_terminal_solution(self) -> None:
        trajectory = """<think>Inspect candidate rows.</think>
<sql>SELECT value FROM items ORDER BY id</sql>
<observation>[(\"a\",), (\"b\",), (\"b\",)]</observation>
<think>The requested query needs the IDs instead.</think>
<sql>SELECT id FROM items ORDER BY id</sql>
<observation>[(1,), (2,), (3,)]</observation>
<solution>SELECT id FROM items</solution>
"""
        common = {
            "data_source": "spider",
            "ground_truth": "SELECT id FROM items",
            "extra_info": {"db_path": "sample.sqlite"},
            "database_root": self.root,
        }

        result = compute_score_multiturn(solution_str=trajectory, **common)
        self.assertEqual(set(result), EXPECTED_KEYS | MULTITURN_DIAGNOSTIC_KEYS)
        self.assertEqual(result["score"], 1.0)
        self.assertEqual(result["pred_sql"], "SELECT id FROM items")
        self.assertEqual(result["tool_call_count"], 2.0)
        self.assertEqual(result["observation_count"], 2.0)
        self.assertEqual(result["multiturn_used"], 1.0)

        # The legacy single-turn entry point remains deliberately strict.
        legacy = compute_score(solution_str=trajectory, **common)
        self.assertEqual(set(legacy), EXPECTED_KEYS)
        self.assertEqual(legacy["score"], 0.0)
        self.assertEqual(legacy["error_type"], "format_error")

    def test_multiturn_rejects_nonterminal_or_repeated_solution(self) -> None:
        common = {
            "data_source": "spider",
            "ground_truth": "SELECT id FROM items",
            "extra_info": {"db_path": "sample.sqlite"},
            "database_root": self.root,
        }
        malformed = (
            "<sql>SELECT 1</sql><observation>[(1,)]</observation>",
            "<solution>SELECT id FROM items</solution> trailing text",
            "<solution>SELECT 1</solution><solution>SELECT id FROM items</solution>",
            "<solution></solution>",
            "<solution>SELECT id FROM items",
        )
        for trajectory in malformed:
            with self.subTest(trajectory=trajectory):
                result = compute_score_multiturn(solution_str=trajectory, **common)
                self.assertEqual(set(result), EXPECTED_KEYS | MULTITURN_DIAGNOSTIC_KEYS)
                self.assertEqual(result["score"], 0.0)
                self.assertEqual(result["format_correct"], 0.0)
                self.assertEqual(result["error_type"], "format_error")

    def test_multiturn_allows_direct_final_answer_without_tool_call(self) -> None:
        result = compute_score_multiturn(
            data_source="spider",
            solution_str="<think>No exploration is needed.</think><solution>SELECT id FROM items</solution>",
            ground_truth="SELECT id FROM items",
            extra_info={"db_path": "sample.sqlite"},
            database_root=self.root,
        )
        self.assertEqual(result["score"], 1.0)
        self.assertEqual(result["tool_call_count"], 0.0)
        self.assertEqual(result["observation_count"], 0.0)
        self.assertEqual(result["multiturn_used"], 0.0)

    def test_multiturn_ignores_protocol_like_database_values(self) -> None:
        trajectory = """<think>The strings <solution> and </solution> below are database data, not my answer.</think>
<sql>SELECT '<solution>not an answer</solution>'</sql>
<observation>[(\"<solution>database text</solution>\",)]</observation>
<solution>SELECT id FROM items</solution>"""
        result = compute_score_multiturn(
            data_source="spider",
            solution_str=trajectory,
            ground_truth="SELECT id FROM items",
            extra_info={"db_path": "sample.sqlite"},
            database_root=self.root,
        )
        self.assertEqual(result["score"], 1.0)
        self.assertEqual(result["pred_sql"], "SELECT id FROM items")
        self.assertEqual(result["tool_call_count"], 1.0)
        self.assertEqual(result["observation_count"], 1.0)

    def test_relative_and_absolute_paths_inside_root_are_allowed(self) -> None:
        relative = evaluate_sql_prediction(
            "SELECT 1",
            "SELECT 1",
            "sample.sqlite",
            database_root=self.root,
        )
        absolute = self.evaluate("SELECT 1", "SELECT 1")
        self.assertEqual(relative["score"], 1.0)
        self.assertEqual(absolute["score"], 1.0)

    def test_path_escape_and_missing_root_are_rejected(self) -> None:
        outside = Path(self.temp_dir.name) / "outside.sqlite"
        connection = sqlite3.connect(outside)
        connection.execute("CREATE TABLE secret(value TEXT)")
        connection.close()
        escaped = evaluate_sql_prediction("SELECT 1", "SELECT 1", outside, database_root=self.root)
        self.assertEqual(escaped["error_type"], "path_outside_database_root")
        missing_root = evaluate_sql_prediction("SELECT 1", "SELECT 1", self.db_path, database_root=None)
        self.assertEqual(missing_root["error_type"], "database_root_missing")

    def test_write_injection_and_multiple_statements_are_rejected(self) -> None:
        cases = {
            "DELETE FROM items": "unsafe_statement",
            "WITH x AS (SELECT 1) DELETE FROM items RETURNING id": "unsafe_statement",
            "SELECT id FROM items; DELETE FROM items": "multiple_statements",
            "ATTACH DATABASE '/tmp/evil.sqlite' AS evil": "unsafe_statement",
            "PRAGMA user_version": "unsafe_statement",
        }
        for sql, expected_error in cases.items():
            with self.subTest(sql=sql):
                result = self.evaluate(sql, "SELECT id FROM items")
                self.assertEqual(result["score"], 0.0)
                self.assertEqual(result["error_type"], expected_error)
        connection = sqlite3.connect(self.db_path)
        self.assertEqual(connection.execute("SELECT count(*) FROM items").fetchone()[0], 3)
        connection.close()

    def test_order_by_does_not_require_row_order(self) -> None:
        # Gold has ORDER BY, but scoring uses set equality (order ignored).
        result = self.evaluate(
            "SELECT id FROM items ORDER BY id DESC",
            "SELECT id FROM items ORDER BY id ASC",
        )
        self.assertEqual(result["order_sensitive"], 1.0)
        self.assertEqual(result["acc"], 1.0)

    def test_without_top_level_order_by_uses_set_match(self) -> None:
        result = self.evaluate(
            "SELECT id FROM items ORDER BY id DESC",
            "SELECT id FROM items",
        )
        self.assertEqual(result["order_sensitive"], 0.0)
        self.assertEqual(result["acc"], 1.0)

    def test_order_by_inside_subquery_does_not_force_outer_order(self) -> None:
        result = self.evaluate(
            "SELECT id FROM items ORDER BY id DESC",
            "SELECT id FROM (SELECT id FROM items ORDER BY id ASC)",
        )
        self.assertEqual(result["order_sensitive"], 0.0)
        self.assertEqual(result["acc"], 1.0)

    def test_duplicate_rows_are_ignored_by_set_match(self) -> None:
        # DISTINCT collapses duplicates; set equality still matches.
        result = self.evaluate(
            "SELECT DISTINCT value FROM items WHERE value = 'b'",
            "SELECT value FROM items WHERE value = 'b'",
        )
        self.assertEqual(result["acc"], 1.0)

    def test_empty_gold_policies(self) -> None:
        gold = "SELECT id FROM items WHERE 0"
        other_empty = "SELECT id FROM items WHERE id < 0"
        masked = self.evaluate(other_empty, gold)
        self.assertEqual(masked["gold_empty"], 1.0)
        self.assertEqual(masked["reward_valid"], 0.0)
        self.assertEqual(masked["error_type"], "gold_empty_masked")

        # exact/allow: both queries return empty → set([]) == set([]) → correct
        exact_empty = self.evaluate(other_empty, gold, empty_gold_policy="exact")
        exact_same = self.evaluate(gold + ";", gold, empty_gold_policy="exact")
        allowed = self.evaluate(other_empty, gold, empty_gold_policy="allow")
        self.assertEqual(exact_empty["acc"], 1.0)
        self.assertEqual(exact_same["acc"], 1.0)
        self.assertEqual(allowed["acc"], 1.0)

        nonempty_vs_empty = self.evaluate("SELECT id FROM items", gold, empty_gold_policy="exact")
        self.assertEqual(nonempty_vs_empty["acc"], 0.0)

    def test_timeout_interrupts_recursive_query(self) -> None:
        infinite = (
            "WITH RECURSIVE counter(x) AS "
            "(VALUES(1) UNION ALL SELECT x + 1 FROM counter) SELECT sum(x) FROM counter"
        )
        result = self.evaluate(infinite, "SELECT 1", timeout_ms=1)
        self.assertEqual(result["score"], 0.0)
        self.assertEqual(result["error_type"], "sql_timeout")

    def test_row_and_byte_limits(self) -> None:
        row_limited = self.evaluate("SELECT id FROM items", "SELECT id FROM items", max_rows=2)
        self.assertIn(row_limited["error_type"], {"gold_result_row_limit", "result_row_limit"})
        byte_limited = self.evaluate("SELECT value FROM items", "SELECT value FROM items", max_result_bytes=1)
        self.assertIn(byte_limited["error_type"], {"gold_result_byte_limit", "result_byte_limit"})

    def test_invalid_utf8_is_decoded_deterministically(self) -> None:
        result = self.evaluate("SELECT value FROM invalid_text", "SELECT value FROM invalid_text")
        self.assertEqual(result["score"], 1.0)
        self.assertEqual(result["pred_sql_valid"], 1.0)

    def test_gold_query_uses_lru_cache(self) -> None:
        clear_gold_cache()
        self.evaluate("SELECT id FROM items", "SELECT id FROM items")
        first = gold_cache_info()
        self.evaluate("SELECT id FROM items", "SELECT id FROM items")
        second = gold_cache_info()
        self.assertEqual(first.misses, 1)
        self.assertGreaterEqual(second.hits, 1)

    def test_invalid_empty_policy_returns_stable_result(self) -> None:
        result = self.evaluate("SELECT 1", "SELECT 1", empty_gold_policy="unsafe")
        self.assertEqual(set(result), EXPECTED_KEYS)
        self.assertEqual(result["error_type"], "invalid_empty_gold_policy")


if __name__ == "__main__":
    unittest.main()
