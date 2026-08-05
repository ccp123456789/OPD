# Copyright 2026 The OPD Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

from __future__ import annotations

import copy
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def _load_preparation_module():
    # ``verl/scripts`` is an installed regular package and shadows the
    # repository's top-level ``scripts`` namespace in some test environments.
    # Load the CLI by its repository path so this regression test exercises the
    # actual file regardless of sys.path ordering.
    test_path = Path(__file__).resolve()
    for parent in test_path.parents:
        for relative_path in (
            Path("scripts/data/prepare_skysql_agent.py"),
            Path("scripts_data/prepare_skysql_agent.py"),  # isolated patch workspace
        ):
            script_path = parent / relative_path
            if script_path.is_file():
                module_name = "opd_prepare_skysql_agent_under_test"
                spec = importlib.util.spec_from_file_location(module_name, script_path)
                if spec is None or spec.loader is None:
                    break
                module = importlib.util.module_from_spec(spec)
                sys.modules[module_name] = module
                spec.loader.exec_module(module)
                return module
    raise RuntimeError("could not locate scripts/data/prepare_skysql_agent.py")


PREPARE_AGENT = _load_preparation_module()
AGENT_NAME = PREPARE_AGENT.AGENT_NAME
PROTOCOL_NAME = PREPARE_AGENT.PROTOCOL_NAME
derive_row = PREPARE_AGENT.derive_row
derive_split = PREPARE_AGENT.derive_split


class PrepareSkySQLAgentTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name).resolve()
        database = self.root / "spider" / "toy" / "toy.sqlite"
        database.parent.mkdir(parents=True)
        database.touch()
        self.relative_db_path = "spider/toy/toy.sqlite"
        self.source_prompt = [
            {
                "role": "system",
                "content": (
                    "Use <sql>...</sql> to inspect the database, read the returned "
                    "<observation>, and finish with <solution>...</solution>."
                ),
            },
            {"role": "user", "content": "Schema: CREATE TABLE items(id INTEGER). Return every id."},
        ]
        self.gold_sql = "SELECT id FROM items"
        self.source_row = {
            "data_source": "spider",
            "prompt": [
                {"role": "system", "content": "Legacy direct prompt"},
                {"role": "user", "content": self.source_prompt[1]["content"]},
            ],
            "ability": "text2sql",
            "extra_info": {
                "db_id": "toy",
                "db_path": self.relative_db_path,
                "gt_sql": self.gold_sql,
                "index": 7,
                "question": self.source_prompt[1]["content"],
                "source_db_path": "/old/host/toy.sqlite",
            },
            "reward_model": {"ground_truth": self.gold_sql, "style": "rule"},
            "response": f"<solution>\n{self.gold_sql}\n</solution>",
            "messages": [],
            "source_prompt": self.source_prompt,
            "protocol": "direct_v1",
            "sample_id": "spider:toy:7",
        }

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_derive_row_restores_agent_prompt_and_metadata(self) -> None:
        original = copy.deepcopy(self.source_row)
        row = derive_row(self.source_row, database_root=self.root, split="train", row_index=0)

        self.assertEqual(row["prompt"], self.source_prompt)
        self.assertEqual(row["source_prompt"], self.source_prompt)
        self.assertEqual(row["messages"], self.source_prompt + [{"role": "assistant", "content": row["response"]}])
        self.assertEqual(row["protocol"], PROTOCOL_NAME)
        self.assertEqual(row["agent_name"], AGENT_NAME)
        self.assertEqual(row["extra_info"]["db_path"], self.relative_db_path)
        self.assertEqual(row["extra_info"]["source_db_path"], "/old/host/toy.sqlite")
        self.assertEqual(self.source_row, original, "conversion must not mutate the direct_v1 row")

    def test_rejects_nonportable_database_path(self) -> None:
        row = copy.deepcopy(self.source_row)
        row["extra_info"]["db_path"] = str(self.root / self.relative_db_path)
        with self.assertRaisesRegex(ValueError, "relative POSIX"):
            derive_row(row, database_root=self.root, split="train", row_index=0)

    def test_derive_split_writes_expected_schema(self) -> None:
        source_path = self.root / "train.parquet"
        pq.write_table(pa.Table.from_pylist([self.source_row]), source_path)
        table, stats = derive_split(
            source_path,
            database_root=self.root,
            split="train",
            max_prompt_characters=None,
            max_response_characters=None,
        )
        self.assertEqual(table.num_rows, 1)
        self.assertIn("agent_name", table.column_names)
        row = table.to_pylist()[0]
        self.assertEqual(row["agent_name"], AGENT_NAME)
        self.assertEqual(row["protocol"], PROTOCOL_NAME)
        self.assertEqual(stats["rows"], 1)
        self.assertEqual(stats["agent_names"], {AGENT_NAME: 1})


if __name__ == "__main__":
    unittest.main()
