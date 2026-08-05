# Copyright 2026 The OPD Authors

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import sqlite3
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace


def _load_module():
    """Load the module without requiring a local Ray/VeRL installation."""

    agent_loop_module = types.ModuleType("verl.experimental.agent_loop.agent_loop")

    class AgentLoopBase:
        _class_initialized = False

    class AgentLoopOutput:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    agent_loop_module.AgentLoopBase = AgentLoopBase
    agent_loop_module.AgentLoopOutput = AgentLoopOutput

    profiler_module = types.ModuleType("verl.utils.profiler")

    @contextlib.contextmanager
    def simple_timer(name, metrics):
        metrics.setdefault(name, 0.0)
        yield

    profiler_module.simple_timer = simple_timer
    modules = {
        "verl": types.ModuleType("verl"),
        "verl.experimental": types.ModuleType("verl.experimental"),
        "verl.experimental.agent_loop": types.ModuleType("verl.experimental.agent_loop"),
        "verl.experimental.agent_loop.agent_loop": agent_loop_module,
        "verl.utils": types.ModuleType("verl.utils"),
        "verl.utils.profiler": profiler_module,
    }
    previous = {name: sys.modules.get(name) for name in modules}
    sys.modules.update(modules)
    try:
        path = Path(__file__).with_name("skysql_agent_loop.py")
        spec = importlib.util.spec_from_file_location("_skysql_agent_loop_under_test", path)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        for name, old_module in previous.items():
            if old_module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old_module


MODULE = _load_module()


class SQLiteExecutorTest(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name) / "databases"
        self.root.mkdir()
        self.db_path = self.root / "sample.sqlite"
        connection = sqlite3.connect(self.db_path)
        connection.executescript(
            """
            CREATE TABLE items(id INTEGER PRIMARY KEY, value TEXT);
            INSERT INTO items(value) VALUES ('alpha'), ('beta'), ('gamma');
            """
        )
        connection.commit()
        connection.close()

    def tearDown(self):
        self.temporary_directory.cleanup()

    def execute(self, sql, **overrides):
        kwargs = {
            "db_path": "sample.sqlite",
            "database_root": self.root,
            "timeout_ms": 1_000,
            "max_result_rows": 2,
            "max_result_bytes": 1_024,
            "max_sql_bytes": 4_096,
            "remaining_tool_calls": 4,
        }
        kwargs.update(overrides)
        return MODULE._execute_readonly_sql(sql, **kwargs)

    def test_read_query_is_row_bounded(self):
        observation, success = self.execute("SELECT id, value FROM items ORDER BY id")
        self.assertTrue(success)
        self.assertIn('"rows_returned":2', observation)
        self.assertIn('"truncated":true', observation)
        self.assertLessEqual(len(observation.encode("utf-8")), 1_024)

    def test_mutation_and_path_escape_are_rejected(self):
        mutation, mutation_success = self.execute("DELETE FROM items")
        self.assertFalse(mutation_success)
        self.assertIn("unsafe_statement", mutation)

        escaped, escaped_success = self.execute("SELECT 1", db_path="../outside.sqlite")
        self.assertFalse(escaped_success)
        self.assertIn("database_path_not_relative", escaped)

        connection = sqlite3.connect(self.db_path)
        self.assertEqual(connection.execute("SELECT COUNT(*) FROM items").fetchone()[0], 3)
        connection.close()

    def test_recursive_query_is_interrupted(self):
        observation, success = self.execute(
            "WITH RECURSIVE counter(x) AS "
            "(VALUES(0) UNION ALL SELECT x + 1 FROM counter WHERE x < 100000000) "
            "SELECT sum(x) FROM counter",
            timeout_ms=1,
        )
        self.assertFalse(success)
        self.assertIn("query_timeout", observation)

    def test_protocol_like_database_text_is_json_escaped(self):
        observation, success = self.execute(
            "SELECT '<solution>not a final answer</solution>' AS value",
        )
        self.assertTrue(success)
        self.assertNotIn("<solution>", observation)
        self.assertIn(r"\u003csolution\u003e", observation)


class AgentLoopConfigurationTest(unittest.TestCase):
    def test_init_reuses_reward_and_multiturn_configuration(self):
        agent_class = MODULE.SkySQLAgentLoop
        agent_class._class_initialized = False
        config = SimpleNamespace(
            actor_rollout_ref=SimpleNamespace(
                rollout=SimpleNamespace(
                    prompt_length=1_024,
                    response_length=2_048,
                    name="vllm",
                    multi_turn=SimpleNamespace(max_user_turns=3),
                )
            ),
            custom_reward_function={
                "reward_kwargs": {
                    "database_root": "/configured/databases",
                    "timeout_ms": 1_234,
                }
            },
            data={},
        )
        agent_class.init_class(config, _CharacterTokenizer(), None)
        self.assertEqual(agent_class.database_root, "/configured/databases")
        self.assertEqual(agent_class.max_tool_calls, 3)
        self.assertEqual(agent_class.query_timeout_ms, 1_234)
        agent_class._class_initialized = False


class _CharacterTokenizer:
    @staticmethod
    def encode(text, add_special_tokens=False):
        return [ord(character) for character in text]

    @staticmethod
    def decode(token_ids, skip_special_tokens=False):
        return "".join(chr(token_id) for token_id in token_ids)

    def apply_chat_template(self, messages, add_generation_prompt, tokenize, **kwargs):
        text = "\n".join(message["content"] for message in messages) + "\nassistant:"
        return self.encode(text) if tokenize else text


class _FakeServerManager:
    def __init__(self, generations):
        self.generations = list(generations)
        self.calls = []

    async def generate(self, **kwargs):
        self.calls.append(kwargs)
        text = self.generations.pop(0)
        token_ids = [ord(character) for character in text]
        return SimpleNamespace(token_ids=token_ids, log_probs=[-0.1] * len(token_ids))


class AgentLoopMaskTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name) / "databases"
        self.root.mkdir()
        self.db_path = self.root / "sample.sqlite"
        connection = sqlite3.connect(self.db_path)
        connection.execute("CREATE TABLE items(id INTEGER PRIMARY KEY, value TEXT)")
        connection.execute("INSERT INTO items(value) VALUES ('alpha')")
        connection.commit()
        connection.close()

    async def asyncTearDown(self):
        self.temporary_directory.cleanup()

    async def test_actions_are_one_and_observation_is_zero(self):
        first_action = "<think>verify</think><sql>SELECT value FROM items</sql>"
        final_action = "<solution>SELECT value FROM items</solution>"
        manager = _FakeServerManager([first_action, final_action])
        tokenizer = _CharacterTokenizer()
        agent = object.__new__(MODULE.SkySQLAgentLoop)
        agent.loop = asyncio.get_running_loop()
        agent.server_manager = manager
        agent.tokenizer = tokenizer
        agent.processor = None
        agent.database_root = str(self.root)
        agent.max_tool_calls = 5
        agent.query_timeout_ms = 1_000
        agent.max_result_rows = 50
        agent.max_result_bytes = 4_096
        agent.max_sql_bytes = 4_096
        agent.prompt_length = 4_096
        agent.response_length = 8_192
        agent.rollout_backend = "vllm"
        agent.apply_chat_template_kwargs = {}

        output = await agent.run(
            {"temperature": 1.0},
            raw_prompt=[{"role": "user", "content": "return item values"}],
            extra_info={"db_path": "sample.sqlite"},
        )

        response = tokenizer.decode(output.response_ids)
        observation_start = response.index(MODULE.OBSERVATION_OPEN)
        observation_end = response.index(MODULE.OBSERVATION_CLOSE) + len(MODULE.OBSERVATION_CLOSE)
        self.assertEqual(output.response_mask[: len(first_action)], [1] * len(first_action))
        self.assertEqual(
            output.response_mask[observation_start:observation_end],
            [0] * (observation_end - observation_start),
        )
        self.assertEqual(output.response_mask[-len(final_action) :], [1] * len(final_action))
        self.assertEqual(output.extra_fields["skysql_tool_call_count"], 1)
        self.assertEqual(output.extra_fields["skysql_successful_tool_calls"], 1)
        self.assertEqual(output.extra_fields["skysql_termination_reason"], "solution")
        self.assertEqual(len(output.response_ids), len(output.response_mask))
        self.assertEqual(len(output.response_ids), len(output.response_logprobs))
        self.assertEqual(len(manager.calls), 2)
        self.assertEqual(manager.calls[0]["sampling_params"]["stop"], ["</sql>", "</solution>"])
        self.assertTrue(manager.calls[0]["sampling_params"]["include_stop_str_in_output"])
        self.assertEqual(manager.calls[0]["sampling_params"]["max_tokens"], agent.response_length)
        self.assertEqual(
            manager.calls[1]["sampling_params"]["max_tokens"],
            agent.response_length - len(first_action) - (observation_end - observation_start + 2),
        )
        self.assertLess(
            manager.calls[1]["sampling_params"]["max_tokens"],
            manager.calls[0]["sampling_params"]["max_tokens"],
        )

    async def test_sixth_sql_is_not_executed(self):
        action = "<sql>SELECT 1</sql>"
        manager = _FakeServerManager([action] * 6)
        tokenizer = _CharacterTokenizer()
        agent = object.__new__(MODULE.SkySQLAgentLoop)
        agent.loop = asyncio.get_running_loop()
        agent.server_manager = manager
        agent.tokenizer = tokenizer
        agent.processor = None
        agent.database_root = str(self.root)
        agent.max_tool_calls = 5
        agent.query_timeout_ms = 1_000
        agent.max_result_rows = 50
        agent.max_result_bytes = 4_096
        agent.max_sql_bytes = 4_096
        agent.prompt_length = 4_096
        agent.response_length = 16_384
        agent.rollout_backend = "vllm"
        agent.apply_chat_template_kwargs = {}

        output = await agent.run(
            {},
            raw_prompt=[{"role": "user", "content": "test the limit"}],
            extra_info={"db_path": "sample.sqlite"},
        )

        self.assertEqual(len(manager.calls), 6)
        self.assertEqual(output.extra_fields["skysql_tool_call_count"], 5)
        self.assertEqual(output.extra_fields["skysql_tool_call_limit_reached"], 1)
        self.assertEqual(output.extra_fields["skysql_termination_reason"], "tool_call_limit")
        self.assertEqual(tokenizer.decode(output.response_ids).count(MODULE.OBSERVATION_OPEN), 5)


if __name__ == "__main__":
    unittest.main()
