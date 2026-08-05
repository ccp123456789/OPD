from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


# The evaluator deliberately imports pyarrow at module load, while these tests
# exercise only pure protocol logic and fake model I/O.
if "pyarrow.parquet" not in sys.modules:
    pyarrow = types.ModuleType("pyarrow")
    parquet = types.ModuleType("pyarrow.parquet")
    pyarrow.parquet = parquet
    sys.modules["pyarrow"] = pyarrow
    sys.modules["pyarrow.parquet"] = parquet

MODULE_PATH = Path(__file__).with_name("evaluate.py")
SPEC = importlib.util.spec_from_file_location("text2sql_evaluate_under_test", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
evaluate = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = evaluate
SPEC.loader.exec_module(evaluate)


class FakeTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert add_generation_prompt is True
        rendered = "PROMPT:" + "|".join(message["content"] for message in messages) + "\nASSISTANT:"
        return self.encode(rendered, add_special_tokens=False) if tokenize else rendered

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return list(text.encode("utf-8"))


class FakeSamplingParams:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class FakeCandidate:
    def __init__(self, text):
        self.text = text
        self.token_ids = list(text.encode("utf-8"))


class FakeRequestOutput:
    def __init__(self, text):
        self.outputs = [FakeCandidate(text)]


class ScriptedLLM:
    def __init__(self, scripted_batches):
        self.scripted_batches = list(scripted_batches)
        self.calls = []

    def generate(self, prompts, sampling_params, use_tqdm=False):
        self.calls.append((list(prompts), sampling_params, use_tqdm))
        texts = self.scripted_batches.pop(0)
        assert len(texts) == len(prompts)
        return [FakeRequestOutput(text) for text in texts]


class FakeHelpers:
    SQL_CLOSE = "</sql>"
    SOLUTION_CLOSE = "</solution>"
    OBSERVATION_OPEN = "<observation>"
    OBSERVATION_CLOSE = "</observation>"
    executed = []

    @staticmethod
    def _extract_action(generation):
        match = re.search(r"<(sql|solution)>(.*?)</\1>", generation, re.I | re.S)
        return None if match is None else (match.group(1).lower(), match.group(2).strip())

    @staticmethod
    def _fit_payload_to_bytes(payload, _max_result_bytes):
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    @classmethod
    def _execute_readonly_sql(cls, sql, **kwargs):
        cls.executed.append((sql, kwargs))
        return json.dumps({"ok": True, "rows": [[1]]}, separators=(",", ":")), True


def agent_args(**overrides):
    values = {
        "database_root": Path("/database-root"),
        "max_model_len": 9217,
        "max_tokens": 4096,
        "max_tool_calls": 5,
        "max_result_rows": 50,
        "max_result_bytes": 4096,
        "max_sql_bytes": 65536,
        "seed": 42,
        "timeout_ms": 5000,
        "tool_workers": 4,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def sample_row(index=7):
    return {
        "data_source": "spider_dev",
        "prompt": [{"role": "user", "content": "return one"}],
        "extra_info": {"index": index, "db_id": "db", "db_path": "db/db.sqlite"},
        "reward_model": {"ground_truth": "SELECT 1"},
        "protocol": "direct_v1",
    }


class AgentGenerationTests(unittest.TestCase):
    def setUp(self):
        FakeHelpers.executed = []

    def test_sql_observation_solution_is_a_real_two_turn_trajectory(self):
        llm = ScriptedLLM(
            [["<think>inspect</think><sql>SELECT 1</sql>"], ["<solution>SELECT 1</solution>"]]
        )
        records = evaluate._run_agent_batch(
            llm=llm,
            tokenizer=FakeTokenizer(),
            SamplingParams=FakeSamplingParams,
            rows=[sample_row()],
            args=agent_args(),
            split="dev",
            helpers=FakeHelpers,
        )

        self.assertEqual(len(llm.calls), 2)
        second_prompt_ids = llm.calls[1][0][0]["prompt_token_ids"]
        self.assertIn("<observation>", bytes(second_prompt_ids).decode("utf-8"))
        self.assertEqual(llm.calls[0][1][0].stop, ["</sql>", "</solution>"])
        self.assertTrue(llm.calls[0][1][0].include_stop_str_in_output)
        self.assertLess(llm.calls[1][1][0].max_tokens, llm.calls[0][1][0].max_tokens)
        self.assertEqual(FakeHelpers.executed[0][0], "SELECT 1")
        record = records[0]
        self.assertEqual(record["protocol"], "agent_v1")
        self.assertIn("<sql>SELECT 1</sql>", record["response"])
        self.assertIn("<observation>", record["response"])
        self.assertTrue(record["response"].endswith("<solution>SELECT 1</solution>"))
        self.assertEqual(record["agent_metrics"]["tool_calls"], 1)
        self.assertEqual(record["agent_metrics"]["assistant_turns"], 2)
        self.assertEqual(record["agent_metrics"]["num_turns"], 4)
        self.assertEqual(record["agent_metrics"]["termination_reason"], "solution")

    def test_sixth_sql_is_not_executed_after_five_tool_calls(self):
        llm = ScriptedLLM([[f"<sql>SELECT {turn}</sql>"] for turn in range(6)])
        record = evaluate._run_agent_batch(
            llm=llm,
            tokenizer=FakeTokenizer(),
            SamplingParams=FakeSamplingParams,
            rows=[sample_row()],
            args=agent_args(),
            split="dev",
            helpers=FakeHelpers,
        )[0]

        self.assertEqual(len(FakeHelpers.executed), 5)
        self.assertEqual(record["agent_metrics"]["tool_calls"], 5)
        self.assertEqual(record["agent_metrics"]["assistant_turns"], 6)
        self.assertEqual(record["agent_metrics"]["termination_reason"], "tool_call_limit")
        self.assertEqual(record["agent_metrics"]["tool_call_limit_reached"], 1)


class ProtocolSelectionTests(unittest.TestCase):
    def test_reward_function_is_selected_by_protocol(self):
        with tempfile.TemporaryDirectory() as directory:
            module_path = Path(directory) / "reward.py"
            module_path.write_text(
                "def compute_score(**kwargs): return {'score': 1, 'kind': 'direct'}\n"
                "def compute_score_multiturn(**kwargs): return {'score': 1, 'kind': 'agent'}\n",
                encoding="utf-8",
            )
            direct = evaluate._load_reward_function(module_path, "direct_v1")
            agent = evaluate._load_reward_function(module_path, "agent_v1")
        self.assertEqual(direct()["kind"], "direct")
        self.assertEqual(agent()["kind"], "agent")

    def test_agent_resume_requires_explicit_matching_protocol(self):
        with self.assertRaisesRegex(ValueError, "without protocol metadata"):
            evaluate.validate_prediction_protocol({1: {"response": "x"}}, "agent_v1", Path("x"))
        with self.assertRaisesRegex(ValueError, "different protocol"):
            evaluate.validate_prediction_protocol(
                {1: {"protocol": "direct_v1", "response": "x"}}, "agent_v1", Path("x")
            )
        # Legacy direct predictions intentionally remain scoreable.
        evaluate.validate_prediction_protocol({1: {"response": "x"}}, "direct_v1", Path("x"))

    def test_dataset_protocol_and_agent_name_must_match_cli(self):
        with self.assertRaisesRegex(ValueError, "does not match --protocol"):
            evaluate.validate_dataset_rows([sample_row()], "agent_v1", Path("data.parquet"))
        agent_row = dict(sample_row())
        agent_row["protocol"] = "agent_v1"
        agent_row["agent_name"] = "wrong_agent"
        with self.assertRaisesRegex(ValueError, "invalid agent_name"):
            evaluate.validate_dataset_rows([agent_row], "agent_v1", Path("data.parquet"))


class DirectCompatibilityTests(unittest.TestCase):
    def test_direct_generation_still_calls_vllm_once_per_batch(self):
        tokenizer = FakeTokenizer()

        class FakeLLMFactory:
            latest = None

            def __init__(self, **_kwargs):
                type(self).latest = self
                self.inner = ScriptedLLM([["<solution>SELECT 1</solution>"]])

            def get_tokenizer(self):
                return tokenizer

            def generate(self, *args, **kwargs):
                return self.inner.generate(*args, **kwargs)

        fake_vllm = types.ModuleType("vllm")
        fake_vllm.LLM = FakeLLMFactory
        fake_vllm.SamplingParams = FakeSamplingParams

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_dir = root / "data"
            data_dir.mkdir()
            (data_dir / evaluate.SPLIT_FILES["dev"]).write_bytes(b"parquet-fixture")
            args = SimpleNamespace(
                batch_size=8,
                data_dir=data_dir,
                database_root=root / "databases",
                dtype="bfloat16",
                enable_prefix_caching=False,
                enforce_eager=False,
                gpu_memory_utilization=0.8,
                max_model_len=9217,
                max_num_seqs=8,
                max_result_bytes=4096,
                max_result_rows=50,
                max_samples=-1,
                max_sql_bytes=65536,
                max_tokens=1024,
                max_tool_calls=5,
                model="fake-model",
                output_dir=root / "output",
                overwrite=False,
                protocol="direct_v1",
                run_name="direct",
                seed=42,
                splits=["dev"],
                tensor_parallel_size=1,
                timeout_ms=5000,
                tokenizer=None,
                tool_workers=1,
                trust_remote_code=False,
            )
            with mock.patch.dict(sys.modules, {"vllm": fake_vllm}), mock.patch.object(
                evaluate, "load_rows", return_value=[sample_row()]
            ), mock.patch.object(
                evaluate, "_load_agent_helpers", side_effect=AssertionError("agent path used")
            ):
                predictions_dir = evaluate.command_generate(args)

            self.assertEqual(len(FakeLLMFactory.latest.inner.calls), 1)
            self.assertIsInstance(FakeLLMFactory.latest.inner.calls[0][1], FakeSamplingParams)
            record = json.loads((predictions_dir / "dev.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(record["protocol"], "direct_v1")
            metadata = json.loads(
                (predictions_dir.parent / "generation.json").read_text(encoding="utf-8")
            )
            self.assertEqual(metadata["protocol"], "direct_v1")
            self.assertEqual(metadata["data"]["dev"]["sha256"], evaluate.sha256(data_dir / evaluate.SPLIT_FILES["dev"]))


if __name__ == "__main__":
    unittest.main()
