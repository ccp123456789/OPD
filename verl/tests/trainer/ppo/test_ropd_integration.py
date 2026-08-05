# Copyright 2026 OPD contributors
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

import numpy as np
import torch

from algo.ropd.reward_manager import RopdRewardManager
from verl import DataProto


class _Tokenizer:
    def decode(self, token_ids, skip_special_tokens=True):
        del skip_special_tokens
        return " ".join(str(int(token_id)) for token_id in token_ids)


def _static_role(model):
    return {
        "provider": "static",
        "model": model,
        "timeout_seconds": 5,
        "max_output_tokens": 256,
    }


def test_ropd_reward_manager_scores_grouped_student_rollouts():
    manager = RopdRewardManager(
        tokenizer=_Tokenizer(),
        num_examine=0,
        compute_score=None,
        ropd={
            "teacher_answer_count": 4,
            "teacher": _static_role("static-teacher"),
            "rubricator": _static_role("static-rubricator"),
            "verifier": _static_role("static-verifier"),
            "max_concurrency": 1,
        },
    )
    raw_prompts = np.empty(4, dtype=object)
    raw_prompts[:] = [
        [{"role": "user", "content": "Question A"}],
        [{"role": "user", "content": "Question A"}],
        [{"role": "user", "content": "Question B"}],
        [{"role": "user", "content": "Question B"}],
    ]
    data = DataProto.from_dict(
        tensors={
            "prompts": torch.tensor([[1, 2], [1, 2], [3, 4], [3, 4]]),
            "responses": torch.tensor([[10, 11, 0], [12, 13, 0], [14, 15, 0], [16, 17, 0]]),
            "attention_mask": torch.tensor(
                [
                    [1, 1, 1, 1, 0],
                    [1, 1, 1, 1, 0],
                    [1, 1, 1, 1, 0],
                    [1, 1, 1, 1, 0],
                ]
            ),
        },
        non_tensors={
            "uid": np.array(["prompt-a", "prompt-a", "prompt-b", "prompt-b"], dtype=object),
            "raw_prompt": raw_prompts,
        },
    )

    result = manager(data, return_dict=True)

    assert result["reward_tensor"].shape == data.batch["responses"].shape
    assert result["reward_extra_info"]["group_size"] == [2, 2, 2, 2]
    assert all(0.0 <= score <= 1.0 for score in result["reward_extra_info"]["reward_score"])
    assert result["reward_control"]["ropd_mode"] is True


def test_ropd_multiturn_judge_receives_only_final_assistant_turn():
    # _build_groups is pure and does not require constructing API clients.
    manager = object.__new__(RopdRewardManager)
    manager.tokenizer = _Tokenizer()
    raw_prompts = np.empty(1, dtype=object)
    raw_prompts[0] = [{"role": "user", "content": "Question"}]
    data = DataProto.from_dict(
        tensors={
            "prompts": torch.tensor([[1, 2]]),
            # action_1 | database observation | final action
            "responses": torch.tensor([[10, 11, 20, 21, 30, 31, 0]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1, 0]]),
            "response_mask": torch.tensor([[1, 1, 0, 0, 1, 1, 0]]),
        },
        non_tensors={
            "uid": np.array(["prompt-a"], dtype=object),
            "raw_prompt": raw_prompts,
        },
    )

    groups = manager._build_groups(data)

    assert len(groups) == 1
    assert groups[0].rollouts[0].response_text == "30 31"
    # Reward placement still uses the full non-padding trajectory length.
    assert groups[0].rollouts[0].response_length == 6


def test_async_get_gen_batch_keeps_raw_prompt_for_ropd():
    """AgentLoop drops raw_prompt on return; trainer must keep it for ROPD."""
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer

    trainer = object.__new__(RayPPOTrainer)
    trainer.async_rollout_mode = True

    raw_prompts = np.empty(2, dtype=object)
    raw_prompts[:] = [
        [{"role": "user", "content": "Q1"}],
        [{"role": "user", "content": "Q2"}],
    ]
    batch = DataProto.from_dict(
        tensors={
            "input_ids": torch.tensor([[1, 2], [3, 4]]),
            "attention_mask": torch.tensor([[1, 1], [1, 1]]),
            "position_ids": torch.tensor([[0, 1], [0, 1]]),
        },
        non_tensors={
            "raw_prompt": raw_prompts,
            "uid": np.array(["a", "b"], dtype=object),
            "data_source": np.array(["synsql", "synsql"], dtype=object),
            "reward_model": np.array(
                [{"style": "rule", "ground_truth": "SELECT 1"}, {"style": "rule", "ground_truth": "SELECT 2"}],
                dtype=object,
            ),
            "extra_info": np.array([{"index": 0}, {"index": 1}], dtype=object),
            "agent_name": np.array(["skysql_agent", "skysql_agent"], dtype=object),
        },
    )

    gen_batch = trainer._get_gen_batch(batch)

    # Kept on the training batch for post-rollout ROPD scoring.
    assert "raw_prompt" in batch.non_tensor_batch
    assert batch.non_tensor_batch["raw_prompt"][0][0]["content"] == "Q1"
    # Also copied onto gen_batch so AgentLoop still receives chat messages.
    assert "raw_prompt" in gen_batch.non_tensor_batch
    assert "agent_name" in gen_batch.non_tensor_batch
    assert "agent_name" not in batch.non_tensor_batch
