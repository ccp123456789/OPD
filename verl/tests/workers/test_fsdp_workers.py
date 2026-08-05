# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from verl.workers.fsdp_workers import ActorRolloutRefWorker, RewardModelWorker


def test_actor_rollout_ref_worker_actor_ref_model():
    """Test specifying different reference/actor model"""
    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "8888"

    config_str = """
    model:
      path: Qwen/Qwen2.5-0.5B-Instruct
    actor:
      _target_: verl.workers.config.FSDPActorConfig
      strategy: fsdp
      fsdp_config:
        _target_: verl.workers.config.FSDPEngineConfig
        fsdp_size: -1
        forward_prefetch: false
      profiler:
        tool: torch_memory
        save_path: ./mem_snapshots
        tool_config:
          torch_memory:
            _target_: verl.utils.profiler.config.TorchMemoryToolConfig
            trace_alloc_max_entries: 100000
            stack_depth: 32
    ref:
      model:
        path: Qwen/Qwen2.5-1.5B-Instruct
      fsdp_config:
        _target_: verl.workers.config.FSDPEngineConfig
        fsdp_size: -1
      profiler:
        tool: torch_memory
        save_path: ./mem_snapshots
        tool_config:
          torch_memory:
            _target_: verl.utils.profiler.config.TorchMemoryToolConfig
            trace_alloc_max_entries: 100000
            stack_depth: 32
      log_prob_micro_batch_size: 1
      ulysses_sequence_parallel_size: 1
      entropy_from_logits_with_chunking: false
    """
    dict_conf = OmegaConf.create(config_str)
    actor_rollout_ref_worker = ActorRolloutRefWorker(dict_conf, role="ref")
    actor_rollout_ref_worker.init_model()

    model_config = actor_rollout_ref_worker.ref_module_fsdp._fsdp_wrapped_module.config
    assert model_config.hidden_size == 1536

    # set ref.model to null, fallback to default case where actor is the same as reference
    dict_conf["ref"]["model"] = None
    actor_rollout_ref_worker = ActorRolloutRefWorker(dict_conf, role="ref")
    actor_rollout_ref_worker.init_model()

    model_config = actor_rollout_ref_worker.ref_module_fsdp._fsdp_wrapped_module.config
    assert model_config.hidden_size == 896


@pytest.mark.parametrize("shape", [(7, 19), (2, 5, 19)])
def test_reward_model_teacher_entropy_is_chunked_and_matches_reference(monkeypatch, shape):
    worker = SimpleNamespace(config={"teacher_entropy_chunk_size": 2})
    logits = torch.randn(*shape, dtype=torch.bfloat16)
    observed_chunk_rows = []
    original_log_softmax = F.log_softmax

    def recording_log_softmax(value, *args, **kwargs):
        observed_chunk_rows.append(value.reshape(-1, value.shape[-1]).shape[0])
        return original_log_softmax(value, *args, **kwargs)

    monkeypatch.setattr(F, "log_softmax", recording_log_softmax)
    actual = RewardModelWorker._compute_entropy_safe(worker, logits)
    reference_log_probs = original_log_softmax(logits.float(), dim=-1)
    reference = -(reference_log_probs.exp() * reference_log_probs).sum(dim=-1)

    assert actual.shape == logits.shape[:-1]
    assert actual.dtype == torch.float32
    assert max(observed_chunk_rows) <= 2
    torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("chunk_size", [0, -1, True])
def test_reward_model_teacher_entropy_rejects_invalid_chunks(chunk_size):
    worker = SimpleNamespace(config={})
    logits = torch.randn(2, 7)

    with pytest.raises(ValueError, match="positive integer"):
        RewardModelWorker._compute_entropy_safe(worker, logits, chunk_size=chunk_size)
