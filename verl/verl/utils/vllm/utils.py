# Copyright 2024 Bytedance Ltd. and/or its affiliates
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


from msgspec import field
from packaging import version as vs

# vLLM >= 0.20 renamed vllm.lora.models -> vllm.lora.lora_model
try:
    from vllm.lora.lora_model import LoRAModel
except ImportError:  # pragma: no cover - older vLLM
    from vllm.lora.models import LoRAModel

from vllm.lora.request import LoRARequest
from vllm.lora.utils import get_adapter_absolute_path
from vllm.lora.worker_manager import LRUCacheWorkerLoRAManager

from verl.third_party.vllm import get_version


class TensorLoRARequest(LoRARequest):
    peft_config: dict = field(default=None)
    lora_tensors: dict = field(default=None)


def _lora_extra_vocab_size(lora_config) -> int:
    """vLLM <0.20 used lora_extra_vocab_size; 0.20+ dropped the field (always 0)."""
    return int(getattr(lora_config, "lora_extra_vocab_size", 0) or 0)


class VLLMHijack:
    @staticmethod
    def hijack():
        def hijack__load_adapter(self, lora_request: TensorLoRARequest) -> LoRAModel:
            """
            based on vllm.lora.worker_manager.WorkerLoRAManager._load_adapter, support load adapter with lora tensors

            Reason:
            VLLM does not support adding LoRA from tensors directly. It only supports adding LoRA via file paths.
            To synchronize the LoRA tensors of the actor model, we need to find a workaround to enable VLLM to
            load memory-based LoRA tensors.
            """
            try:
                supported_lora_modules = self._adapter_manager.supported_lora_modules
                packed_modules_mapping = self._adapter_manager.packed_modules_mapping
                expected_lora_lst: list[str] = []
                for module in supported_lora_modules:
                    if module in packed_modules_mapping:
                        expected_lora_lst.extend(packed_modules_mapping[module])
                    else:
                        expected_lora_lst.append(module)
                    if module == "experts":
                        expected_lora_lst.append(module)
                expected_lora_modules = set(expected_lora_lst)

                from vllm.lora.peft_helper import PEFTHelper

                model = self._adapter_manager.model
                hf_to_vllm_mapper = getattr(model, "hf_to_vllm_mapper", None)
                lora_skip_prefixes = getattr(model, "lora_skip_prefixes", None)

                if isinstance(lora_request, TensorLoRARequest):
                    peft_config = lora_request.peft_config
                    lora_tensors = lora_request.lora_tensors
                    peft_helper = PEFTHelper.from_dict(peft_config)
                else:
                    lora_path = get_adapter_absolute_path(lora_request.lora_path)
                    peft_helper = PEFTHelper.from_local_dir(
                        lora_path,
                        self.max_position_embeddings,
                        getattr(lora_request, "tensorizer_config_dict", None),
                    )

                # Validates the LoRA configuration against requirements before
                # loading weights, throwing an exception if validation fails.
                peft_helper.validate_legal(self.lora_config)

                # vLLM 0.20+ from_lora_tensors / from_local_checkpoint dropped
                # embedding_modules and target_embedding_padding in favor of
                # model_vocab_size. Keep a fallback for older wheels.
                common_kwargs = {
                    "peft_helper": peft_helper,
                    "device": "cpu",
                    "dtype": self.lora_config.lora_dtype,
                    "weights_mapper": hf_to_vllm_mapper,
                }

                if isinstance(lora_request, TensorLoRARequest):
                    try:
                        lora = self._lora_model_cls.from_lora_tensors(
                            lora_model_id=lora_request.lora_int_id,
                            tensors=lora_tensors,
                            model_vocab_size=self.vocab_size,
                            skip_prefixes=lora_skip_prefixes,
                            **common_kwargs,
                        )
                    except TypeError:
                        lora = self._lora_model_cls.from_lora_tensors(
                            lora_model_id=lora_request.lora_int_id,
                            tensors=lora_tensors,
                            embeddings=None,
                            target_embedding_padding=self.vocab_size + _lora_extra_vocab_size(self.lora_config),
                            embedding_modules=self.embedding_modules,
                            embedding_padding_modules=self.embedding_padding_modules,
                            **common_kwargs,
                        )
                else:
                    try:
                        lora = self._lora_model_cls.from_local_checkpoint(
                            lora_path,
                            expected_lora_modules,
                            lora_model_id=lora_request.lora_int_id,
                            model_vocab_size=self.vocab_size,
                            tensorizer_config_dict=getattr(lora_request, "tensorizer_config_dict", None),
                            skip_prefixes=lora_skip_prefixes,
                            **common_kwargs,
                        )
                    except TypeError:
                        lora = self._lora_model_cls.from_local_checkpoint(
                            lora_path,
                            expected_lora_modules,
                            lora_model_id=lora_request.lora_int_id,
                            target_embedding_padding=self.vocab_size + _lora_extra_vocab_size(self.lora_config),
                            embedding_modules=self.embedding_modules,
                            embedding_padding_modules=self.embedding_padding_modules,
                            **common_kwargs,
                        )
            except Exception as e:
                raise e

            extra_vocab = getattr(lora, "extra_vocab_size", 0) or 0
            allowed_extra = _lora_extra_vocab_size(self.lora_config)
            if extra_vocab > allowed_extra:
                raise ValueError(
                    f"LoRA added vocab size {extra_vocab} is greater than lora_extra_vocab_size {allowed_extra}."
                )
            return lora

        def do_hijack(target_cls, target_method_name, hooking_method):
            setattr(target_cls, target_method_name, hooking_method)

        do_hijack(LRUCacheWorkerLoRAManager, "_load_adapter", hijack__load_adapter)


def is_version_ge(pkg: str = "vllm", minver: str = "0.7.3"):
    """check if the package version is greater than or equal to the minimum version"""
    return vs.parse(get_version(pkg)) >= vs.parse(minver)
