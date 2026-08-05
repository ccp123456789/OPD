# 实验报告：OPD 7B Student + OmniSQL Teacher（LoRA）main

## 1. 元信息

| 项 | 内容 |
|---|---|
| 日期 (UTC+8) | 2026-07-20 |
| 状态 | `completed` |
| Run 目录 | `runs/text2sql/direct_v1/qwen25coder7b_omnisql7b/opd/main/seed-0042__cfg-d64e3c1d/` |
| 配置 hash | `cfg-d64e3c1d` |
| Seed | 42 |
| Git commit | `4532fd35ccfdde82adc918b265e4c964534e83d1`（dirty） |
| 启动命令 | `bash scripts/text2sql/run_opd_main.sh --detach`（容器 `opd-text2sql`） |
| 训练日志 | `runs/text2sql/logs/opd_main_seed42_20260720_071753.log` |
| 操作者 | Agent + 人工 |

## 2. 方法与目的

| 项 | 内容 |
|---|---|
| Method | `opd` |
| 目的 | 将 OmniSQL-7B 能力蒸馏到 Qwen2.5-Coder-7B-Instruct（单轮 Text-to-SQL） |
| Protocol | `direct_v1`（仅 `<solution>SQL</solution>`） |
| 训练信号 | Teacher token-level Top-16（`token_reward_direct`）；SQL EX **不进梯度** |
| 关键超参 | lr=`3e-6`；LoRA rank/alpha=`32`；rollout n=`4`；T=`0.7`；top_p=`0.95`；steps=`100`；batch=`32`；`max_tokens_per_gpu=`9217`；vLLM util=`0.35` |

相对全参 OPD：为在 32GB 卡上避免 `update_actor` OOM 启用 LoRA，并下调 vLLM 显存占用。

## 3. 环境

| 项 | 内容 |
|---|---|
| 容器 | `opd-text2sql`（挂载 `/data/ccp/OPD`→`/workspace/OPD`，`/data/models`→`/models`） |
| GPU | 8× RTX 5090 32GB |
| 卡划分 | Student hybrid 4 卡 + Teacher 4 卡；vLLM TP=2 |
| 关键软件 | vLLM 0.20.2；peft 可用；verl 可编辑安装；曾修 `LoRAConfig.lora_extra_vocab_size` 与 vLLM 0.20 API 兼容 |

## 4. 数据

| Split | 路径 | 条数 | 用途 |
|---|---|---:|---|
| train | `data/skysql/direct_v1/train.parquet` | 653 | 训练 |
| spider_dev | `data/skysql/direct_v1/test_spider_dev.parquet` | 1034 | 离线选 ckpt（`test_freq=-1`，训练期未跑） |
| spider_test | `.../test_spider_test.parquet` | 2147 | 最终主测（未跑） |
| dk / realistic / syn | 对应 parquet | 535 / 508 / 1034 | 鲁棒性（未跑） |

- `empty_gold_policy=exact`
- 每 step 诊断 EX：`32×4=128` 条采样（**不是**全量 train / test）

## 5. 模型

| 角色 | 路径 | 备注 |
|---|---|---|
| Student | `/models/Qwen/Qwen2.5-Coder-7B-Instruct` | LoRA rank=32 |
| Teacher | `/models/OmniSQL-7B` | 独立资源池；tokenizer 已与 Student 对齐 |
| Tokenizer 对齐 | 是 | OPD 必需 |

训练用 `prompt` **不含** `<sql>`，system 要求 `<solution>`。`source_prompt` 审计字段含 OmniSQL 风格 `<sql>` tool 说明，**未**作为训练输入。

## 6. 训练结果

| 项 | 内容 |
|---|---|
| 计划步数 | 100 |
| 实际完成步数 | 100 |
| Checkpoints | `global_step_20/40/60/80/100` |
| 墙钟时间 / 约 s/step | 约 1h25m；稳定期 ~50 s/step |
| `true_reward` 趋势（采样 EX） | step1≈0.12 → 10≈0.26 → 20≈0.16 → 40≈0.09 → **50–100≈0.0** |
| 其他关键指标 | overlap 全程约 0.62–0.63；后期 `true_reward` 无参考价值 |

格式趋势（rollout 抽查）：

| Step | `<solution>` 占比 | 现象 |
|---:|---:|---|
| 1 | ~66% | 混有 `<sql>` |
| 25 | ~54% | `<sql>` 上升 |
| 40 | ~20% | 裸 SQL 增多 |
| 50+ | ~0% | 几乎无合法格式，mean≈0 |

## 7. 问题与现象

1. **全参 OPD OOM**：先在 `compute_log_prob`，后在 `update_actor` backward；改为 LoRA + 降低 `gpu_memory_utilization` / `max_tokens_per_gpu` 后可训。  
2. **vLLM 0.20 LoRA hijack**：缺 `lora_extra_vocab_size`；已改 `verl/verl/utils/vllm/utils.py`。  
3. **格式漂移**：Student 文本自生成，但 OmniSQL Teacher 先验可能强化 `<sql>`/裸 SQL，导致与 `direct_v1` 协议冲突，`true_reward` 崩盘。  
4. **同 cfg 重跑**：`resume_mode=disable` 需清空失败目录或加 `--tag`。

## 8. 结论与下一步

- **结论**：LoRA-OPD 在 8×5090 上完整跑完 100 step 并保存 checkpoint；协议格式与 Teacher 风格冲突，约 step 50 后诊断 EX 失去参考价值。  
- **建议**：  
  1. 对 step 20/40（格式尚未完全崩）做 greedy `evaluate.py`；  
  2. 若继续 OPD：考虑 format reward / 拒绝非 `<solution>`，或换与协议一致的 Teacher 输出习惯；  
  3. 对比实验：同 Student 的 `grpo_exec`（无 Teacher）与 `gold_sft`。  
- **复现命令**：

```bash
docker exec -it opd-text2sql bash
cd /workspace/OPD
bash scripts/text2sql/run_opd_main.sh --detach
# 若目录已存在：
# bash scripts/text2sql/run_opd_main.sh --detach --tag retry1
```

## 9. 附件索引

| 文件 | 说明 |
|---|---|
| `<run_dir>/resolved.yaml` / `command.json` / `git.json` | 配置与启动记录 |
| `<run_dir>/rollouts/*.jsonl` | 逐步生成与 EX 诊断 |
| `<run_dir>/checkpoints/global_step_*` | 权重 |
| `runs/text2sql/logs/opd_main_seed42_20260720_071753.log` | 控制台指标 |
