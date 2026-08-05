# 实验报告：DashScope qwen-plus ROPD API smoke

## 1. 元信息

| 项 | 内容 |
|---|---|
| 日期 (UTC+8) | 2026-07-28 |
| 状态 | `completed` |
| Run 目录 | `runs/text2sql/direct_v1/qwen25coder3b/ropd/smoke/seed-0042__cfg-d473e9d6__dashscope-qwen-plus/` |
| 配置 hash | `cfg-d473e9d6` |
| Seed | 42 |
| Git commit | `4532fd35ccfdde82adc918b265e4c964534e83d1`（dirty worktree） |
| 启动命令 | `scripts/text2sql/run_ropd_dashscope.sh smoke --run` |
| 训练日志 | `runs/text2sql/logs/20260728__ropd__smoke__dashscope-qwen-plus.log` |
| 操作者 | Codex Agent |

## 2. 方法与目的

| 项 | 内容 |
|---|---|
| Method | `ropd` |
| 目的 | 验证除 Student 外全部使用阿里云百炼 API 的 ROPD 全链路，并与同预算本地 Judge smoke 比较速度 |
| Protocol | `direct_v1` |
| 训练信号 | qwen-plus Teacher → qwen-plus Rubricator → qwen-plus Verifier 的归一化 rubric reward；SQL Safe-EX 不进入训练 reward |
| 关键超参 | lr=1e-6；rollout n=2；temperature=0.7；Teacher answers=4；max concurrency=4；LoRA rank=0；steps=2；batch=4 |

API 使用北京地域 OpenAI-compatible Chat Completions endpoint。Key 从
`.env.ropd` 的 `DASHSCOPE_API_KEY` 读取；Key 未写入 YAML、日志或
`command.json`。

## 3. 环境

| 项 | 内容 |
|---|---|
| 机器 / 容器 | `ccp-remote1` / `opd-text2sql` |
| GPU | 8× NVIDIA GeForce RTX 5090 32GB（本实验 Student 使用 4 张） |
| 卡划分 | Student=`0,1,2,4`；Teacher/Rubricator/Verifier=DashScope API；未启动本地 Judge |
| 关键软件 | PyTorch 2.11.0+cu130；transformers 4.57.3；vLLM 0.20.2；verl（仓库内版本） |

## 4. 数据

| Split | 路径 | 条数 | 用途 |
|---|---|---:|---|
| train | `data/skysql/direct_v1/train.parquet` | 653（smoke 随机选 8） | 训练 |
| spider_dev | `data/skysql/direct_v1/test_spider_dev.parquet` | 1034（配置选 8） | 本次未运行 validation |

- `empty_gold_policy`：`exact`，但本次训练 reward 来自 ROPD rubric。
- 每 step Student rollout：`4 × 2 = 8`；两步合计 16 条。
- 每 step 4 个 prompt 组；每组 4 次 Teacher、1 次 Rubricator、1 次
  Verifier，共约 24 次 API 请求；两步约 48 次。

## 5. 模型

| 角色 | 路径 / 模型名 | 备注 |
|---|---|---|
| Student | `/models/Qwen/Qwen2.5-Coder-3B-Instruct` | 全参数训练 |
| Teacher | `qwen-plus` | DashScope API |
| Rubricator | `qwen-plus` | DashScope API |
| Verifier | `qwen-plus` | DashScope API |
| Tokenizer 对齐 | N/A | ROPD 仅使用文本和 rubric，不读取 Teacher logits |

## 6. 训练结果

| 项 | 内容 |
|---|---|
| 计划 / 完成步数 | 2 / 2 |
| Checkpoints | `global_step_1`、`global_step_2` |
| 端到端墙钟 | 约 2 分 58 秒（含 Student/Ray 初始化和两次约 20 秒 checkpoint 保存） |
| 训练进度墙钟 | 1 分 51 秒 |
| Reward 阶段 | step 1=30.28s；step 2=28.94s；均值=29.61s |
| 不含 checkpoint 的 step | step 1=37.80s；step 2=32.95s；均值=35.37s |
| Rubric reward | step 1=0.7101；step 2=0.6252；均值=0.6677 |
| Judge 质量 | 8/8 组成功；0 fallback；0 judge error；effective group rate=100% |
| Student 显存峰值 | allocated=18.47GB；reserved=22.16GB |
| Final validation | `None` |

同预算本地 Qwen3-30B-A3B Judge smoke 日志
`20260727__ropd__smoke__seed0042__cfg-3e0a89b5__e2e-local-vllm.out.log`
的 reward 阶段为 87.00s / 59.68s，均值 73.34s；不含 checkpoint 的
step 均值为 78.83s。因此本次 API smoke：

- reward 阶段约快 `73.34 / 29.61 = 2.48×`；
- 完整训练 step（不含保存）约快 `78.83 / 35.37 = 2.23×`。

两种 Judge 的 rubric 和打分标尺不同，reward 均值不能直接当作模型
效果优劣。2-step smoke 也不足以判断最终 Text-to-SQL 能力。

## 7. 问题与现象

- 8 个 prompt 组中只有 1 组的两条 Student rollout 得分不同，有效
  组内差异率为 12.5%。
- step 2 四个组的两条 rollout 得分全部相同，因此 GRPO advantage
  全为 0，`grad_norm=0`，该 step 没有参数更新。
- 4 次 Teacher 生成去重后，每组只有 1～2 条不同答案：
  3 组为 1 条、5 组为 2 条。`teacher_answer_count=4` 存在重复开销。
- 训练成功退出。末尾 DataLoader worker traceback 出现在退出清理
  阶段，不影响 checkpoint 和成功状态。
- `Final validation metrics: None`，本次没有固定验证集效果指标。

## 8. 结论与下一步

- 结论：DashScope `qwen-plus` 可完整承担 Teacher、Rubricator、
  Verifier，结构化 rubric/verifier 输出解析正常，API reward 墙钟显著
  低于同预算本地 30B Judge。
- 风险：smoke 的组内区分度偏低。直接跑 100 step 前，应先做一个
  10～20 step 中等预算实验，观察非零 advantage 组比例和 API 费用。
- 建议测试 `rollout.n=4` 的正式 batch，因为主实验每组 4 条 rollout，
  比 smoke 的 n=2 更可能产生组内差异。
- 最终效果必须在相同 Spider dev/test Safe-EX 上比较 base、本地 Judge
  ROPD 和 API Judge ROPD checkpoint，不能比较两种 Judge 的 rubric
  reward 数值。
- API Key 曾经通过对话明文提供，实验配置完成后建议轮换。

复现命令：

```bash
# dry-run
scripts/text2sql/run_ropd_dashscope.sh smoke

# 2-step smoke
scripts/text2sql/run_ropd_dashscope.sh smoke --run

# 100-step main（需先确认预算）
scripts/text2sql/run_ropd_dashscope.sh main --run
```

## 9. 附件索引

| 文件 | 说明 |
|---|---|
| `resolved.yaml` | 最终配置 |
| `command.json` | 启动 argv，不含 API Key |
| `ropd_debug/ropd_reward_debug.jsonl` | 逐组 Judge 质量与 reward |
| `rollouts/1.jsonl`、`rollouts/2.jsonl` | Student 输出与 rubric reward |
| `checkpoints/global_step_1`、`global_step_2` | 权重、优化器、HF 模型 |
