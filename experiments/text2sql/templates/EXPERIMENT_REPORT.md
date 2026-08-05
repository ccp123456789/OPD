# 实验报告：\<简短标题\>

> 复制本模板到 `experiments/text2sql/records/`，按  
> `YYYYMMDD__<method>__<budget>__seedXXXX__cfg-<hash>.md` 命名后填写，并更新同目录 `INDEX.md`。  
> 填写原则：只写可核对事实；指标注明来源文件/日志字段。

## 1. 元信息

| 项 | 内容 |
|---|---|
| 日期 (UTC+8) | |
| 状态 | `completed` / `failed` / `aborted` / `running` |
| Run 目录 | `runs/text2sql/.../seed-XXXX__cfg-......../` |
| 配置 hash | `cfg-........` |
| Seed | |
| Git commit | |
| 启动命令 | |
| 训练日志 | `runs/text2sql/logs/...` |
| 操作者 | 人工 / Agent |

## 2. 方法与目的

| 项 | 内容 |
|---|---|
| Method | `opd` / `ropd` / `gold_sft` / `grpo_exec` / 其他 |
| 目的 | 一句话 |
| Protocol | `direct_v1` |
| 训练信号 | 例：OPD Teacher Top-16；EX 仅诊断 |
| 关键超参 | lr=；rollout n=；temperature=；top_k=；LoRA rank/alpha=；steps=；batch= |

## 3. 环境

| 项 | 内容 |
|---|---|
| 机器 / 容器 | 例：`opd-text2sql` |
| GPU | 例：8× RTX 5090 32GB |
| 卡划分 | 例：Student 4 + Teacher 4 |
| 关键软件 | PyTorch / vLLM / transformers / peft / verl |

## 4. 数据

| Split | 路径 | 条数 | 用途 |
|---|---|---:|---|
| train | `data/skysql/direct_v1/train.parquet` | 653 | 训练 |
| spider_dev | `.../test_spider_dev.parquet` | 1034 | 离线选 ckpt（训练期默认不跑） |
| spider_test | `.../test_spider_test.parquet` | 2147 | 最终主测 |
| 其他 | | | |

- `empty_gold_policy`：
- 每 step 诊断 EX 样本数：`global_batch_size × rollout.n`（例 32×4=128）

## 5. 模型

| 角色 | 路径 | 备注 |
|---|---|---|
| Student | | 全参 / LoRA |
| Teacher | | 无则 `N/A` |
| Tokenizer 对齐 | 是 / 否 | OPD 必须一致 |

## 6. 训练结果

| 项 | 内容 |
|---|---|
| 计划步数 | |
| 实际完成步数 | |
| Checkpoints | 例：`global_step_20/40/...` |
| 墙钟时间 / 约 s/step | |
| `true_reward` 趋势 | 例：early≈0.2 → late≈0（注明采样 EX） |
| 其他关键指标 | overlap / pg_loss / format 相关观察 |

可选：贴 3～5 个 step 的 `true_reward/mean` 或指向 `rollouts/`。

## 7. 问题与现象

- （例）OOM 阶段与配置改动  
- （例）输出格式从 `<solution>` 漂到 `<sql>` / 裸 SQL  
- （例）与 Teacher 先验冲突的假设  

## 8. 结论与下一步

- 结论：
- 建议下一步：
- 复现命令：

```bash
# 填写实际命令
```

## 9. 附件索引

| 文件 | 说明 |
|---|---|
| `resolved.yaml` | 最终配置 |
| `command.json` | 启动 argv |
| `rollouts/*.jsonl` | 逐步生成与 EX 诊断 |
| `checkpoints/` | 权重 |
