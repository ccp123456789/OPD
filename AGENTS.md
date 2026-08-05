# OPD / Text-to-SQL Agent 规范

本文件约束在本仓库中协助训练与实验的 AI Agent（及人工实验者）的行为。  
更细的 Text-to-SQL 实验说明见 [`experiments/text2sql/README.md`](experiments/text2sql/README.md)。

## 1. 训练结束后必须写实验记录

每次 **smoke / main 训练结束、中断、或明确失败停机** 后，Agent 必须把报告写入**集中目录**（不要只写在 run 目录里）：

```text
experiments/text2sql/records/
```

文件命名：

```text
YYYYMMDD__<method>__<budget>__seedXXXX__cfg-<hash>[__tag].md
```

示例：

```text
experiments/text2sql/records/20260720__opd__main__seed0042__cfg-d64e3c1d.md
```

并同步更新 [`experiments/text2sql/records/INDEX.md`](experiments/text2sql/records/INDEX.md) 一行摘要。

模板见 [`experiments/text2sql/templates/EXPERIMENT_REPORT.md`](experiments/text2sql/templates/EXPERIMENT_REPORT.md)。  
复制模板后按事实填写；未知项写 `N/A`，禁止编造指标。  
报告内必须写明对应的 `Run 目录`（`runs/text2sql/...`），以便回溯 checkpoint / rollout / 日志。

### 触发时机

| 时机 | 是否写报告 |
|---|---|
| `main` / `smoke` 正常跑完 | 必须 |
| 用户中断 / OOM / 配置错误导致停训 | 必须（状态标为 failed/aborted） |
| 仅 `--dry-run` | 不写 |
| 用户明确说「先别写报告」 | 可暂缓，但应提醒路径与待填项 |

### 报告必备章节

1. **元信息**：日期、操作者/Agent、run 路径、git commit、启动命令  
2. **方法**：`gold_sft` / `opd` / `ropd` / `grpo_exec` 等；关键超参（lr、LoRA、rollout n、top-k…）  
3. **环境**：容器、GPU 型号与数量、划分（Student/Teacher）、关键软件版本  
4. **数据**：协议、train/eval 路径与条数、empty_gold_policy  
5. **模型**：Student / Teacher 路径、词表是否对齐、LoRA 与否  
6. **训练结果**：完成步数、checkpoint 列表、耗时、关键曲线（如 `true_reward`、overlap、pg_loss）  
7. **问题与现象**：OOM、格式崩溃（`<sql>` vs `<solution>`）、异常指标等  
8. **结论与下一步**：可复现命令、建议动作  

### 指标来源（勿混淆）

| 名称 | 含义 | 不是 |
|---|---|---|
| `critic/true_reward/mean` | 本 step 训练集 batch 上 Student **采样** EX（格式错=0） | 不是全量 train / 不是 test greedy |
| Teacher `critic/score` | OPD token 奖励相关 | 不是 SQL EX |
| 最终 Safe-EX | 离线 `evaluate.py` greedy | 训练日志里默认没有 |

Rollout 明细：`<run_dir>/rollouts/<step>.jsonl`。

## 2. 实验目录约定

| 用途 | 路径 |
|---|---|
| 实验记录（Markdown，可入库） | `experiments/text2sql/records/` |
| 记录索引 | `experiments/text2sql/records/INDEX.md` |
| 报告模板 | `experiments/text2sql/templates/EXPERIMENT_REPORT.md` |
| 配置与启动 | `experiments/text2sql/launch.py` + `configs/` |
| 启动脚本示例 | `scripts/text2sql/run_opd_main.sh` |
| 训练产物（权重/rollout） | `runs/text2sql/...` |
| 控制台日志 | `runs/text2sql/logs/` |

不要把大体量 checkpoint / rollout 提交进 git；`records/` 下的 Markdown 报告可以入库。

## 3. 改训练配置时的注意点

- OPD 要求 Student/Teacher **词表与 tokenizer 一致**（见 `check_model_compatibility.py`）。  
- `resume_mode=disable` 时同 cfg hash 目录已存在会拒绝启动；需换 `--tag` 或清理失败空目录。  
- 未获用户明确要求时，不要擅自开始/停止长时间训练；停训前说明原因。

## 4. 语言

与用户沟通默认使用中文；报告正文使用中文，专有名词可保留英文。
