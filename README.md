# LLM 后训练实验台：OPD · ROPD · SFT · GRPO · Agent RL

在 **SkySQL Text-to-SQL** 任务上，用同一套数据与评测协议对比多种后训练路线：离线监督（SFT）、可验证奖励 RL（GRPO）、白盒 on-policy 蒸馏（OPD）、黑盒 rubric 蒸馏（ROPD），并支持 **单轮 direct** 与 **多轮 Agent（在线 SQL 执行 + observation）** 两种 rollout 协议。

> 详细操作手册见 [`experiments/text2sql/README.md`](experiments/text2sql/README.md)。  
> 方法原理与公式见 [`POST_TRAINING_METHODS_GUIDE_ZH.md`](POST_TRAINING_METHODS_GUIDE_ZH.md)。  
> 训练结束写实验报告见 [`AGENTS.md`](AGENTS.md)。

---

## 能力一览

| 方法 | 配置键 | 训练骨架 | 信号来源 | Teacher / Judge |
|------|--------|----------|----------|-----------------|
| **Gold SFT** | `gold_sft` | LlamaFactory FSDP SFT | Gold SQL 逐 token CE | 无 |
| **OPD** | `opd` | verl PPO + `token_reward_direct` | Top-k token 级 Teacher 概率 | 白盒 LM（需词表对齐） |
| **ROPD** | `ropd` | verl GRPO + rubric reward | Teacher → Rubricator → Verifier | 文本 / API / 本地 vLLM |
| **GRPO (exec)** | `grpo_exec` | verl GRPO | Safe SQLite 执行奖励 | 无 |

| 协议 | 配置键 | 说明 |
|------|--------|------|
| **Direct** | `direct_v1` | 单轮 `<solution>`，与历史结果兼容 |
| **Agent RL** | `agent_v1` | 多轮 `<sql>` / `<observation>` / `<solution>`，训练时在线 AgentLoop |

SFT 当前仅支持 `direct_v1`（无专家多轮轨迹）；**GRPO / OPD / ROPD** 可同时选 `agent_v1`。

统一入口（默认 **dry-run**，加 `--run` 才真正训练）：

```bash
python experiments/text2sql/launch.py --method opd --budget smoke
python experiments/text2sql/launch.py --protocol agent_v1 --method grpo_exec --budget smoke
```

---

## 仓库结构

```text
.
├── experiments/text2sql/   # 配置、launch、evaluate、实验 records
├── algo/                   # ROPD 集成（teacher / rubric / verifier）
├── verl/                   # 基于 verl 的 PPO/GRPO、text2sql reward、agent loop 改动
├── LlamaFactory/           # Gold SFT 后端
├── scripts/
│   ├── data/               # SkySQL 下载与 parquet 派生
│   └── text2sql/           # 环境检查、容器与常用启动脚本
├── training/               # ROPD judge vLLM 等辅助脚本
├── prompts/                # ROPD rubricator / verifier 模板
├── runs/text2sql/          # 训练产物（已 gitignore，勿提交）
└── data/skysql/            # 本地数据（已 gitignore，脚本生成）
```

---

## 环境

**RL / OPD / ROPD / GRPO（verl）**

```bash
conda create -n verl python=3.12
conda activate verl
cd verl/
USE_MEGATRON=0 bash scripts/install_vllm_sglang_mcore.sh
pip install "openai>=2,<3" "pydantic>=2,<3" "python-dotenv>=1"   # ROPD
```

**SFT（LlamaFactory）**

```bash
conda create -n sft python=3.11
conda activate sft
cd LlamaFactory/
pip install -e .
pip install -r requirements/metrics.txt
```

GPU 自检（示例：8× RTX 5090）：

```bash
python scripts/text2sql/check_gpu_environment.py --min-gpus 8 --json-out runs/text2sql/environment.json
```

---

## 数据与模型（本地准备，不入库）

本仓库 **不提交** 大数据与训练权重（见 [`.gitignore`](.gitignore)）：

- `data/skysql/`：SkySQL 与 SQLite 库 → `scripts/data/download_skysql.sh` 与 `prepare_skysql_*.py`
- `datasets/`：上游 OPD 数学 parquet（若做数学实验需自行下载）
- `runs/`：checkpoint、rollout、日志

派生 Text-to-SQL 训练集：

```bash
python scripts/data/prepare_skysql_direct.py    # direct_v1
python scripts/data/prepare_skysql_agent.py     # agent_v1
```

OPD 启动前检查 Student / Teacher tokenizer 与长度：

```bash
python scripts/text2sql/check_model_compatibility.py \
  --student /path/to/student --teacher /path/to/teacher \
  --data data/skysql/direct_v1/train.parquet
```

---

## 快速开始

**1. Dry-run（只写 `resolved.yaml` / `command.json`）**

```bash
python experiments/text2sql/launch.py --method gold_sft --budget smoke
python experiments/text2sql/launch.py --method opd --budget smoke
python experiments/text2sql/launch.py --method ropd --budget smoke
python experiments/text2sql/launch.py --method grpo_exec --budget smoke
```

**2. Smoke（2 step，验证四条链路）**

```bash
python experiments/text2sql/launch.py --method grpo_exec --budget smoke --run \
  model.student.path=/models/Qwen/Qwen2.5-Coder-7B-Instruct model.student.source=local
```

**3. 主预算**

```bash
python experiments/text2sql/launch.py --method opd --budget main --run \
  model.student.path=/models/... model.student.source=local \
  model.teacher.path=/models/... model.teacher.source=local
```

**4. 离线评测（greedy Safe-EX）**

```bash
python experiments/text2sql/evaluate.py run \
  --protocol direct_v1 --model <HF-checkpoint> --splits dev --output-dir runs/text2sql/eval
```

ROPD 环境变量模板： [`.env.ropd.example`](.env.ropd.example)（复制为 `.env.ropd`，勿提交）。

---

## 实验记录

每次 smoke / main 训练结束或中断后，在 [`experiments/text2sql/records/`](experiments/text2sql/records/) 写 Markdown 报告并更新 [`INDEX.md`](experiments/text2sql/records/INDEX.md)。规范见 [`AGENTS.md`](AGENTS.md)。

---

## 推荐 GitHub 仓库名

当前远程若仍叫 `OPD`，容易与 [thunlp/OPD](https://github.com/thunlp/OPD) 混淆。可按侧重点改名，例如：

| 名称 | 侧重 |
|------|------|
| `opd-ropd-text2sql-posttrain` | 方法 + 任务，最直观 |
| `text2sql-agent-posttrain` | 强调 Agent 多轮 RL |
| `skysql-posttrain-lab` | 强调数据集 |

**GitHub 网页**：Settings → General → Repository name → Rename。  
**本地**：

```bash
git remote set-url origin https://github.com/<你的用户名>/<新仓库名>.git
```

---

## 上游与许可

- 本工程在 [THUNLP OPD](https://github.com/thunlp/OPD) 与 [verl](https://github.com/verl-project/verl) 之上扩展 Text-to-SQL / Agent / ROPD 实验；数学 OPD 原论文与脚本说明见上游仓库。
- `algo/` 中 ROPD 相关代码保留 [`algo/ROPD_LICENSE`](algo/ROPD_LICENSE)（Apache-2.0）。

---

## 文档索引

| 文档 | 内容 |
|------|------|
| [`experiments/text2sql/README.md`](experiments/text2sql/README.md) | 数据划分、budget、reward、评测与对比 |
| [`POST_TRAINING_METHODS_GUIDE_ZH.md`](POST_TRAINING_METHODS_GUIDE_ZH.md) | SFT / GRPO / OPD / ROPD 技术说明 |
| [`AGENTS.md`](AGENTS.md) | 实验报告与目录约定 |
