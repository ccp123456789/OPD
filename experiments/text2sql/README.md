# OPD Text-to-SQL 实验

本目录在 OPD 仓库内提供一套可复现的 Text-to-SQL 后训练实验。相同的在线训练方法可以选择两种协议：

- `direct_v1`：原有单轮生成，保持默认和历史结果兼容；
- `agent_v1`：真实在线多轮，Student 可反复执行 SQL、读取数据库 observation、修正查询并提交最终 solution。

| 方法 | 初始化 | 训练信号 | Teacher |
|---|---|---|---|
| `gold_sft` | Qwen2.5-Coder-7B-Instruct | Gold SQL assistant loss | 无 |
| `opd` | 同一 Student | Top-16 token-level OPD；支持单轮/多轮 | OmniSQL-7B |
| `ropd` | 同一 Student | Rubric reward + GRPO；支持单轮/多轮 | 文本/API 或本地 vLLM judge |
| `grpo_exec` | 同一 Student | 安全 SQLite execution reward；支持单轮/多轮 | 无 |

`Base` 和 `Teacher` 只做评测，不产生额外训练任务。`gold_sft` 是离线
teacher-forcing；当前数据没有专家 action/observation 多轮轨迹，因此 SFT 暂不支持
`agent_v1`，启动器只对 GRPO、OPD 和 ROPD 开放该协议。

## 1. 目录

```text
experiments/text2sql/
├── agent/                   # SkySQL 文本标签多轮 AgentLoop + 单元测试
├── configs/                 # protocol/model/method/budget/hardware 配置
├── backends/                # verl SFT 和 PPO argv 构造器
├── records/                 # 训练结束后的实验报告（集中存放，见 INDEX.md）
├── templates/               # EXPERIMENT_REPORT.md 模板
├── launch.py                # 唯一训练入口，默认仅 dry-run
├── evaluate.py              # vLLM greedy 生成 + CPU execution 打分
├── compare.py               # 多方法结果一致性检查及表格导出
└── protocol.py              # direct_v1 prompt/response 契约

scripts/data/prepare_skysql_direct.py
scripts/data/prepare_skysql_agent.py
scripts/text2sql/check_model_compatibility.py
scripts/text2sql/check_gpu_environment.py
verl/verl/utils/reward_score/text2sql_execution.py
```

训练结束后按仓库根目录 [`AGENTS.md`](../../AGENTS.md) 把报告写入 `records/`（勿散落在 `runs/` 权重目录）。  
原来的 `on_policy_distillation.sh`、`grpo.sh` 和数学 reward 不会被修改或复用。

## 2. GPU 环境

先按仓库根目录 README 安装 OPD/verl 环境。RTX 5090 机器安装完成后运行：

```bash
cd <OPD-root>
python scripts/text2sql/check_gpu_environment.py \
  --min-gpus 8 \
  --required-name "RTX 5090" \
  --required-capability 12.0 \
  --json-out runs/text2sql/environment.json
```

脚本只检查 Python 包、CUDA、GPU 数量和 PyTorch 编译架构，不会下载或加载模型。

## 3. 数据

canonical SkySQL 数据由 `scripts/data/prepare_skysql.py` 生成。先派生原有单轮视图；需要多轮时，再从该可移植视图恢复 SkySQL 的工具协议 prompt：

```bash
python scripts/data/prepare_skysql_direct.py
python scripts/data/prepare_skysql_agent.py
```

默认写入：

```text
data/skysql/direct_v1/train.parquet
data/skysql/direct_v1/test.parquet
data/skysql/direct_v1/test_spider_dev.parquet
data/skysql/direct_v1/test_spider_test.parquet
data/skysql/direct_v1/test_spider_dk.parquet
data/skysql/direct_v1/test_spider_realistic.parquet
data/skysql/direct_v1/test_spider_syn.parquet
data/skysql/direct_v1/manifest.json
data/skysql/agent_v1/train.parquet
data/skysql/agent_v1/test_spider_dev.parquet
data/skysql/agent_v1/manifest.json
```

| 文件 / split | 条数 | 用途 |
|---|---:|---|
| `train.parquet` | 653 | 四种方法共享的训练输入；SFT 额外读取同一行的 Gold assistant |
| `test.parquet` | 5,258 | 下列五个 split 的聚合视图，不再重复计入总评测 |
| `test_spider_dev.parquet` | 1,034 | 调参和选择 checkpoint，不能作为最终唯一结果 |
| `test_spider_test.parquet` | 2,147 | 主测试指标 |
| `test_spider_dk.parquet` | 535 | domain-knowledge 鲁棒性 |
| `test_spider_realistic.parquet` | 508 | realistic 问法鲁棒性 |
| `test_spider_syn.parquet` | 1,034 | paraphrase/synthetic 问法鲁棒性 |

五个独立评测 split 合计正好是 5,258 条，因此不要再把聚合
`test.parquet` 与它们相加。训练内验证只读取 Spider-dev；Spider-test、DK、
Realistic 和 Syn 不进入 trainer，也不用于调参或选择 checkpoint。训练完成并用
Dev 锁定 checkpoint 后，才对这四个最终集合各运行一次独立评测。

`direct_v1` 每条 parquet 同时包含：

- `prompt`：OPD/ROPD/GRPO/推理读取的 `[system, user]`；
- `response`：严格的 `<solution>Gold SQL</solution>`；
- `messages`：`prompt + assistant(response)`，供 SFT 使用；
- `extra_info.db_path`：相对 `data/skysql/databases` 的可移植路径；
- `extra_info.source_db_path`：原 canonical 路径，仅供审计。

因此把项目从本机复制到 GPU 机器后，只要 `data/skysql/databases` 目录结构不变，无需手工重写绝对路径。派生脚本是确定性的，重复运行会产生相同 SHA256。

`agent_v1` 保留相同 Gold、数据库路径和 sample ID，但把 `prompt` 恢复成 SkySQL 原始工具说明，并加入 `agent_name=skysql_agent`。数据中只保存初始 `system + user`；训练时的 action/observation 由异步 rollout 在线产生，不是伪造的静态多轮文本。

一条实际轨迹为：

```text
Student <think>…</think><sql>查询 1</sql>      response_mask=1
数据库  <observation>结果/错误</observation>  response_mask=0
Student <think>…</think><sql>查询 2</sql>      response_mask=1
数据库  <observation>结果/错误</observation>  response_mask=0
Student <solution>最终 SQL</solution>          response_mask=1
```

Observation 保留在 `input_ids/attention_mask` 中，后续 Student 和 OPD Teacher 都能看见；但它的 `response_mask=0`，不进入 policy loss、KL reward 或参数更新。

## 4. 模型预检

主配置：

```text
Student: Qwen/Qwen2.5-Coder-7B-Instruct
Teacher: seeklhy/OmniSQL-7B
```

OPD 开始前必须逐 token 检查 vocabulary、token ID、special tokens、chat template，并使用真实 tokenizer 审计数据长度：

```bash
python scripts/text2sql/check_model_compatibility.py \
  --student /models/Qwen/Qwen2.5-Coder-7B-Instruct \
  --teacher /models/OmniSQL-7B \
  --local-files-only \
  --data data/skysql/direct_v1/train.parquet \
  --data data/skysql/direct_v1/test_spider_dev.parquet \
  --max-prompt-tokens 8192 \
  --max-response-tokens 1024 \
  --max-total-tokens 9216 \
  --report runs/text2sql/model_compatibility.json
```

任何 token-ID 或长度不一致都会返回非零退出码。该脚本加载 tokenizer/config，不加载模型权重。

如果审计发现少量 Gold SQL 超过 1024 token，应统一提高 `sequence.max_response_length` 和 `sequence.max_model_length`，不能截断。

## 5. 先 dry-run

`launch.py` 默认只校验、解析配置并记录最终命令，不执行训练，也不会下载模型：

```bash
python experiments/text2sql/launch.py --method gold_sft --budget smoke
python experiments/text2sql/launch.py --method opd --budget smoke
python experiments/text2sql/launch.py --method ropd --budget smoke
python experiments/text2sql/launch.py --method grpo_exec --budget smoke

# 多轮协议（同一入口，只增加 --protocol agent_v1）
python experiments/text2sql/launch.py --protocol agent_v1 --method grpo_exec --budget smoke
python experiments/text2sql/launch.py --protocol agent_v1 --method opd --budget smoke \
  --model qwen25coder3b_qwen25coder7b
python experiments/text2sql/launch.py --protocol agent_v1 --method ropd --budget smoke \
  --model qwen25coder3b
```

使用 GPU 机器上的本地模型：

```bash
python experiments/text2sql/launch.py \
  --method opd \
  --budget smoke \
  model.student.path=/models/Qwen/Qwen2.5-Coder-7B-Instruct \
  model.student.source=local \
  model.teacher.path=/models/OmniSQL-7B \
  model.teacher.source=local
```

每次 dry-run 会生成：

```text
runs/text2sql/<protocol>/<model>/<method>/<budget>/<run-id>/
├── resolved.yaml
├── command.json
└── git.json
```

目录名由 resolved config hash 和 seed 决定，不依赖时间戳。

## 6. 2-step smoke

确认四条路径都能训练、保存 HF checkpoint 并被 vLLM 加载：

```bash
python experiments/text2sql/launch.py --method gold_sft --budget smoke --run \
  model.student.path=/models/Qwen/Qwen2.5-Coder-7B-Instruct model.student.source=local

python experiments/text2sql/launch.py --method opd --budget smoke --run \
  model.student.path=/models/Qwen/Qwen2.5-Coder-7B-Instruct model.student.source=local \
  model.teacher.path=/models/OmniSQL-7B model.teacher.source=local

python experiments/text2sql/launch.py --method ropd --budget smoke --run \
  model.student.path=/models/Qwen/Qwen2.5-Coder-7B-Instruct model.student.source=local

python experiments/text2sql/launch.py --method grpo_exec --budget smoke --run \
  model.student.path=/models/Qwen/Qwen2.5-Coder-7B-Instruct model.student.source=local
```

Smoke 配置只读取 8 条 train、8 条 dev，batch 4、rollout `n=2`、训练 2 step。

多轮 2-step smoke（数据只需准备一次）：

```bash
python scripts/data/prepare_skysql_agent.py

python experiments/text2sql/launch.py \
  --protocol agent_v1 --method grpo_exec --budget smoke \
  --model qwen25coder3b --run

python experiments/text2sql/launch.py \
  --protocol agent_v1 --method opd --budget smoke \
  --model qwen25coder3b_qwen25coder7b --run
```

每条轨迹最多执行 5 次 SQL，再生成 1 次最终答案；`rollout.n` 仍表示每个 prompt 的独立轨迹数，不表示轮数。

当前容器的验收结果（2 step、每步 8 条 rollout）：

| 方法 | 多轮证据 | 参数更新 | 第 2 步耗时（不含 checkpoint） |
|---|---|---|---:|
| GRPO | `num_turns max=10`，最多 5 次 SQL/observation | `grad_norm=0.8438` | 10.30 s |
| OPD Top-16 | `num_turns max=12`，Teacher advantage `[2,4096,16]` | `grad_norm=0.1241` | 19.90 s |

OPD 日志必须同时出现 `First forward, get student top k ids and log probs`、
`top_k: 16` 和 `Now we are using rm_scores!`。缺少这些标记说明 Teacher
蒸馏链路被绕过，不能把该运行当作 OPD。

HF checkpoint 位置：

- SFT：`checkpoints/global_step_N/huggingface/`；
- OPD/ROPD/GRPO：`checkpoints/global_step_N/actor/huggingface/`。

## 7. 主训练

Smoke 通过后把 budget 切换为 `main`：

```bash
python experiments/text2sql/launch.py --method gold_sft --budget main --run \
  model.student.path=/models/Qwen/Qwen2.5-Coder-7B-Instruct model.student.source=local

python experiments/text2sql/launch.py --method opd --budget main --run \
  model.student.path=/models/Qwen/Qwen2.5-Coder-7B-Instruct model.student.source=local \
  model.teacher.path=/models/OmniSQL-7B model.teacher.source=local

python experiments/text2sql/launch.py --method ropd --budget main --run \
  model.student.path=/models/Qwen/Qwen2.5-Coder-7B-Instruct model.student.source=local

python experiments/text2sql/launch.py --method grpo_exec --budget main --run \
  model.student.path=/models/Qwen/Qwen2.5-Coder-7B-Instruct model.student.source=local
```

主预算固定为：

```text
seed=42
global prompt batch=32
100 optimizer steps
save every 20 steps
OPD/ROPD/GRPO rollout n=4
Gold-SFT=8 GPUs
GRPO Student actor=8 GPUs
OPD Student actor=4 GPUs + 独立 Teacher=4 GPUs
ROPD Student actor=4 GPUs + 独立本地 judge 4 GPUs（远端 API 模式保持同一资源记账）
BF16 + gradient checkpointing + CPU offload
vLLM TP=2
enable_prefix_caching=false
```

多轮主训练只需把 smoke 命令中的 budget 改成 `main`。例如：

```bash
python experiments/text2sql/launch.py \
  --protocol agent_v1 --method grpo_exec --budget main \
  --model qwen25coder3b --run

python experiments/text2sql/launch.py \
  --protocol agent_v1 --method opd --budget main \
  --model qwen25coder3b_qwen25coder7b --run

# ROPD + DashScope API；密钥只通过环境变量注入，不写入配置或脚本
export DASHSCOPE_API_KEY='<your-key>'
python experiments/text2sql/launch.py \
  --protocol agent_v1 --method ropd --budget main \
  --model qwen25coder3b --run \
  ropd.judge_profile=dashscope \
  ropd.teacher_model=qwen-plus \
  ropd.rubricator_model=qwen-plus \
  ropd.verifier_model=qwen-plus
```

四种方法都从同一个原始 Student 启动，不从 SFT checkpoint 串联。SFT 使用 `1e-5`，当前 OPD 使用 `3e-6`，ROPD/GRPO 使用 `1e-6`，这是方法适配参数；最终同时报告 GPU-hours、judge 调用量和生成 token 数。

常用覆盖示例：

```bash
# 换 OPD Teacher，不复制脚本
python experiments/text2sql/launch.py --method opd --budget main \
  model.teacher.path=/models/another-compatible-teacher \
  model.teacher.source=local

# 临时降低 batch
python experiments/text2sql/launch.py --method grpo_exec --budget smoke \
  training.global_batch_size=8 training.ppo_mini_batch_size=8
```

未知配置键会直接报错，避免拼写错误被静默忽略。

### 7.1 训练内验证与测试隔离

`direct_v1` 和 `agent_v1` 使用同一套数据隔离原则：trainer 在训练前先做
step 0 验证，之后按 budget 周期性验证；验证数据始终只有 Spider-dev。

| budget | 验证频率 | 每次 Dev 样本数 |
|---|---:|---:|
| `smoke` | 每 1 step | 最多 8 条 |
| `main` | 每 20 step | 完整 Dev |
| `main200` | 每 20 step | 完整 Dev |
| `main500` | 每 50 step | 完整 Dev |

GRPO、OPD 和 ROPD 的训练内验证都使用相同的安全 SQL execution reward，因而
指标可以横向比较。验证不会调用 OPD Teacher，也不会调用 ROPD 的 Teacher、
Rubricator 或 Verifier API；这些组件只参与各自的训练 reward。Spider-test、DK、
Realistic 和 Syn 仅供训练完成后的独立评测，不能写入 trainer 的 `val_files`。

## 8. Reward 定义

ROPD 使用从 `ROPD_official` 原样集成的 teacher → rubricator → verifier
流程，并以 rubric 归一化分数做 GRPO。默认 profile 是
`openai_default`；使用本地 vLLM 时先在 GPU 4-7 启动 judge：

```bash
ROPD_JUDGE_CUDA_VISIBLE_DEVICES=4,5,6,7 \
ROPD_JUDGE_TENSOR_PARALLEL_SIZE=4 \
ROPD_JUDGE_ENFORCE_EAGER=true \
ROPD_JUDGE_MODEL_PATH=/models/Qwen/Qwen3-30B-A3B-Instruct-2507 \
bash training/launch_ropd_judge_vllm.sh

export ROPD_VLLM_BASE_URL=http://127.0.0.1:18080/v1
export ROPD_VLLM_API_KEY=EMPTY
python experiments/text2sql/launch.py --method ropd --budget smoke \
  ropd.judge_profile=local_vllm \
  ropd.teacher_model=Qwen3-30B-A3B-Instruct-2507 \
  ropd.rubricator_model=Qwen3-30B-A3B-Instruct-2507 \
  ropd.verifier_model=Qwen3-30B-A3B-Instruct-2507
```

训练 reward 来自 ROPD rubric，不混入 SQL execution reward；validation
仍使用同一 Safe-EX scorer 记录任务指标，保证与其余方法可比。若使用
`offline_index`，必须设置 `ropd.teacher_index_path`，且 parquet 中每行
`extra_info.index` 必须稳定且唯一。

当前 `opd-text2sql` 容器的 RTX 5090 ×8 环境应保留
`ROPD_JUDGE_ENFORCE_EAGER=true`：非 eager 的 TP=4 judge 在首次
`torch.compile` 后可能卡在共享内存同步；eager 模式已通过 2-step
端到端 smoke。

使用阿里云百炼 `qwen-plus` 承担 Teacher、Rubricator、Verifier 时，
API Key 只写入已被 Git 忽略的 `.env.ropd`：

```bash
# .env.ropd
DASHSCOPE_API_KEY="sk-..."

# 默认只生成配置，不启动训练
scripts/text2sql/run_ropd_dashscope.sh smoke

# 运行 2-step smoke；Student 固定使用物理 GPU 0,1,2,4
scripts/text2sql/run_ropd_dashscope.sh smoke --run

# smoke 验证后再运行 100-step main
scripts/text2sql/run_ropd_dashscope.sh main --run
```

脚本使用北京地域 OpenAI-compatible Chat Completions 地址
`https://dashscope.aliyuncs.com/compatible-mode/v1`，三个 Judge 角色
均为 `qwen-plus`。Student、batch、rollout 和并发配置与本地 Judge
实验保持同一口径；API Key 不会写入 `resolved.yaml` 或
`command.json`。

GRPO 使用 `verl/verl/utils/reward_score/text2sql_execution.py`：

- 严格提取一个 `<solution>...</solution>`；
- 只允许一条只读 `SELECT/WITH`；
- SQLite `mode=ro&immutable=1`；
- authorizer 禁止写入、DDL、ATTACH、PRAGMA 等操作；
- progress handler 执行 5 秒超时；
- Gold 有顶层 `ORDER BY` 时保留行顺序；
- 无顶层 `ORDER BY` 时使用 multiset，保留重复行和列顺序；
- 路径必须位于配置的 `database_root`；
- 错误 SQL 只返回 0，不中止 batch。

在 `agent_v1` 中，reward 只抽取整条轨迹末尾唯一的 `<solution>` 并执行评分；之前用于探索的 `<sql>` 和 `<observation>` 不会被误当成最终答案。训练日志同时记录工具调用数、observation 数和真正使用多轮的比例。

训练集中 290/653 条 Gold SQL 当前执行为空。训练默认 `empty_gold_policy=exact`：这些样本只有在去掉首尾空白及末尾分号后的 SQL 与 Gold 完全一致时才得分，禁止把任意 `empty==empty` 判为正确，同时不把这 290 条样本直接丢出 GRPO 的奖励空间。

OPD 使用纯 Teacher token reward：`token_reward_direct + top-k=16 + only_stu + student_p`。多轮时 Teacher 不自行调用数据库，而是对 Student 已完成的整条真实轨迹做一次 prefill：action token 计算 Top-16 蒸馏 reward，observation token 只提供上下文且由 `response_mask` 排除。

## 9. 离线评测

内置训练验证不作为最终指标。对每个 checkpoint 使用 greedy、`n=1`、temperature 0 的同一个 evaluator。

评测命令必须显式指定训练协议。先以 `direct_v1` 为例评测 Dev：

```bash
python experiments/text2sql/evaluate.py run \
  --protocol direct_v1 \
  --model <HF-checkpoint> \
  --run-name opd-step-20 \
  --splits dev \
  --tensor-parallel-size 4 \
  --output-dir runs/text2sql/eval
```

对 step 20/40/60/80/100 重复执行后选择 Dev Safe-EX 最佳 checkpoint：

```bash
python experiments/text2sql/evaluate.py select-best \
  --evaluations-dir runs/text2sql/eval \
  --protocol direct_v1 \
  --split dev \
  --metric safe_ex
```

锁定 checkpoint 后一次性跑最终集合：

```bash
python experiments/text2sql/evaluate.py run \
  --protocol direct_v1 \
  --model <selected-HF-checkpoint> \
  --run-name opd-selected \
  --splits test,dk,realistic,syn \
  --tensor-parallel-size 4 \
  --output-dir runs/text2sql/final
```

`agent_v1` 不是把多轮 checkpoint 当作单轮模型直接生成。Evaluator 会执行真实闭环：
Student 生成 `<sql>`，只读 SQLite 执行器返回 `<observation>`，Student 读取结果后
继续修正，最后提交 `<solution>`。先用最多 8 条 Dev 做小样本连通性检查：

```bash
python experiments/text2sql/evaluate.py run \
  --protocol agent_v1 \
  --model <HF-checkpoint> \
  --run-name agent-dev-smoke \
  --splits dev \
  --max-samples 8 \
  --tensor-parallel-size 4 \
  --output-dir runs/text2sql/eval
```

小样本检查通过后，去掉 `--max-samples 8`（默认 `-1`）运行完整 Dev；选定
checkpoint 后，再以相同 `agent_v1` 协议独立评测 test、DK、Realistic 和 Syn。

生成支持 JSONL 断点续跑。也可以分开执行：

```bash
python experiments/text2sql/evaluate.py generate --protocol direct_v1 ...
python experiments/text2sql/evaluate.py score \
  --protocol direct_v1 \
  --predictions-dir <predictions-dir> \
  --output-dir <scores-dir> \
  --splits dev
```

评测多轮模型时，上述两个命令都改为显式的 `--protocol agent_v1`。

输出同时包含：

- `safe_ex`：空 Gold 仅在规范化 SQL 精确一致时计正确；
- `raw_ex`：传统结果执行比较，允许 empty==empty，仅供兼容报告；
- `nonempty_ex`；
- format rate、SQL valid rate、错误类型和逐样本明细。

## 10. 汇总对比

Base、SFT、OPD、ROPD、GRPO 和 Teacher 全部使用同样的最终 split 后：

```bash
python experiments/text2sql/compare.py \
  --run Base=runs/text2sql/final/base/scores/summary.json \
  --run Gold-SFT=runs/text2sql/final/sft/scores/summary.json \
  --run OPD=runs/text2sql/final/opd/scores/summary.json \
  --run ROPD=runs/text2sql/final/ropd/scores/summary.json \
  --run GRPO=runs/text2sql/final/grpo/scores/summary.json \
  --run Teacher=runs/text2sql/final/teacher/scores/summary.json \
  --output-dir runs/text2sql/comparison
```

脚本会先检查每种方法的数据 SHA256、样本数和 empty policy 是否完全一致，再生成：

```text
comparison.json
comparison.csv
comparison.md
```

## 11. 扩展

- 换 Teacher：只覆盖 `model.teacher.*`；
- 新增 sampled-token OPD：增加一个 method YAML，把 `log_prob_top_k` 设为 0；
- 新增三 seed：重复 `--seed 42/43/44`；
- 新增 `SFT→OPD`：把 OPD 的 `model.student.path` 指向选定 SFT HF checkpoint；
- 调整最大工具次数：覆盖 `agent.max_tool_calls`，默认 5；
- 调整多轮总轨迹长度：同步覆盖 `sequence.max_response_length`、`max_model_length` 和 `max_tokens_per_gpu`，不能只改其中一个。

不要在第一组基础对比中混用这些扩展。
