# GRPO RL、OPD、SFT 与 ROPD：四种大模型后训练方法技术指南

> 适用范围：大语言模型后训练，重点结合本仓库的 Text-to-SQL 实现。  
> 最后更新：2026-07-27  
> 说明：本文区分“论文中的通用方法”“本仓库的工程实现”和“本机历史实测”，三者不能混为一谈。

## 0. 一页结论

四种方法最核心的区别，不在于是否都“更新 Student”，而在于：

1. **Student 学习的数据来自谁；**
2. **反馈是一条固定答案、一个序列分数、逐 token 分布，还是语义 rubric；**
3. **Teacher 是否需要参与在线训练，以及它需要提供文本还是 logits。**

| 方法 | 轨迹/答案来源 | 反馈粒度 | 在线 Teacher 需求 | 本仓库中的训练骨架 |
|---|---|---|---|---|
| **SFT** | 固定数据集，off-policy | 逐 token 硬标签，dense | 不需要；数据可提前由人或 Teacher 生成 | FSDP SFT |
| **GRPO RL** | Student 自己 rollout，on-policy | 通常每条 response 一个标量，sparse | 不需要 Teacher；需要 reward/verifier | GRPO |
| **OPD** | Student 自己 rollout，on-policy | Teacher 逐 token 概率，dense | 需要白盒 Teacher logits | PPO/GRPO 式 actor loop + `token_reward_direct` |
| **ROPD** | Student 自己 rollout，on-policy | prompt-specific rubric 分数，sequence/group level | 只需要 Teacher 文本；可走 API | **GRPO + ROPD rubric reward** |

```mermaid
flowchart LR
    B[Base / Instruct Student] --> SFT
    B --> GRPO
    B --> OPD
    B --> ROPD

    subgraph SFT[SFT：固定示范数据]
      D1[(prompt, reference)] --> CE[Token Cross-Entropy]
      CE --> U1[更新 Student]
    end

    subgraph GRPO[GRPO RL：可验证奖励]
      R1[Student rollout × G] --> V1[执行器 / Reward]
      V1 --> A1[组内相对 Advantage]
      A1 --> U2[Clipped Policy Update]
    end

    subgraph OPD[OPD：白盒逐 token 蒸馏]
      R2[Student rollout] --> T1[Teacher 在 Student prefix 上做 forward]
      T1 --> K1[Top-k / Full-vocab KL]
      K1 --> U3[Token-level Policy Update]
    end

    subgraph ROPD[ROPD：黑盒 rubric 蒸馏]
      R3[Student rollout × G] --> T2[Teacher 文本答案]
      T2 --> RB[Rubricator 生成评分标准]
      RB --> VF[Verifier 批量评分]
      VF --> A2[GRPO Advantage]
      A2 --> U4[Clipped Policy Update]
    end
```

从“采样来源 × 反馈密度”的角度，可以把它们放进同一张图：

| | **稠密反馈** | **较稀疏/聚合反馈** |
|---|---|---|
| **Off-policy** | SFT：固定答案逐 token 监督 | 典型偏好学习/序列打分方法，本文不展开 |
| **On-policy** | OPD：Student 轨迹上的 Teacher token 分布 | GRPO：序列 reward；ROPD：rubric reward |

ROPD 的 rubric 比单个“答对/答错”标量信息更丰富，但它仍不是传统 OPD 那种逐 token logits。当前实现中，ROPD 的策略优化器就是 GRPO，因此“ROPD vs GRPO”主要是**奖励构造方式**的比较，而不是两个完全无关的优化器。

---

## 1. 统一问题定义

设：

- \(x\sim\mathcal D\)：训练 prompt；
- \(\pi_\theta\)：待训练 Student；
- \(\pi_T\)：冻结 Teacher；
- \(y=(y_1,\ldots,y_T)\)：一条 response；
- \(s_t=(x,y_{<t})\)：生成第 \(t\) 个 token 时的状态；
- \(G\)：每个 prompt 的 rollout 数，本仓库主实验通常为 4。

四种方法都在调整 \(\theta\)，但监督信号不同：

```text
SFT      ：告诉 Student “标准答案的下一个 token 是什么”
GRPO RL  ：告诉 Student “你自己生成的整条答案得了多少分”
OPD      ：告诉 Student “在你走到的每个 prefix 上，Teacher 的 token 分布是什么”
ROPD     ：告诉 Student “针对这道题生成哪些语义标准，你的答案满足了多少”
```

### 1.1 On-policy 与 off-policy

- **Off-policy 数据**：response 来自固定数据、人类或 Teacher，而不是当前 Student。
- **On-policy 数据**：response 由当前或近邻版本的 Student 自己生成。

SFT 训练时看到的是参考答案 prefix，推理时看到的是 Student 自己的 prefix，因此存在状态分布偏移。GKD/OPD 研究的核心动机之一，就是让 Teacher 在 Student 真正访问到的状态上提供监督。Agarwal 等人的 GKD 论文系统化提出了用 Student 自生成序列进行自回归模型蒸馏，并允许选择不同的 Student/Teacher 分布散度。

### 1.2 Dense 与 sparse 不是绝对二分

- SFT 的每个目标 token 都有标签，是典型 dense supervision。
- 经典 RLVR 常在 response 末尾得到一个正确性标量，是典型 sparse reward。
- OPD 在每个 token 状态比较分布，是 token-dense。
- ROPD 为每条 response 输出多个 rubric criterion 的满足情况，语义上比 0/1 丰富，但通常仍汇总成序列分数再进入 GRPO。

---

## 2. SFT：用固定示范做最大似然学习

### 2.1 训练流程

给定固定示范 \((x,y^\*)\)，使用 teacher forcing：

\[
\mathcal L_{\text{SFT}}(\theta)
=-\sum_{t=1}^{T}m_t
\log \pi_\theta(y_t^\*\mid x,y_{<t}^\*)
\]

其中 \(m_t\) 是 loss mask。对聊天数据通常只计算 assistant response，忽略 system/user token。

```mermaid
sequenceDiagram
    participant D as 固定数据集
    participant S as Student
    participant O as Optimizer
    D->>S: prompt + reference response
    Note over S: teacher forcing<br/>所有位置可并行计算 loss
    S->>O: assistant-token cross entropy
    O->>S: 更新参数
```

### 2.2 优点

- 实现最简单、训练稳定；
- 不需要在线 rollout、reward 或在线 Teacher；
- 一次前向可并行覆盖整条 reference；
- 很适合格式学习、领域冷启动、工具协议和基础能力注入；
- 可以用人工 gold 数据，也可以先让 Teacher 离线生成并做过滤。

### 2.3 局限

- 训练 prefix 来自 reference，推理 prefix 来自 Student，存在 exposure bias；
- 数据只覆盖 Teacher/标注者展示过的轨迹；
- 容易同时模仿 Teacher 的风格、冗余和错误；
- 高质量示范数据的制作与筛选可能比训练本身更贵；
- 不能直接利用 SQL 执行器等环境反馈去改正 Student 自己的新错误。

### 2.4 本仓库实现

配置：

```text
experiments/text2sql/configs/method/gold_sft.yaml
experiments/text2sql/backends/sft.py
```

关键参数：

```yaml
method:
  backend: verl_sft
  learning_rate: 1.0e-5
  scheduler: cosine
  assistant_only_loss: true

hardware:
  sft:
    gpus_per_node: 8
    strategy: fsdp
    cpu_offload: true
    offload_params: true
```

截至本文撰写时，`runs/text2sql/` 下没有 gold SFT 正式训练日志，因此本文不编造 SFT 的每步速度和显存实测值。

---

## 3. GRPO RL：Student 自己探索，用组内相对奖励更新

### 3.1 训练流程

对每个 prompt 采样 \(G\) 条回答：

\[
y_i\sim\pi_{\theta_{\text{old}}}(\cdot\mid x),\quad i=1,\ldots,G
\]

获得奖励 \(r_i\) 后，常见组内标准化 advantage 为：

\[
\hat A_i=
\frac{r_i-\operatorname{mean}(r_1,\ldots,r_G)}
{\operatorname{std}(r_1,\ldots,r_G)+\epsilon}
\]

再使用 PPO 风格的 clipped surrogate 更新策略：

\[
\mathcal L_{\text{GRPO}}
=-\mathbb E_{i,t}
\left[
\min\left(
\rho_{i,t}\hat A_i,\,
\operatorname{clip}(\rho_{i,t},1-\varepsilon,1+\varepsilon)\hat A_i
\right)
\right]
\]

\[
\rho_{i,t}
=\frac{\pi_\theta(y_{i,t}\mid s_{i,t})}
{\pi_{\theta_{\text{old}}}(y_{i,t}\mid s_{i,t})}
\]

DeepSeekMath 将 GRPO 描述为 PPO 的一种变体：使用同一 prompt 下的一组回答构造相对基线，从而避免单独训练与策略模型同规模的 critic/value model。

### 3.2 Text-to-SQL 中的 reward

本仓库 `grpo_exec` 使用安全 SQLite 执行结果：

```text
Student SQL
   │
   ├─ 格式检查：是否存在 <solution>...</solution>
   ├─ 超时限制
   ├─ 在目标数据库执行
   └─ 与 gold execution result 比较
             ↓
          scalar reward
```

它的优点是 reward 客观、便宜、与最终任务一致；缺点是长 response 最终只得到少量标量，难以定位具体哪个 token 或推理步骤导致错误。

### 3.3 常见失败模式

- 同一组回答全对或全错时，组内方差过小，学习信号变弱；
- reward 只检查最终答案时，credit assignment 较粗；
- 可被不完备 verifier 或格式漏洞 reward hacking；
- rollout 成本随 response 长度、\(G\) 和训练步数增长；
- on-policy 数据有效期短，异步或重放过多会带来 policy staleness。

### 3.4 本仓库实现

```text
experiments/text2sql/configs/method/grpo_exec.yaml
experiments/text2sql/backends/ppo.py
verl/trainer/main_ppo.py
```

历史主实验配置：

```yaml
Student: Qwen2.5-Coder-3B-Instruct
train_batch_size: 32
rollout.n: 4
learning_rate: 1.0e-6
lora_rank: 0
trainer.n_gpus_per_node: 8
reward: SQL execution
total_steps: 500
```

---

## 4. OPD：Student 自己走，Teacher 在每个状态给 token 分布

### 4.1 一句话定义

**OPD = on-policy Student rollout + Student 访问状态上的 Teacher token-level distillation。**

给定 Student rollout：

\[
\hat y\sim\pi_\theta(\cdot\mid x)
\]

在同一个 Student prefix 上定义：

\[
p_t(v)=\pi_\theta(v\mid x,\hat y_{<t}),\qquad
q_t(v)=\pi_T(v\mid x,\hat y_{<t})
\]

关键点是 Teacher 不需要自由生成这条 response；它对完整的 Student response 做 teacher-forced forward/prefill，即可并行得到各位置 logits。

```mermaid
sequenceDiagram
    participant S as Student
    participant T as White-box Teacher
    participant O as Optimizer
    S->>S: 自回归 rollout
    S->>S: 计算 Student token log-probs / Top-k
    S->>T: prompt + Student response
    Note over T: 一次 teacher-forced forward<br/>不做 Teacher 自回归 decode
    T-->>S: 同位置 Teacher log-probs
    S->>O: token reward ≈ -KL
    O->>S: importance-sampling / clipped update
```

### 4.2 Forward KL 与 Reverse KL

\[
D_{\mathrm{KL}}(q\|p)
=\sum_v q(v)\log\frac{q(v)}{p(v)}
\]

通常称为 forward KL，倾向覆盖 Teacher 的多个 mode。

\[
D_{\mathrm{KL}}(p\|q)
=\sum_v p(v)\log\frac{p(v)}{q(v)}
\]

通常称为 reverse KL，更偏 mode-seeking。MiniLLM 与后续 OPD 工作讨论了 reverse KL 对自回归生成蒸馏的适用性。

一个需要避免的误解是：**forward KL 并非数学上“不能用于 OPD”**。当完整分布可得时，两种方向都可以计算；但如果只使用从 Student 分布采到的 token 做 Monte Carlo 估计，那么 Student 采样与 reverse-KL 的期望分布天然一致。

### 4.3 Sampled-token、Top-k 与 Full-vocabulary

| 变体 | 每个位置比较的 token | 优点 | 代价/风险 |
|---|---:|---|---|
| Sampled-token | 1 | 显存最低，工程简单 | 估计方差较大 |
| Top-k | \(k\) | 在成本和分布信息间折中 | 需要保存、通信 Top-k logits |
| Full-vocabulary | \(|V|\) | 分布信息最完整 | \(B\times T\times V\) 显存和通信昂贵 |

当前 Text-to-SQL OPD 使用：

\[
r_t^{\text{OPD}}
\approx
-\sum_{v\in K_t}
\bar w_t(v)\left[\log p_t(v)-\log q_t(v)\right]
\]

其中 \(K_t\) 是 Student Top-16 token 集合，\(\bar w_t\) 使用 Student 概率归一化。对应配置：

```yaml
advantage_estimator: token_reward_direct
log_prob_top_k: 16
top_k_strategy: only_stu
reward_weight_mode: student_p
teacher_temperature: 1.0
rollout.calculate_log_probs: true
```

### 4.4 为什么它既像 KD 又像 RL

它像知识蒸馏：

- Teacher 冻结；
- 目标是对齐 Student/Teacher 分布；
- 信号来自 Teacher logits。

它又像 on-policy RL：

- 训练轨迹由 Student 当前策略生成；
- 使用 rollout → score → policy update 的在线循环；
- 本仓库复用 verl 的策略更新与资源池。

因此，把 OPD 简单说成“就是 SFT”或“就是普通 RL”都不准确。更合适的描述是：**在 Student on-policy 状态分布上执行 token-level policy distillation。**

### 4.5 优点与局限

优点：

- 同时具备 on-policy 状态覆盖和 token-dense 反馈；
- Teacher 不需要自回归 decode；
- 相比终局 0/1 reward，credit assignment 更细；
- 可用于专家能力合并、能力恢复和特定领域蒸馏。

局限：

- 必须访问 Teacher logits，普通文本 API 不够；
- Student/Teacher tokenizer、词表和 chat template 需要兼容；
- Top-k/full-vocab 带来显存和通信压力；
- Teacher 只在 token 分布上“更像正确答案”不保证其信号与最终 outcome 总是一致；
- Teacher/Student thinking pattern 不兼容时，KL 可能主要反映风格差异；
- 过强的局部模仿可能限制长程探索。

Rethinking OPD 的实验总结出两个重要条件：Student/Teacher 需要有兼容的思维模式，Teacher 还应提供 Student 训练分布中真正缺失的能力。论文据此提出 off-policy cold start 和 teacher-aligned prompt selection 等修复思路。Uni-OPD 则进一步从 Student 探索与 Teacher 信号可靠性两个角度提出数据平衡和 outcome-guided calibration。

### 4.6 本仓库实现

```text
experiments/text2sql/configs/method/opd.yaml
experiments/text2sql/backends/ppo.py
```

历史主实验：

```yaml
Student: Qwen2.5-Coder-3B-Instruct
Teacher: Qwen2.5-Coder-7B-Instruct 或 SkyRL-SQL-7B
Student: LoRA rank 32 / alpha 32
Student GPUs: 4
Teacher GPUs: 4
learning_rate: 3.0e-6
rollout.n: 4
```

历史上全参数 OPD 曾在 `compute_log_prob`/`update_actor` OOM，因此切换到 LoRA 32。

---

## 5. ROPD：用 prompt-specific rubric 替代 Teacher logits

### 5.1 动机

传统 OPD 的限制是白盒依赖：必须读取 Teacher logits，且常要求 tokenizer 对齐。ROPD 论文提出用结构化语义 rubric 代替 token 分布，只访问 Teacher 文本。

对每个 prompt，ROPD 收集：

\[
\mathcal Y_x^T=\{\text{Teacher answers}\},\qquad
\mathcal Y_x^S=\{\text{Student rollouts}\}
\]

Rubricator 从 Teacher/Student 对比中生成：

\[
\mathcal C_x=\{(c_k,w_k)\}_{k=1}^{K}
\]

Verifier 判断第 \(i\) 条回答是否满足 criterion \(k\)：

\[
v_{i,k}\in\{0,1\}
\]

最终归一化分数：

\[
s_i=
\frac{\sum_{k=1}^{K}w_kv_{i,k}}
{\sum_{k=1}^{K}w_k+\epsilon}
\]

再把 \(s_i\) 作为 GRPO 的 reward。

### 5.2 完整调用链

```mermaid
sequenceDiagram
    participant D as Prompt Batch
    participant S as Student
    participant T as Teacher
    participant R as Rubricator
    participant V as Verifier
    participant G as GRPO

    D->>S: 每个 prompt
    S-->>R: G 条 on-policy rollouts
    D->>T: prompt
    T-->>R: 1~N 条参考答案文本
    R->>R: 对比 Teacher / Student<br/>生成 prompt-specific rubric
    R->>V: rubric + 打乱后的 Teacher/Student answers
    V-->>G: 每条 answer 的 criterion scores
    G->>S: 组内 advantage + clipped update
```

Teacher、Rubricator、Verifier 是三个**逻辑角色**，可以：

- 使用三个不同模型；
- 使用同一个模型但不同 prompt；
- 使用 OpenAI-compatible API；
- Teacher 使用离线索引，Rubricator/Verifier 在线调用。

### 5.3 ROPD 与 OPD 的关键差异

| 维度 | OPD | ROPD |
|---|---|---|
| Teacher 接口 | logits/log-probs | 文本 |
| Teacher 是否生成文本 | 通常不 decode，只 forward Student 轨迹 | 需要生成参考答案，或读取离线答案 |
| 反馈粒度 | token-level | criterion/response-level |
| tokenizer 对齐 | 通常需要 | 不需要 |
| 可用闭源 API | 很难 | 可以 |
| 主要风险 | 显存、词表兼容、局部模仿 | API 延迟、judge 偏差、结构化输出失败 |
| 当前策略优化 | `token_reward_direct` | GRPO |

### 5.4 为什么当前 ROPD 很慢

当前配置每步：

```text
32 个 prompt
×（Teacher 4 次 + Rubricator 1 次 + Verifier 1 次）
= 192 次 Qwen3-30B 生成调用
```

并发只有 4。与 OPD Teacher 的“一次并行 forward”不同，ROPD 的三个角色会产生自回归文本或结构化 JSON，因此当前本地 Judge 方案的主要成本是生成延迟，而不是 Student 更新。

ROPD 论文报告了最多 10× sample-efficiency gain；这是论文特定任务、模型和预算下的结果，不代表本仓库当前 Text-to-SQL 配置会自动获得相同墙钟加速。**样本效率与每步墙钟时间是两个不同指标。**

### 5.5 优点与局限

优点：

- 黑盒 Teacher 兼容；
- 可跨模型家族、跨 tokenizer；
- rubric 可读、可审计，比单一 scalar reward 更可解释；
- 可以复用强 API 模型；
- Teacher 答案可离线缓存。

局限：

- 每个 prompt 需要多阶段 LLM 调用；
- Rubricator 或 Verifier 的偏差会直接进入训练；
- rubric 可能遗漏关键标准，或被 Student 表面模式利用；
- 结构化 JSON 的解析、重试、超时和限流会影响稳定性；
- 本地 Judge 与 Student 分卡时，Student 在 reward 阶段可能长时间空闲；
- 使用同一个模型承担三个角色会共享其系统性偏差。

### 5.6 本仓库实现

```text
experiments/text2sql/configs/method/ropd.yaml
algo/ropd/
algo/ropd/reward_manager.py
algo/ropd/client.py
```

当前主实验：

```yaml
Student: Qwen2.5-Coder-3B-Instruct
Teacher/Rubricator/Verifier: Qwen3-30B-A3B-Instruct-2507
Student GPUs: 0,1,2,4
Judge GPUs: 3,5,6,7
teacher_answer_count: 4
max_concurrency: 4
learning_rate: 1.0e-6
lora_rank: 0
rollout.n: 4
total_steps: 100
```

---

## 6. 四种方法的训练信号与成本全景

### 6.1 信息链路

```mermaid
flowchart TB
    P[Prompt]

    P -->|固定 reference| SFTL[SFT<br/>逐 token CE]
    P -->|Student rollout| GY[GRPO<br/>执行器给序列分数]
    P -->|Student rollout| OY[OPD<br/>Teacher 给逐 token 分布]
    P -->|Student rollout| RY[ROPD<br/>Teacher → Rubricator → Verifier]

    SFTL --> DENSE1[Dense hard labels]
    GY --> SPARSE[Sparse scalar reward]
    OY --> DENSE2[Dense soft token reward]
    RY --> SEM[Structured semantic reward]

    DENSE1 --> ST[Student Update]
    SPARSE --> ST
    DENSE2 --> ST
    SEM --> ST
```

### 6.2 资源拓扑

```mermaid
flowchart LR
    subgraph SFTRES[SFT]
      S8[8× Student FSDP]
    end

    subgraph GRPORES[历史 GRPO]
      G8[8× Student Actor/Rollout]
    end

    subgraph OPDRES[历史 OPD]
      O4[4× Student] --- T4[4× 7B Teacher logits]
    end

    subgraph ROPDRES[当前本地 ROPD]
      R4[4× Student] --- J4[4× 30B Judge API]
    end

    subgraph ROPDAPI[ROPD + 远程 API]
      RA4[4× Student] --- API[外部 Teacher/Rubricator/Verifier]
    end
```

### 6.3 本机 Text-to-SQL 实测

共同条件主要包括：

```text
Student          Qwen2.5-Coder-3B-Instruct
global batch     32
rollout n        4
每步 rollout     128
max prompt       8192
max response     1024
RTX 5090         32607 MiB / 卡
```

| 方法 | 实测区间 | Student GPU | Student生成阶段 | Reward阶段 | Update阶段 | 平均每步 |
|---|---:|---:|---:|---:|---:|---:|
| GRPO | step 201–500 | 8 | 5.10s | 0.18s | 8.14s | **17.16s** |
| OPD / Qwen-7B | step 251–492 | 4，另4卡Teacher | 10.28s | 10.66s | 11.93s | **34.50s** |
| OPD / SkyRL-7B | step 1–200 | 4，另4卡Teacher | 10.17s | 10.55s | 11.85s | **34.59s** |
| ROPD | 当前主实验前14步 | 4，另4卡Judge | 6.77s | 549.03s | 11.32s | **570.73s** |
| SFT | 暂无正式日志 | 配置为8 | N/A | N/A | N/A | **N/A** |

注意：

1. “Student生成阶段”是 `timing_s/gen`，不仅是纯模型 decode，还包括 batch 准备、权重同步和 rollout wrapper。
2. GRPO 使用 8 张 Student 卡，OPD/ROPD 只有 4 张 Student 卡，不能把生成耗时当成同资源下的模型速度。
3. OPD 还设置 `calculate_log_probs=true` 和 Top-16，因此 Student rollout 比 ROPD 更重。
4. ROPD 的论文样本效率不能直接等价成当前本地 30B Judge 的墙钟效率。

折算相同 100 个 RL/OPD/ROPD step，不计初始化和 checkpoint：

| 方法 | 约墙钟时间 | 相对 GRPO |
|---|---:|---:|
| GRPO | 28.6 分钟 | 1.0× |
| OPD | 57.5 分钟 | 2.0× |
| 当前本地 ROPD | 15.85 小时 | 33.3× |

---

## 7. 如何选择

| 你的条件 | 优先方法 | 原因 |
|---|---|---|
| 有高质量 gold/reference，目标是格式和基础能力 | SFT | 稳定、便宜、dense |
| 有可靠可执行 verifier，例如 SQL、代码测试、数学答案 | GRPO | 无需 Teacher，reward 与任务目标直接一致 |
| 有白盒强 Teacher，且 tokenizer/词表兼容 | OPD | Student 状态上的逐 token dense feedback |
| 只有闭源/API Teacher 文本 | ROPD | 不需要 logits 或 tokenizer 对齐 |
| 需要跨模型家族蒸馏 | ROPD | 文本接口最灵活 |
| 需要最低训练系统复杂度 | SFT | 无 rollout/reward 服务 |
| 需要 Student 自己探索与纠错 | GRPO / OPD / ROPD | 都使用 Student on-policy rollout |
| Judge API 贵或慢，但有本地 Teacher logits | OPD | Teacher 只做 forward，不需多阶段 decode |

实际工程中通常不是“四选一”，而是组合：

```mermaid
flowchart LR
    P[Pretrained / Base] --> S[SFT 冷启动]
    S --> C{可用监督}
    C -->|可靠执行器| G[GRPO RLVR]
    C -->|白盒 Teacher logits| O[OPD]
    C -->|黑盒 Teacher/API| R[ROPD]
    O --> G2[必要时再做探索型 RL]
    R --> G2
```

一个常见顺序是：

1. SFT 学会领域格式和基本解题方式；
2. OPD/ROPD 高效注入 Teacher 能力；
3. GRPO 在可验证环境中继续探索，弥补纯模仿的上限。

---

## 8. 公平对比实验设计

### 8.1 必须固定

- 同一个 Student 初始化 checkpoint；
- 同一个训练数据与 prompt 格式；
- 相同 `global_batch_size`；
- on-policy 方法使用相同 `rollout.n`、temperature、top-p；
- 相同最大 prompt/response 长度；
- 相同训练 rollout 总数，而不只是相同步数；
- 相同 checkpoint 评估脚本、greedy decoding 与 Safe-EX；
- 至少 3 个随机种子，报告均值和方差。

### 8.2 需要分别报告的预算

不能只报告“训练了 100 steps”。至少应同时报告：

```text
Student rollout 数
Student forward/backward FLOPs
Teacher/Judge FLOPs
API token 与费用
GPU-hours
峰值显存
墙钟时间
有效样本率 / fallback 率
最终统一 benchmark
```

### 8.3 当前仓库最合理的对比点

当前 `global_batch_size=32`、`rollout.n=4`：

\[
100\text{ steps}\times32\times4
=12{,}800\text{ Student rollouts}
\]

因此可以统一评估：

```text
GRPO step 100
OPD step 100（若对应 checkpoint 可用）
ROPD step 100
SFT 使用相近 Student token/update 预算
```

训练日志中的 `critic/score` 不可直接横向比较：

- GRPO：SQL execution reward；
- OPD：token-level distillation reward；
- ROPD：rubric normalized score；
- SFT：cross-entropy loss。

最终应统一使用 Spider dev/test greedy Safe-EX。

---

## 9. 常见误区

### 误区 1：ROPD 不需要 GRPO

当前实现需要。ROPD 负责构造 reward，GRPO 负责把同组 rollout reward 变成策略更新。

### 误区 2：OPD 的 Teacher 和 ROPD 的 Teacher 工作相同

不同：

- OPD Teacher 在 Student response 上做 forward，输出 logits；
- ROPD Teacher 输出参考答案文本，Rubricator/Verifier 还要继续生成结构化结果。

### 误区 3：SFT 没有 Teacher

训练时可以没有在线 Teacher，但固定 reference 可能本来就是 Teacher 离线生成的。应区分“数据来源”和“训练期在线依赖”。

### 误区 4：dense reward 一定更快

Dense 可能提高 sample efficiency，但生成、保存和通信 dense 信号本身有成本。OPD 的 Top-k logits 会增加显存；ROPD 的 rubric 会增加 LLM 调用延迟。

### 误区 5：同一个 Student 就应有相同生成速度

还取决于 Student GPU 数、TP/DP、LoRA 权重同步、是否返回 Top-k log-probs、batch token 数和代码版本。

### 误区 6：Teacher 越大，OPD 一定越好

Teacher 的绝对能力不是唯一条件。Teacher/Student 的行为兼容性、能力差距是否出现在训练 prompt 上、Teacher 信号是否与 outcome 一致都很重要。

---

## 10. 仓库入口与复现实验

建议先 dry-run 检查命令和输出目录，再添加 `--run`：

```bash
cd /workspace/OPD

# SFT
python experiments/text2sql/launch.py \
  --method gold_sft --budget main --model qwen25coder3b

# GRPO + SQL execution reward
python experiments/text2sql/launch.py \
  --method grpo_exec --budget main --model qwen25coder3b

# Token-logit OPD
python experiments/text2sql/launch.py \
  --method opd --budget main \
  --model qwen25coder3b_qwen25coder7b

# ROPD；还需要配置 OpenAI-compatible endpoint 或本地 vLLM Judge
python experiments/text2sql/launch.py \
  --method ropd --budget main --model qwen25coder3b
```

完整实验规范：

```text
AGENTS.md
experiments/text2sql/README.md
experiments/text2sql/configs/
experiments/text2sql/records/
```

---

## 11. 论文脉络与进一步阅读

### SFT / Instruction Tuning

1. Wei et al., **Finetuned Language Models Are Zero-Shot Learners**, 2021.  
   <https://arxiv.org/abs/2109.01652>  
   代表性 instruction tuning 工作，展示在多任务自然语言指令上微调可以提高未见任务的 zero-shot 泛化。

2. Ouyang et al., **Training Language Models to Follow Instructions with Human Feedback**, 2022.  
   <https://arxiv.org/abs/2203.02155>  
   InstructGPT 流程明确区分 SFT、reward model 与 PPO；SFT 使用人类示范做监督学习。

### PPO / GRPO

3. Schulman et al., **Proximal Policy Optimization Algorithms**, 2017.  
   <https://arxiv.org/abs/1707.06347>  
   PPO clipped surrogate 的原始论文。

4. Shao et al., **DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models**, 2024.  
   <https://arxiv.org/abs/2402.03300>  
   提出 GRPO，用组内相对分数替代单独的 critic baseline。

### Knowledge Distillation / OPD

5. Hinton, Vinyals, Dean, **Distilling the Knowledge in a Neural Network**, 2015.  
   <https://arxiv.org/abs/1503.02531>  
   经典 knowledge distillation 背景。

6. Agarwal et al., **On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes**, 2023 / ICLR 2024.  
   <https://arxiv.org/abs/2306.13649>  
   提出 GKD：在 Student 自生成序列上接受 Teacher 分布反馈，是现代 OPD 的重要源头。

7. Gu et al., **MiniLLM: Knowledge Distillation of Large Language Models**, 2023.  
   <https://arxiv.org/abs/2306.08543>  
   系统讨论 reverse KL 在生成式语言模型蒸馏中的作用。

8. Li et al., **Rethinking On-Policy Distillation of Large Language Models: Phenomenology, Mechanism, and Recipe**, 2026.  
   <https://arxiv.org/abs/2604.13016>  
   当前 OPD 仓库对应论文；分析 OPD 成败条件、Student 高概率 token 对齐机制，并提出 cold start 与 prompt selection。

9. Hou et al., **Uni-OPD: Unifying On-Policy Distillation with a Dual-Perspective Recipe**, 2026.  
   <https://arxiv.org/abs/2605.03677>  
   从 Student 探索和 Teacher 监督可靠性两方面改进 OPD。

10. Cai et al., **Learning to Foresee: Unveiling the Unlocking Efficiency of On-Policy Distillation**, 2026.  
    <https://arxiv.org/abs/2605.11739>  
    从参数更新方向与模块分配解释 OPD 效率，并提出 EffOPD。

11. Yang et al., **Learning beyond Teacher: Generalized On-Policy Distillation with Reward Extrapolation**, 2026.  
    <https://arxiv.org/abs/2602.12125>  
    将 OPD解释为 dense KL-constrained RL 的特例，并研究 reward extrapolation。

### ROPD

12. Fang et al., **Rubric-based On-policy Distillation**, 2026.  
    <https://arxiv.org/abs/2605.07396>  
    用 prompt-specific semantic rubrics 替代 Teacher logits，实现黑盒兼容的 on-policy distillation。

---

## 12. 最终总结

```text
SFT：
固定答案 + dense token label
最稳、最简单，但不在 Student 自己的错误状态上学习。

GRPO RL：
Student rollout + sequence reward
最适合可验证任务，探索能力强，但奖励通常稀疏。

OPD：
Student rollout + Teacher token logits
兼具 on-policy 与 token-dense feedback，但需要白盒 Teacher 和词表兼容。

ROPD：
Student rollout + Teacher text + prompt-specific rubric + GRPO
可使用黑盒/API Teacher、跨 tokenizer，但多阶段生成可能非常慢。
```

没有一种方法在所有场景下占优。选择的关键不是追逐方法名称，而是先回答：

1. 是否有可靠 gold 数据？
2. 是否有可执行、不可作弊的 verifier？
3. 是否能访问 Teacher logits？
4. Student/Teacher tokenizer 是否兼容？
5. 更缺样本效率、墙钟效率、显存，还是 API 预算？
6. 任务需要模仿已有专家，还是需要超越已有轨迹进行探索？

这些问题决定了 SFT、GRPO、OPD、ROPD 的正确位置，也决定了它们应该单独使用还是串联使用。
