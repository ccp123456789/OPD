# Agent 多轮 ROPD（本地 30B Judge）过程记录

日期：2026-08-04。状态：**running**（写简报时约 **7/100**）。  
总览分析见同目录 [`20260804__agent_vs_direct__methods_comparison.md`](20260804__agent_vs_direct__methods_comparison.md)。

## 设置

| 项 | 内容 |
|---|---|
| 协议 | 多轮 Agent |
| 算法 | ROPD → GRPO |
| Student | 3B 全参，lr=1e-6 |
| Judge | 本地 Qwen3-30B（Teacher/Rubricator/Verifier） |
| batch × n | 32 × 4，T=0.7，100 step |
| GPU | Student 4 卡 + Judge 4 卡 |

训练信号是 Judge rubric，不是 SQL EX。Judge 只评最终 Student 输出段。

## 进度与速度（前几步）

| step | 训练 reward mean* | step 耗时 | 其中 Judge | rollout |
|---:|---:|---:|---:|---:|
| 1 | 0.31 | 25 min | 24 min | ~27 s |
| 2 | 0.08 | 10 min | 10 min | ~29 s |
| 3 | 0.26 | 21 min | 20 min | ~26 s |
| 4 | 0.30 | 23 min | 22 min | ~26 s |
| 5 | 0.19 | 11 min | 10 min | ~27 s |

\*日志里 score 与 true_reward 相同，按设计应为 rubric；**不能当测试集 EX**。

- 平均约 **18 min/step**，Judge 约占 **95%**  
- 估满 100 step：**~30 h**（单轮同 Judge 约 16 h）  
- step0 训练内 Dev EX ≈ **47%**（与多轮 Base 同级）  
- 离线三集曲线：尚未评测

## 问题

1. 首跑缺 `raw_prompt` 崩溃，已修后重跑。  
2. Judge 上下文过长会 OOM，已用 32k 配置。  
3. 性价比差：时间几乎全在 30B；效果待完整离线评测。

## 下一步

跑完 → 对 Dev/Test/Realistic 做 greedy Safe-EX 曲线 → 与多轮 GRPO/OPD 对比后再决定是否继续。
