# 实验记录索引

| 日期 | Method | Budget | Seed | cfg | 状态 | 报告 | Run 目录 | 一句话结论 |
|---|---|---|---:|---|---|---|---|---|
| 2026-08-04 | comparison | — | — | — | completed-only | [20260804__agent_vs_direct__methods_comparison.md](20260804__agent_vs_direct__methods_comparison.md) | — | 仅已完成：多轮 GRPO>OPD；单轮 OPD>GRPO≫ROPD；含配置/速度/效果 |
| 2026-08-04 | ropd | main | 42 | 5e1c40d8 | running | [20260804__ropd__main__seed0042__cfg-5e1c40d8__agent-local-qwen3-30b.md](20260804__ropd__main__seed0042__cfg-5e1c40d8__agent-local-qwen3-30b.md) | agent 多轮 ROPD（未完成，未写入总对比） | 过程记录；完成后补评测再并入总表 |
| 2026-07-20 | opd | main | 42 | d64e3c1d | completed | [20260720__opd__main__seed0042__cfg-d64e3c1d.md](20260720__opd__main__seed0042__cfg-d64e3c1d.md) | `runs/text2sql/.../qwen25coder7b_omnisql7b/opd/main/seed-0042__cfg-d64e3c1d/` | LoRA-OPD 跑通 100 step，但后期格式崩溃、`true_reward→0` |
| 2026-07-20 | opd | main | 42 | 27b5ba89 | completed | [20260720__opd__main__seed0042__cfg-27b5ba89.md](20260720__opd__main__seed0042__cfg-27b5ba89.md) | `runs/text2sql/.../qwen25coder7b_skyrlsql7b/opd/main/seed-0042__cfg-27b5ba89/` | SkyRL Teacher 完整 100 step；格式收敛、overlap≈0.90、EX 缓升 |
| 2026-07-20 | opd | main500 | 42 | 3fd1503a | aborted@492 | [20260720__opd__main500__seed0042__cfg-3fd1503a.md](20260720__opd__main500__seed0042__cfg-3fd1503a.md) | `runs/text2sql/.../qwen25coder3b_qwen25coder7b/opd/main500/seed-0042__cfg-3fd1503a/` | 用户中止；latest ckpt=450；overlap~0.65，诊断 EX 未持续上升 |
| 2026-07-28 | ropd | smoke | 42 | d473e9d6 | completed | [20260728__ropd__smoke__seed0042__cfg-d473e9d6__dashscope-qwen-plus.md](20260728__ropd__smoke__seed0042__cfg-d473e9d6__dashscope-qwen-plus.md) | `runs/text2sql/direct_v1/qwen25coder3b/ropd/smoke/seed-0042__cfg-d473e9d6__dashscope-qwen-plus/` | DashScope qwen-plus 全链路跑通；reward 阶段均值 29.61s，较同预算本地 Judge smoke 快 2.48×，但仅 1/8 组有非零组内差异 |
