# 实验记录：3B Text-to-SQL 方法对比（OPD / GRPO / ROPD）

| 项 | 内容 |
|---|---|
| 日期 | 2026-07-28 |
| Student | Qwen2.5-Coder-3B-Instruct |
| 数据 | SkySQL `direct_v1`，train 653 |
| 评测 | Spider-dev 1034 / Spider-test 2147 / realistic 508；greedy Safe-EX（temp=0, n=1） |
| 说明 | 训练日志里的 rubric / batch EX **不是** 测试集指标 |

---

## 1. 实验设置

| 方法 | 训练信号 | Teacher / Judge | 步数 | Student 卡 | 总卡数 | 墙钟 | s/step |
|---|---|---|---:|---:|---:|---:|---:|
| OPD←SkyRL | Teacher Top-16 蒸馏（LoRA 32） | SkyRL-SQL-7B（4 卡） | 200 | 4 | 8 | ~2.0 h | ~36 |
| GRPO-Exec | SQLite Safe-EX → GRPO（全参） | 无 | 500 | 8 | 8 | ~1.5 h | ~18 |
| ROPD 本地 Judge | Rubric → GRPO（全参） | 本地 Qwen3-30B（4 卡） | 100 | 4 | 8 | ~16.2 h | ~581 |
| ROPD DashScope | Rubric → GRPO（全参） | API `qwen-plus` | 100 | 4 | **4** | ~7.1 h | ~254 |

共同超参（RL 类）：lr≈`1e-6`，batch=32，rollout n=4，T=0.7；OPD lr=`3e-6` + LoRA。

**性能要点：** ROPD 时间几乎全在 Judge；换 API 后卡数减半、墙钟约减半，仍远慢于 OPD / GRPO。

---

## 2. 离线效果总表（Safe-EX %）

按各方法在 **dev** 上选最佳 checkpoint（括号内为该 ckpt 上的三集分数）。

| 方法 | 最佳 step | dev | test | realistic | vs Base（dev / test / real，pp） |
|---|---:|---:|---:|---:|---|
| Base 3B | 0 | 70.5 | 74.2 | 66.6 | — |
| **OPD←SkyRL** | **200** | **72.9** | **76.1** | **69.5** | **+2.4 / +1.8 / +3.0** |
| GRPO-Exec | 450 | 71.1 | 74.7 | 67.9 | +0.6 / +0.5 / +1.2 |
| ROPD 本地 | 60 | 70.6 | 74.2 | 66.7 | +0.1 / −0.1 / +0.1 |
| ROPD DashScope | 0（base 最优） | 70.6 | 74.1 | 66.7 | 0 / −0.1 / 0 |

若按 **test** 单独选模：

| 方法 | step | test | 相对 Base |
|---|---:|---:|---|
| OPD←SkyRL | 200 | **76.1** | **+1.8** |
| GRPO | 500 | 74.9 | +0.7 |
| ROPD 本地 | 100 | 74.7 | +0.4 |
| ROPD DashScope | 60 | 74.5 | +0.2 |

全程 format_rate ≈ 100%，无格式崩溃。

---

## 3. 分方法曲线摘要

### OPD←SkyRL（唯一持续上升）

| step | dev | test | realistic |
|---:|---:|---:|---:|
| 0 | 70.5 | 74.3 | 66.5 |
| 100 | 71.4 | 75.2 | 68.1 |
| 200 | **72.9** | **76.1** | **69.5** |

### GRPO-Exec（高位小幅震荡）

| step | dev | test | realistic |
|---:|---:|---:|---:|
| 0 | 70.5 | 74.2 | 66.7 |
| 450 | **71.1** | 74.7 | **67.9** |
| 500 | 70.9 | **74.9** | 66.9 |

### ROPD 本地 Judge（贴近 Base）

| step | dev | test | realistic |
|---:|---:|---:|---:|
| 0 | 70.5 | 74.3 | 66.5 |
| 60 | **70.6** | 74.2 | 66.7 |
| 100 | 70.0 | **74.7** | 67.1 |

### ROPD DashScope（全程略低于或贴近 Base）

| step | dev | test | realistic |
|---:|---:|---:|---:|
| 0 | **70.6** | 74.1 | 66.7 |
| 60 | 69.8 | **74.5** | 66.9 |
| 100 | 69.9 | 74.4 | 66.1 |

---

## 4. ROPD 训练过程（参考，≠ 最终效果）

| | 本地 30B | DashScope qwen-plus |
|---|---|---|
| Rubric early → late | 0.42 → 0.43（平台） | 0.63 → 0.63（平台） |
| 组内无 advantage 比例 | 34% | 18%（区分度更好） |
| 格式 | 稳定 | 稳定，后期更好 |

两种 Judge 的 rubric **绝对值不可比**；共同点是训练期奖励不爬升，与离线 Safe-EX 几乎无提升一致。

---

## 5. 结论

1. **效果：** OPD←SkyRL 明显最好；GRPO 略优于 Base；两种 ROPD 基本无效（DashScope 甚至略差于 Base）。
2. **性价比：** OPD 约 2h/8 卡拿到 +2pp 级提升；ROPD 本地 16h、API 7h 却几乎零增益。
3. **ROPD：** 换 API 省资源、加速约 2×，但 **没有改善 SQL EX**；问题更可能在 rubric↔任务对齐，而非 Judge 部署方式。
4. **建议：** 当前 3B 主对照用 OPD←SkyRL @200；ROPD 不宜再靠加步续训，应先诊断奖励与 Safe-EX 的相关性。
