# Text-to-SQL 实验记录

本目录集中存放每次训练结束后的实验报告（与大体量 `runs/` 权重、rollout 分离，便于检索与入库）。

## 命名

```text
YYYYMMDD__<method>__<budget>__seedXXXX__cfg-<hash>[__tag].md
```

示例：

```text
20260720__opd__main__seed0042__cfg-d64e3c1d.md
20260720__opd__smoke__seed0042__cfg-abcdef01__retry1.md
```

## 流程

1. 训练结束 / 失败 / 中断后，复制 [`../templates/EXPERIMENT_REPORT.md`](../templates/EXPERIMENT_REPORT.md)
2. 按上表命名写入本目录
3. 在 [`INDEX.md`](INDEX.md) 追加一行摘要
4. 报告内必须写明对应的 `Run 目录`（指向 `runs/text2sql/...`）

规范全文见仓库根目录 [`AGENTS.md`](../../../AGENTS.md)。
