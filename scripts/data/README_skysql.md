# SkySQL dataset preparation

This workspace uses the public
`VerlTool/SkyRL-SQL-Reproduction` dataset. The upstream parquet files contain
absolute database paths from the publisher's machine, so they must be rewritten
before local training.

The download is pinned to dataset revision
`6e8a72498735fb3849bed0eda48086bad34f592d`. This reproduction package contains
SynSQL and Spider-family data; despite references in the older optional guide,
the current package does **not** contain BIRD examples or BIRD databases.

From the repository root, run:

```bash
bash scripts/data/download_skysql.sh
```

The command downloads and verifies the two parquet shards and `databases.zip`,
extracts the SQLite databases, and writes:

- `data/skysql/train.parquet`
- `data/skysql/test.parquet`
- `data/skysql/test_spider_dev.parquet`
- `data/skysql/test_spider_test.parquet`
- `data/skysql/test_spider_dk.parquet`
- `data/skysql/test_spider_syn.parquet`
- `data/skysql/test_spider_realistic.parquet`
- `data/skysql/manifest.json`

The prepared rows preserve the SkySQL multi-turn SQL prompt, store the local
SQLite path in `extra_info.db_path`, keep the reference query in
`extra_info.gt_sql`, and also add `reward_model.ground_truth` for compatibility
with the local verl/OPD data loader and reward-manager conventions.

The preparation script performs read-only SQLite checks. It never uploads or
pushes data to an external service.

## OPD/SFT/GRPO direct view

After the canonical files above are ready, derive the shared single-turn view
used by all three Text-to-SQL methods:

```bash
python scripts/data/prepare_skysql_direct.py
```

This creates `data/skysql/direct_v1/` with the 653-row training set, the five
Spider evaluation splits, an aggregate test view, `manifest.json`, and a
LlamaFactory-compatible `dataset_info.json`. Every row contains the same
`[system, user]` prompt plus a gold assistant response, so the SFT, OPD, and
GRPO runs differ only in training configuration. Database paths are stored
relative to `data/skysql/databases`, making the directory portable to the GPU
host.

See [experiments/text2sql/README.md](../../experiments/text2sql/README.md) for
the complete experiment and evaluation commands.
