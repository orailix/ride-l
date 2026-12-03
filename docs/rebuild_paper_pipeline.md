# Rebuild the Silver and Gold Datasets

This page gives the commands used to rebuild RIDE-L Silver from the published RIDE Silver release, followed by the Gold benchmark core and model-specific datasets.

For exact paper reproduction, prefer the released Silver and Gold datasets linked from the repository README. Run all commands from the repository root.

## Silver

Build RIDE-L Silver:

```bash
python -m scripts.dataset.silver.build_silver
```

The script downloads RIDE Silver into a temporary directory under `tmp/`, constructs the RIDE-L tables for 2023–2025, and removes the temporary download afterwards. The resulting event, journey, infrastructure, and weather tables are written under `data/silver/`.

## Gold Core

Build the shared benchmark core with 150,000 training snapshots from 2023–2024, 30,000 test snapshots from 2025, and 24 future-event slots per target train:

```bash
python -m scripts.dataset.gold.create_gold_dataset_core \
  --start-train-day 2023-01-01 \
  --end-train-day 2024-12-31 \
  --start-test-day 2025-01-01 \
  --end-test-day 2025-12-31 \
  --n-train 150000 \
  --n-test 30000 \
  --n-future 24 \
  --idle-time-beg 5 \
  --idle-time-end 5 \
  --seed 42 \
  --events-dir data/silver/events \
  --journeys-dir data/silver/journeys \
  --missing-event-placeholder -1 \
  --output-root data/gold/core
```

This writes `dataset_core_spec.yaml`, `test_eval_table.parquet`, and `metadata.yaml` under `data/gold/core/`.

## Gold Model-Specific Datasets

Build the four model-specific datasets using the same Core, with 24 past-event slots, four operational-point embedding dimensions, and 10 future path-link slots for Tabular and Sequential:

```bash
python -m scripts.dataset.gold.create_tabular_data \
  --dataset-core-spec data/gold/core/dataset_core_spec.yaml \
  --silver-dir data/silver \
  --nb-past-events 24 \
  --n-next-links 10 \
  --station-embedding-dim 4 \
  --missing-event-placeholder -1 \
  --output-dir data/gold/tabular

python -m scripts.dataset.gold.create_sequential_data \
  --dataset-core-spec data/gold/core/dataset_core_spec.yaml \
  --silver-dir data/silver \
  --nb-past-events 24 \
  --n-next-links 10 \
  --station-embedding-dim 4 \
  --missing-event-placeholder -1 \
  --output-dir data/gold/sequential

python -m scripts.dataset.gold.create_gnn_data \
  --dataset-core-spec data/gold/core/dataset_core_spec.yaml \
  --silver-dir data/silver \
  --nb-past-events 24 \
  --station-embedding-dim 4 \
  --missing-event-placeholder -1 \
  --graph-chunk-size 10000 \
  --output-dir data/gold/gnn

python -m scripts.dataset.gold.create_graph_event_data \
  --dataset-core-spec data/gold/core/dataset_core_spec.yaml \
  --silver-dir data/silver \
  --missing-event-placeholder -1 \
  --output-dir data/gold/graph_event
```

[Back to README](../README.md#what-do-you-want-to-do)
