# Create Variants of Existing Model-Specific Gold Datasets

This tutorial describes how to run the existing RIDE-L Gold model-specific dataset builders with alternate parameters. Gold construction is implemented as dedicated command-line scripts under `scripts/dataset/gold/`.

If you changed the structure of the Silver tables, the existing Gold scripts may no longer work without modification. The commands below assume that the Silver outputs still provide the columns and table layout expected by the current Gold builders.

The examples reuse the released RIDE-L Core through `--dataset-core-spec`, preserving its snapshots and evaluation targets while changing the model-specific representations. Outputs are written under `data/gold/my_variant/`.

For example:

```bash
python -m scripts.dataset.gold.create_tabular_data \
  --dataset-core-spec data/gold/core/dataset_core_spec.yaml \
  --silver-dir data/silver \
  --nb-past-events 8 \
  --n-next-links 6 \
  --station-embedding-dim 12 \
  --missing-event-placeholder -1 \
  --output-dir data/gold/my_variant/tabular
```

The same pattern applies to the sequential, GNN, and graph-event builders:

```bash
python -m scripts.dataset.gold.create_sequential_data \
  --dataset-core-spec data/gold/core/dataset_core_spec.yaml \
  --silver-dir data/silver \
  --nb-past-events 8 \
  --n-next-links 6 \
  --station-embedding-dim 12 \
  --missing-event-placeholder -1 \
  --output-dir data/gold/my_variant/sequential

python -m scripts.dataset.gold.create_gnn_data \
  --dataset-core-spec data/gold/core/dataset_core_spec.yaml \
  --silver-dir data/silver \
  --nb-past-events 8 \
  --station-embedding-dim 12 \
  --missing-event-placeholder -1 \
  --graph-chunk-size 5000 \
  --output-dir data/gold/my_variant/gnn

python -m scripts.dataset.gold.create_graph_event_data \
  --dataset-core-spec data/gold/core/dataset_core_spec.yaml \
  --silver-dir data/silver \
  --missing-event-placeholder -1 \
  --output-dir data/gold/my_variant/graph_event
```

Change the model-specific parameters when the representation should change. For example, `--nb-past-events` controls how much past train history is exported, `--n-next-links` controls how much future path context is included by the tabular and sequential builders, `--station-embedding-dim` controls the station embedding size, and `--graph-chunk-size` controls the saved graph chunk size for the GNN dataset. Keep `--missing-event-placeholder` consistent with the Core.

[Back to README](../README.md#what-do-you-want-to-do)
