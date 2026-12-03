# Reproduce the Paper Results

This page describes how to reproduce the RIDE-L benchmark and hyperparameter-search results from the released Gold dataset. Each learning-based model is trained and evaluated for the requested seeds, while the non-learning baselines are evaluated once.

Run all commands from the repository root.

## Data

Download the Gold benchmark release:

```bash
python -m scripts.dataset.download.download_dataset --target gold
```

This creates the benchmark inputs under `data/gold/`. All models use the shared evaluation table at `data/gold/core/test_eval_table.parquet`.

## Fixed Configurations

The learning-based benchmark runs use the selected configurations under:

```text
configs/benchmark/best_models/ride-l/
```

The test-evaluation scripts run with `--val-fraction 0.0`, using the full Gold training split for each reported seed. The commands below use seeds 0–9.

## Hyperparameter Search

Optuna search spaces are stored under:

```text
configs/benchmark/optuna/ride-l/
```

Run the provided local sweep launcher:

```bash
bash scripts/benchmark/optuna/run_local_sweeps.sh
```

The launcher runs the five model sweeps sequentially, with parallel workers for each model and up to 200 trials per model. Studies, trial outputs, training histories, and worker logs are written under `model/optuna/<model>/`.

The local sweep and test-evaluation launchers are configured to use GPU 0. Adjust their worker counts and GPU selection for your machine.

## Benchmark Test Evaluation

Run all seven methods using the provided local launcher:

```bash
bash scripts/benchmark/test_eval/run_local_test_eval.sh
```

Alternatively, run individual methods using the commands below.

Run the Translation baseline:

```bash
python -m scripts.benchmark.test_eval.translation \
  --test-eval-table data/gold/core/test_eval_table.parquet \
  --output-dir model/test_eval_translation
```

Run the Graph-event model:

```bash
python -m scripts.benchmark.test_eval.graph_event \
  --data-dir data/gold/graph_event \
  --test-eval-table data/gold/core/test_eval_table.parquet \
  --output-dir model/test_eval_graph_event
```

Run the XGBoost model:

```bash
python -m scripts.benchmark.test_eval.xgboost \
  --data-dir data/gold/tabular \
  --test-eval-table data/gold/core/test_eval_table.parquet \
  --output-dir model/test_eval_xgboost \
  --config configs/benchmark/best_models/ride-l/xgboost.yaml \
  --seeds 0,1,2,3,4,5,6,7,8,9
```

Run the MLP model:

```bash
python -m scripts.benchmark.test_eval.mlp \
  --data-dir data/gold/tabular \
  --test-eval-table data/gold/core/test_eval_table.parquet \
  --output-dir model/test_eval_mlp \
  --config configs/benchmark/best_models/ride-l/mlp.yaml \
  --seeds 0,1,2,3,4,5,6,7,8,9
```

Run the LSTM model:

```bash
python -m scripts.benchmark.test_eval.lstm \
  --data-dir data/gold/sequential \
  --test-eval-table data/gold/core/test_eval_table.parquet \
  --output-dir model/test_eval_lstm \
  --config configs/benchmark/best_models/ride-l/lstm.yaml \
  --seeds 0,1,2,3,4,5,6,7,8,9
```

Run the Transformer model:

```bash
python -m scripts.benchmark.test_eval.transformer \
  --data-dir data/gold/tabular \
  --test-eval-table data/gold/core/test_eval_table.parquet \
  --output-dir model/test_eval_transformer \
  --config configs/benchmark/best_models/ride-l/transformer.yaml \
  --seeds 0,1,2,3,4,5,6,7,8,9
```

Run the GNN model:

```bash
python -m scripts.benchmark.test_eval.gnn \
  --data-dir data/gold/gnn \
  --test-eval-table data/gold/core/test_eval_table.parquet \
  --output-dir model/test_eval_gnn \
  --config configs/benchmark/best_models/ride-l/gnn.yaml \
  --seeds 0,1,2,3,4,5,6,7,8,9
```

Each learning-based command creates one directory per seed, for example:

```text
model/test_eval_mlp/seed_00/
```

These directories contain the trained checkpoint, training history, `test_predictions.parquet`, and `eval_metrics.yaml`. Each model directory also contains:

```text
test_eval_summary.yaml
```

This summary contains the mean and standard deviation of aggregate and breakdown scores over the requested seeds. Non-learning methods write their metrics and summary directly under their output directory.

[Back to README](../README.md#what-do-you-want-to-do)
