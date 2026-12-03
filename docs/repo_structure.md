# Repository Structure

The repository separates reusable Python code, runnable scripts, run-level configuration files, documentation, and notebooks. Commands in the tutorials are assumed to be run from the repository root.

## Top-Level Layout

| Path | Purpose |
| --- | --- |
| `src/` | Reusable Python code for dataset construction, benchmark models, and evaluation utilities. |
| `scripts/` | Command-line entry points for dataset download and construction, model training/evaluation, and hyperparameter search. |
| `configs/` | Selected benchmark model configurations and Optuna search spaces. |
| `docs/` | Markdown setup, reference, extension, and reproducibility guides. |
| `notebooks/` | Notebook-based dataset and modeling walkthroughs. |

## Source Code

| Path | Purpose |
| --- | --- |
| `src/dataset/ride_l_silver/` | Download RIDE Silver, select target and context journeys, and construct the RIDE-L Silver tables. |
| `src/dataset/gold/` | Gold benchmark-core construction, shared snapshot/evaluation-table helpers, and model-specific dataset builders. |
| `src/benchmark/models/` | Benchmark model and baseline implementations, plus model-specific prediction-table helpers. |
| `src/benchmark/utils/` | Shared evaluation, precision, Optuna, and repeated-test-evaluation helpers. |

## Scripts

| Path | Purpose |
| --- | --- |
| `scripts/dataset/download/` | Download released RIDE-L datasets from Hugging Face. |
| `scripts/dataset/silver/` | Build RIDE-L Silver from the published RIDE Silver release. |
| `scripts/dataset/gold/` | Build the Gold benchmark core and the tabular, sequential, GNN, and graph-event datasets. |
| `scripts/benchmark/train/` | Train benchmark models. |
| `scripts/benchmark/eval/` | Evaluate trained models and deterministic baselines against a test evaluation table. |
| `scripts/benchmark/test_eval/` | Run repeated train/evaluation procedures used for benchmark reporting. |
| `scripts/benchmark/optuna/` | Run hyperparameter optimization workflows. |

## Configs

| Path | Purpose |
| --- | --- |
| `configs/benchmark/best_models/ride-l/` | Selected train/evaluation settings for RIDE-L benchmark models. |
| `configs/benchmark/optuna/ride-l/` | Hyperparameter search spaces for RIDE-L benchmark models. |

[Back to README](../README.md#what-do-you-want-to-do)
