# RIDE-L: An Open Dataset and Benchmark for Train Delay Prediction in a Local Network

RIDE-L is an open dataset and benchmark for train delay prediction on a local railway network. Derived from [RIDE](https://github.com/orailix/ride), it covers passenger operations from 2023 to 2025 on the Charleroi-Central–Erquelinnes and Charleroi-Central–Couvin routes in Belgium and their shared Charleroi hub. It preserves complete journeys on the two routes and includes surrounding traffic as context.

It provides a reusable relational data release, model-ready benchmark datasets with shared train/test splits, and a common evaluation protocol for comparing train delay prediction models.

<p align="center">
  <img src="docs/assets/network_snapshot.svg" width="720" alt="Example railway network snapshot from RIDE-L">
</p>

## Overview

RIDE-L is organized around four components:

- **Silver**: a reusable relational dataset over train events, journeys, railway infrastructure, and weather observations. Target journeys on the two routes are retained in full; context journeys provide information about surrounding traffic.
- **Gold**: a shared benchmark core with fixed train/test snapshots, prediction instances, target values, and a test evaluation table. Built on this shared core, Gold provides four model-ready datasets: tabular, sequential, GNN, and graph-event. Snapshots include target and context trains, with predictions required only for target trains.
- **Evaluation protocol**: all models are evaluated on the same prediction instances using MAE, RMSE, and MAE breakdowns by prediction horizon and delay change, together with weighted MAE comparisons between known and new timetables. Training snapshots cover 2023–2024 and test snapshots cover 2025.
- **Benchmark**: a comparison of two non-learning approaches, Translation and Graph-event; a traditional machine learning method, XGBoost; and four deep learning models, MLP, LSTM, Transformer, and GNN, using the shared evaluation protocol.

## RIDE-L Dataset Releases

| Asset | Description |
| --- | --- |
| [Silver](https://huggingface.co/datasets/orailix/ride-l-silver) | Reusable relational dataset containing target and context journeys, infrastructure, and weather. |
| [Gold](https://huggingface.co/datasets/orailix/ride-l-gold) | Benchmark release with 150,000 training snapshots, 30,000 test snapshots, a shared evaluation table, and four model-ready representations. |

## Repository Structure

| Path | Description |
| --- | --- |
| `src/` | Reusable Python code for dataset construction, benchmark models, and evaluation utilities. |
| `configs/` | Selected benchmark model configurations and Optuna search spaces. |
| `scripts/` | Command-line entry points for dataset download and construction, benchmark training/evaluation, and hyperparameter search. |
| `docs/` | Task-oriented guides for setup, repository structure, dataset download, extension, and paper reproducibility. |
| `notebooks/` | Interactive walkthroughs for inspecting Silver, understanding Gold, and running a benchmark training/evaluation flow. |

## What do you want to do?

**Get Started**

- [Install the project](docs/installation.md)
- [Understand the repository structure](docs/repo_structure.md)
- [Download the released datasets](docs/data_download.md)
- [Understand the Silver relational dataset](notebooks/understand_silver.ipynb)
- [Understand the Gold benchmark datasets](notebooks/understand_gold.ipynb)
- [Train a model and evaluate it](notebooks/train_and_evaluate.ipynb)

**Extend RIDE-L**

- [Create variants of existing model-specific Gold datasets](docs/create_existing_gold_dataset_variants.md)
- [Create your own model-specific Gold dataset](docs/create_gold_dataset.md)
- [Evaluate your model on the benchmark](docs/evaluate_model_on_benchmark.md)

**Reproduce the Paper**

- [Rebuild the Silver and Gold datasets](docs/rebuild_paper_pipeline.md)
- [Reproduce the paper results](docs/reproduce_results.md)

## Benchmark Results

Main test-set results on RIDE-L Gold. MAE and RMSE are in seconds; `±` is the standard deviation over 10 seeds for learning-based models.

| Model | MAE | RMSE |
| --- | --- | --- |
| Translation | 94.40 | 253.63 |
| Graph-event | 83.14 | 256.08 |
| XGBoost | 78.89 ± 0.03 | 238.75 ± 0.04 |
| MLP | 80.89 ± 0.62 | 238.74 ± 1.27 |
| LSTM | 80.48 ± 0.87 | 237.66 ± 1.05 |
| Transformer | **78.31 ± 0.71** | **229.03 ± 0.97** |
| GNN | 80.39 ± 0.91 | 230.34 ± 1.46 |

## Citation

## License

The source code in this repository is released under the MIT license; see [LICENSE](LICENSE).

The released RIDE-L datasets are distributed under CC BY 4.0; see [DATA_LICENSE.md](DATA_LICENSE.md). RIDE-L is derived from RIDE, whose underlying sources are Infrabel Open Data (CC0) and Open-Meteo API data (CC BY 4.0).
