#!/bin/bash
# Queue local RIDE-L sweeps: XGBoost, MLP, LSTM, Transformer, then GNN.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

run_sweep() {
  local model="$1"
  local view="$2"
  local workers="$3"
  local output_dir="model/optuna/${model}"
  local search_space="${output_dir}/search_space_local.yaml"
  local trials_per_worker=$((200 / workers))
  local -a worker_pids=()

  mkdir -p "$output_dir"
  python - "$model" "$search_space" <<'PY'
from pathlib import Path
import sys

from src.dataset.gold.yaml_utils import read_yaml, write_yaml

model, output = sys.argv[1:]
config = read_yaml(Path(f"configs/benchmark/optuna/ride-l/optuna_{model}.yaml"))
if model != "xgboost":
    config["num_workers"]["value"] = 2
write_yaml(Path(output), config)
PY

  echo "Starting ${model}: ${workers} workers, 200 trials total"
  for ((worker = 0; worker < workers; worker++)); do
    local worker_trials="$trials_per_worker"
    if ((worker < 200 % workers)); then
      worker_trials=$((worker_trials + 1))
    fi
    WORKER_ID="$worker" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
    python -u -m "scripts.benchmark.optuna.${model}" \
      --data-dir "data/gold/${view}" \
      --output-dir "$output_dir" \
      --search-space-config "$search_space" \
      --study-name "optuna_${model}_ride_l" \
      --time-budget-hours 72 \
      --max-trials "$worker_trials" \
      > "${output_dir}/worker_${worker}.log" 2>&1 &
    worker_pids+=("$!")
  done

  local status=0
  for pid in "${worker_pids[@]}"; do
    wait "$pid" || status=1
  done
  if ((status != 0)); then
    echo "${model}: a worker failed; check worker logs. Queue stopped." >&2
    return "$status"
  fi
  echo "Finished ${model}"
}

run_sweep xgboost tabular 3
run_sweep mlp tabular 4
run_sweep lstm sequential 4
run_sweep transformer tabular 4
run_sweep gnn gnn 4
