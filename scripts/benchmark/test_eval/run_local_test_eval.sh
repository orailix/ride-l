#!/bin/bash
# Queue local RIDE-L training and evaluation for ten seeds per learned model.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1

gold_dir="data/gold"
test_eval_table="${gold_dir}/core/test_eval_table.parquet"
run_model() {
  local model="$1"
  local view="$2"
  local workers="$3"
  local output_dir="model/test_eval_${model}"
  local -a worker_pids=()

  mkdir -p "$output_dir"
  echo "Starting ${model}: ${workers} workers, ten seeds total"
  for ((worker = 0; worker < workers; worker++)); do
    local worker_seeds=""
    for ((seed = worker; seed < 10; seed += workers)); do
      worker_seeds+="${worker_seeds:+,}${seed}"
    done
    python -u -m "scripts.benchmark.test_eval.${model}" \
      --data-dir "${gold_dir}/${view}" \
      --test-eval-table "$test_eval_table" \
      --output-dir "$output_dir" \
      --config "configs/benchmark/best_models/ride-l/${model}.yaml" \
      --seeds "$worker_seeds" \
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

  # Replace worker-subset summaries with the summary for all ten seeds.
  python - "$output_dir" <<'PY'
from pathlib import Path
import sys

from src.benchmark.utils.test_eval import aggregate_test_metrics, load_test_metrics_from_eval_yaml
from src.dataset.gold.yaml_utils import write_yaml

output_dir = Path(sys.argv[1])
metrics = [load_test_metrics_from_eval_yaml(output_dir / f"seed_{seed:02d}") for seed in range(10)]
write_yaml(output_dir / "test_eval_summary.yaml", aggregate_test_metrics(per_seed_metrics=metrics))
PY
  echo "Finished ${model}"
}

run_model xgboost tabular 3
run_model mlp tabular 4
run_model lstm sequential 4
run_model transformer tabular 4
run_model gnn gnn 4

mkdir -p model/test_eval_translation
echo "Starting translation"
python -u -m scripts.benchmark.test_eval.translation \
  --test-eval-table "$test_eval_table" \
  --output-dir model/test_eval_translation \
  > model/test_eval_translation/run.log 2>&1
echo "Finished translation"

mkdir -p model/test_eval_graph_event
echo "Starting graph_event"
python -u -m scripts.benchmark.test_eval.graph_event \
  --data-dir "${gold_dir}/graph_event" \
  --test-eval-table "$test_eval_table" \
  --output-dir model/test_eval_graph_event \
  > model/test_eval_graph_event/run.log 2>&1
echo "Finished graph_event"

echo "Finished all training and evaluation"
