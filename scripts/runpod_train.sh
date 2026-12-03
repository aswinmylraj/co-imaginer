#!/usr/bin/env bash
set -euo pipefail

readonly uv_version=0.13.7
readonly name=$1
shift
readonly out=${OUT_DIR:-/workspace/runs}
read -ra seeds <<<"${SEEDS:-0 1 2}"

if ! uv --version 2>/dev/null | grep -q "^uv $uv_version"; then
  pip install --quiet "uv==$uv_version"
fi
uv sync --frozen
mkdir -p "$out"

pids=()
for seed in "${seeds[@]}"; do
  WANDB_MODE=offline PYTHONPATH=. uv run python third_party/r2dreamer/train.py "$@" \
    seed="$seed" logdir="$out/${name}_s$seed" >"$out/${name}_s$seed.log" 2>&1 &
  pids+=("$!")
done

status=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then
    echo "${name}_s${seeds[$i]} done"
  else
    echo "${name}_s${seeds[$i]} failed, see $out/${name}_s${seeds[$i]}.log" >&2
    status=1
  fi
done
exit "$status"
