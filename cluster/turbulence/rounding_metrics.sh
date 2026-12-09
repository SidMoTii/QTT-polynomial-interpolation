#!/usr/bin/env bash
#SBATCH --partition=sim
#SBATCH --job-name=turb-rounding
#SBATCH --cpus-per-task=8
#SBATCH --mem=72G
#SBATCH --time=04:00:00

set -euo pipefail

repo=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
encoding=${1:?specify interleaved or tucker}
output_dir=${2:?specify an output directory relative to the repository or an absolute path}
shift 2

threads=${SLURM_CPUS_PER_TASK:-2}
export OMP_NUM_THREADS=$threads
export MKL_NUM_THREADS=$threads
export OPENBLAS_NUM_THREADS=$threads

cd "$repo"
seed=${SLURM_ARRAY_TASK_ID:-0}
octave_args=()
while [[ ${1:-} == --manuscript-octaves || ${1:-} == --grouped-octaves ||
         ${1:-} == --capped-octaves=* || ${1:-} == --final-eps=* ]]; do
    octave_args+=("$1")
    shift
done
if [[ ${1:-} == --sweep ]]; then
    mode=${2:?specify centered or cell_cubic}
    shift 2
    levels_by_scale=("$@")
    scale_index=$((seed / 20))
    if ((scale_index >= ${#levels_by_scale[@]})); then
        printf 'Array task %s has no assigned cascade scale\n' "$seed" >&2
        exit 2
    fi
    levels=${levels_by_scale[scale_index]}
    seed=$((seed % 20))
    case "$mode" in
        centered)
            scales=$levels
            set -- --samples 65536
            ;;
        cell_cubic)
            scales=$((levels + 3))
            set -- --samples 65536 --cell-cubic
            ;;
        *)
            printf 'Unknown sweep mode %s\n' "$mode" >&2
            exit 2
            ;;
    esac
    output_dir="$output_dir/${mode}_$((1 << scales))"
    set -- "$@" --scales "$scales" --levels "$levels"
fi
python_bin=${TURBULENCE_PYTHON:-$repo/.venv/bin/python}
exec "$python_bin" -u metrics/turbulence/rounding_metrics.py "$encoding" \
    --seed "$seed" --output "$output_dir/$encoding-$seed.json" "${octave_args[@]}" "$@"
