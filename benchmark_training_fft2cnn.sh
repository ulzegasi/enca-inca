#!/bin/bash
#SBATCH --job-name=fft2-dt-bench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --partition=earth-5
#SBATCH --constraint=rhel8
#SBATCH --mem=64G
#SBATCH --output=fft2-dt-bench-%j.log

# Submit from the repository root: sbatch benchmark_training_fft2cnn.sh
# Measures the current trainer; never resumes or writes scientific checkpoints.
set -eo pipefail
. ./load_encainca_env.sh
module load cuda/11.6.2
export MODEL=original INFER_PHASE=false
export NDIMS_LATENT="${NDIMS_LATENT:-7}"
export ENCA_BENCHMARK_STEPS="${ENCA_BENCHMARK_STEPS:-200}"
export JULIA_DEPOT_PATH=/cfs/earth/scratch/ulzg/.julia
export JULIA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export JULIA_NUM_GC_THREADS=1 PYTHON_JULIACALL_HANDLE_SIGNALS=yes
export TF_ENABLE_ONEDNN_OPTS=0
export MPLCONFIGDIR=/cfs/earth/scratch/ulzg/.cache/matplotlib
mkdir -p "$MPLCONFIGDIR"
benchmark_dir="$(pwd)/output/training_timestep_benchmark/job_${SLURM_JOB_ID}"
mkdir -p "$benchmark_dir"
hostname
nvidia-smi
for step_size in 0.1 0.01; do
    export SDDE_DT="$step_size"
    export ENCA_FOURIER2_CNN_LOGDIR="$benchmark_dir/dt_$step_size"
    if [[ -e "$ENCA_FOURIER2_CNN_LOGDIR" ]]; then
        echo "Refusing to overwrite benchmark directory: $ENCA_FOURIER2_CNN_LOGDIR" >&2
        exit 1
    fi
    srun --cpu-bind=cores python -u train_ENCAfft2CNN_model3.py
done
python - "$benchmark_dir" <<'PY'
import json, sys
from pathlib import Path
base = Path(sys.argv[1])
reports = [json.loads((base / ('dt_' + dt) / 'benchmark.json').read_text())
           for dt in ['0.1', '0.01']]
ratio = reports[1]['mean_seconds'][2] / reports[0]['mean_seconds'][2]
for report in reports:
    print('dt:', report['dt'], 'generation / update / total seconds:', report['mean_seconds'])
print('Measured training-iteration slowdown:', ratio)
print('Three-day baseline scaled by this ratio (days):', 3 * ratio)
print('Excludes periodic logging/checkpoints; current trainer and allocated GPU only.')
PY
