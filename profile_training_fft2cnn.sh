#!/bin/bash
#SBATCH --job-name=fft2-profile
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --partition=earth-5
#SBATCH --constraint=rhel8
#SBATCH --mem=64G
#SBATCH --output=fft2-profile-%j.log

# Submit from repository root: sbatch profile_training_fft2cnn.sh
set -eo pipefail
. ./load_encainca_env.sh
module load cuda/11.6.2
export MODEL=original INFER_PHASE=false
export JULIA_DEPOT_PATH=/cfs/earth/scratch/ulzg/.julia
export JULIA_NUM_GC_THREADS=1 PYTHON_JULIACALL_HANDLE_SIGNALS=yes
export TF_ENABLE_ONEDNN_OPTS=0
export MPLCONFIGDIR=/cfs/earth/scratch/ulzg/.cache/matplotlib
mkdir -p "$MPLCONFIGDIR"
profile_dir="$(pwd)/output/training_pipeline_profile/job_${SLURM_JOB_ID}"
mkdir -p "$profile_dir"
hostname
nvidia-smi
git rev-parse HEAD > "$profile_dir/repository_commit.txt"
cp profile_training_fft2cnn.py profile_training_fft2cnn.sh "$profile_dir/"
# Keep the same 16-CPU allocation and affinity for every configuration;
# vary only the number of Julia worker threads. Never run cases concurrently.
for threads in 1 2 4 8 16; do
    export JULIA_NUM_THREADS="$threads"
    for dt in 0.1 0.025 0.01; do
        srun --cpu-bind=cores python -u profile_training_fft2cnn.py \
            --dt "$dt" --batch-size 300 --warmup 2 --repeats 7 \
            --output "$profile_dir/dt${dt}_threads${threads}.json"
    done
done
python profile_training_fft2cnn.py --summarize "$profile_dir"
