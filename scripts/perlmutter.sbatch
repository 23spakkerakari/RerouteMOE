#!/bin/bash
# Submit from the repository root:
#     sbatch -A <your_account> scripts/perlmutter.sbatch [config] [run-name]
# One exclusive GPU node = 4x A100 (40 GB). For the 80 GB nodes use: -C "gpu&hbm80g"
#SBATCH -J reroute-moe
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 32
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out
# NOTE: the logs/ directory must exist before submitting (mkdir -p logs).

set -euo pipefail

CONFIG="${1:-configs/qwen_moe.yaml}"
NAME="${2:-$(basename "$CONFIG" .yaml)-$SLURM_JOB_ID}"
ENV_DIR="${ENV_DIR:-$SCRATCH/reroute-moe/venv}"
export HF_HOME="${HF_HOME:-$SCRATCH/hf}"
export HF_HUB_OFFLINE=1            # model was fetched by setup_perlmutter.sh
export TOKENIZERS_PARALLELISM=false

module load "${PYTORCH_MODULE:-pytorch}"
source "$ENV_DIR/bin/activate"

nvidia-smi --query-gpu=index,name,memory.total --format=csv
srun python scripts/gpu_test.py
srun python run_experiment.py --config "$CONFIG" --name "$NAME"
