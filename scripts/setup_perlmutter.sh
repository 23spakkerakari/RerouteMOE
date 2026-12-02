#!/bin/bash
# One-time environment setup on a Perlmutter login node:
#     bash scripts/setup_perlmutter.sh
# Creates a venv on top of NERSC's pytorch module and pre-downloads the model
# into $SCRATCH so the batch job does not spend its walltime downloading.
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen1.5-MoE-A2.7B}"
ENV_DIR="${ENV_DIR:-$SCRATCH/reroute-moe/venv}"
export HF_HOME="${HF_HOME:-$SCRATCH/hf}"

# `module avail pytorch` lists the versions; override with PYTORCH_MODULE=pytorch/<version>.
module load "${PYTORCH_MODULE:-pytorch}"

python -m venv --system-site-packages "$ENV_DIR"
source "$ENV_DIR/bin/activate"
pip install --upgrade pip
pip install -r requirements.txt

python - <<EOF
from huggingface_hub import snapshot_download
print("downloaded to", snapshot_download("$MODEL"))
EOF

echo "Done. Submit with: sbatch -A <your_account> scripts/perlmutter.sbatch"
