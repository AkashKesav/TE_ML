#!/bin/bash
#SBATCH -N 1
#SBATCH --ntasks-per-node=48
#SBATCH --time=72:00:00
#SBATCH --job-name=dl_ensemble
#SBATCH --partition=standard
#SBATCH --output=job.%J.out
#SBATCH --error=job.%J.err

# =========================
# User-defined variables
# =========================
INPUT_FILE="dl_ensemble_main.py"
CONFIG_FILE="configs/high_accuracy.json"
LOG_FILE="dl_ensemble_log_complete.log"

# =========================
# Environment (optional)
# =========================
# module load cuda
# module load python
if ! command -v conda >/dev/null 2>&1; then
  echo "Conda not found in PATH. Load your module or update PATH."
  exit 1
fi
eval "$(conda shell.bash hook)"
conda activate /home/mm24r002/.conda/envs/hyperparameter

# =========================
# Run section
# =========================
cd $SLURM_SUBMIT_DIR

python ${INPUT_FILE} --config ${CONFIG_FILE} | tee ${LOG_FILE}
