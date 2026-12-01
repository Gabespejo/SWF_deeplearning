#!/bin/bash
# General flood prediction job (inference only, 1 GPU).
# Usage (from 02_code):   sbatch predict_flood.sh Bellinzona_2021_08_07.cfg
#SBATCH --account=gratis
#SBATCH --partition=gpu-invest
#SBATCH --qos=job_gpu_preemptable
#SBATCH --job-name=flood_predict
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --output=/storage/homefs/ge24z347/SWF_deeplearning/04_logs/%x_%j.out
#SBATCH --error=/storage/homefs/ge24z347/SWF_deeplearning/04_logs/%x_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=gabriela.espejogutierrez@unibe.ch

set -u
CODE_DIR="/storage/homefs/ge24z347/SWF_deeplearning/02_code"

# find the case file: as given, or in 02_code, or in 02_code/cases
CFG="${1:-}"
for c in "$CFG" "$CODE_DIR/$CFG" "$CODE_DIR/cases/$CFG"; do
    if [ -n "$CFG" ] && [ -f "$c" ]; then CFG=$(readlink -f "$c"); break; fi
done
if [ -z "$CFG" ] || [ ! -f "$CFG" ]; then
    echo "ERROR: case file not found. Use:  sbatch predict_flood.sh <case>.cfg   (got: '${1:-}')"
    exit 1
fi

# read the case file (Windows line endings removed automatically)
SUFFIX=""; PATCH_FILE=""; VAR="precip"; MODE="hourly"; EXTRA=""
source <(sed 's/\r$//' "$CFG")

echo "========== flood prediction '$PREFIX' ($MODE) started at $(date) =========="
echo "Case file: $CFG"
sed 's/\r$//' "$CFG"
mkdir -p "$OUT_DIR"
sed 's/\r$//' "$CFG" > "$OUT_DIR/$(basename "$CFG")"

module purge
module load CUDA/12.2.0 || exit 1
module load cuDNN/8.9.2.26-CUDA-12.2.0 || exit 1
source /storage/homefs/ge24z347/mambaforge/etc/profile.d/conda.sh
conda activate SWF_dl || exit 1

nvidia-smi || true
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$CUDA_HOME"
cd "$CODE_DIR" || exit 1

ARGS=(--dem "$DEM" --weights "$WEIGHTS" --nc "$NC"
      --start "$START" --end "$END"
      --domain $DOMAIN --stats $STATS --mode "$MODE"
      --out_dir "$OUT_DIR" --prefix "$PREFIX" --suffix "$SUFFIX" --var "$VAR")
[ -n "$PATCH_FILE" ] && ARGS+=(--patch_file "$PATCH_FILE")

python -u predict_flood.py "${ARGS[@]}" $EXTRA
EXIT=$?

echo "Python exit code: $EXIT"
echo "========== flood prediction '$PREFIX' ended at $(date) =========="
exit "$EXIT"
