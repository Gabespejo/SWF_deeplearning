#!/bin/bash
#------------------------
#SBATCH --account=paygo
#SBATCH --wckey=giub_mobilab_gpu
#SBATCH --partition=gpu          # or gpu-invest if you prefer (see note below)

#SBATCH --job-name="Zell_train"
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=16G
#SBATCH --gres=gpu:rtx4090:2
#SBATCH --output=/storage/homefs/ge24z347/SWF_deeplearning/04_logs/%x_%j.out
#SBATCH --error=/storage/homefs/ge24z347/SWF_deeplearning/04_logs/%x_%j.err

## ---- EMAIL NOTIFICATION ----
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=gabriela.espejogutierrez@unibe.ch

## ---- EMAIL NOTIFICATION ----
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=gabriela.espejogutierrez@unibe.ch

echo "========== SLURM job started at $(date) =========="

BASE_DIR="/storage/homefs/ge24z347/SWF_deeplearning"
CODE_DIR="$BASE_DIR/02_code"
DONE_FLAG="$BASE_DIR/04_logs/training_done.flag"
SEGMENT_FILE="$BASE_DIR/04_logs/train_segment_count.txt"

# -----------------------------
# 1) Clean environment
# -----------------------------
echo "Purging modules..."
module purge

# -----------------------------
# 2) Load CUDA/cuDNN matching your TensorFlow build (TF 2.15.x <-> CUDA 12.2 / cuDNN 8.9)
# -----------------------------
echo "Loading CUDA/cuDNN modules..."
module load CUDA/12.2.0 || exit 1
module load cuDNN/8.9.2.26-CUDA-12.2.0 || exit 1

# -----------------------------
# 3) Activate environment
# -----------------------------
echo "Activating conda env: SWF_dl"
source /storage/homefs/ge24z347/mambaforge/etc/profile.d/conda.sh
conda activate SWF_dl || exit 1
echo

# -----------------------------
# 4) Verify GPU access
# -----------------------------
echo
echo "GPU info (driver level):"
nvidia-smi || true
echo

echo "Checking TensorFlow GPU visibility..."
python -c "
import tensorflow as tf
print('TF version:', tf.__version__)
print('Built with CUDA:', tf.test.is_built_with_cuda())
gpus = tf.config.list_physical_devices('GPU')
print('GPUs visible to TF:', gpus)
if not gpus:
    raise SystemExit('ERROR: TensorFlow does not see any GPU -- aborting job.')
with tf.device('/GPU:0'):
    a = tf.random.normal((1000,1000))
    b = tf.random.normal((1000,1000))
    c = tf.matmul(a, b)
print('GPU matmul test OK, shape:', c.shape)
"
if [ $? -ne 0 ]; then
    echo "ABORTING: TensorFlow GPU check failed."
    exit 1
fi
echo "TensorFlow GPU check passed."
echo

# -----------------------------
# 5) Track which segment of the chain this is (1st 24h run, 2nd, 3rd, or
#    the final short one)
# -----------------------------
if [ -f "$SEGMENT_FILE" ]; then
    SEGMENT=$(cat "$SEGMENT_FILE")
else
    SEGMENT=0
fi
SEGMENT=$((SEGMENT+1))
echo "$SEGMENT" > "$SEGMENT_FILE"
echo "This is training segment #$SEGMENT (of a planned 3x24h + 1x5h chain)"

# -----------------------------
# 6) Run the training script
# -----------------------------
echo
echo "===== Starting Zell training (segment $SEGMENT) at $(date) ====="
cd "$CODE_DIR" || { echo "ERROR: Directory not found: $CODE_DIR"; exit 1; }

rm -f "$DONE_FLAG"

python train_Zell.py
TRAIN_EXIT=$?

echo
echo "===== train_Zell.py (segment $SEGMENT) finished with exit code: $TRAIN_EXIT ====="
echo

# -----------------------------
# 7) Decide whether/how to resubmit
# -----------------------------
if [ -f "$DONE_FLAG" ]; then
    echo "Training finished after segment $SEGMENT -- not resubmitting."
    rm -f "$SEGMENT_FILE"
elif [ "$SEGMENT" -eq 1 ]; then
    echo "Segment 1 (24h) done, not converged -- submitting segment 2 (24h)."
    sbatch --time=24:00:00 train_Zell.slurm
elif [ "$SEGMENT" -eq 2 ]; then
    echo "Segment 2 (24h) done, not converged -- submitting segment 3 (24h)."
    sbatch --time=24:00:00 train_Zell.slurm
elif [ "$SEGMENT" -eq 3 ]; then
    echo "Segment 3 (24h) done, not converged -- submitting segment 4 (5h, final)."
    sbatch --time=05:00:00 train_Zell.slurm
else
    echo "Segment 4 (5h) done, still not converged after ~77h total."
    echo "Not resubmitting automatically. Check the checkpoint and val_loss"
    echo "history -- if it's still improving, manually resubmit with:"
    echo "  sbatch --time=XX:00:00 train_Zell.slurm"
    echo "If it's plateaued, something else may be wrong (data/lr/patience)."
fi

echo "To get resource usage later:"
echo "  sacct --job $SLURM_JOB_ID --format=JobID,JobName,ReqMem,MaxRSS,Elapsed,State,ExitCode"
echo
echo "========== SLURM job finished at $(date) =========="
exit $TRAIN_EXIT
