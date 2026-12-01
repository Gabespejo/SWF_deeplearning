#!/bin/bash
#------------------------
#SBATCH --account=gratis
#------------------------
#SBATCH --partition=gpu-invest
#SBATCH --qos=job_gpu_preemptable

#SBATCH --job-name="Zell_train"
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=16G
#SBATCH --gres=gpu:rtx4090:2
#SBATCH --output=/storage/homefs/ge24z347/SWF_deeplearning/04_logs/%x_%j.out
#SBATCH --error=/storage/homefs/ge24z347/SWF_deeplearning/04_logs/%x_%j.err

## ---- EMAIL NOTIFICATION ----
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=gabriela.espejogutierrez@unibe.ch

echo "========== SLURM job started at $(date) =========="

BASE_DIR="/storage/homefs/ge24z347/SWF_deeplearning"
CODE_DIR="$BASE_DIR/02_code"
DONE_FLAG="$BASE_DIR/04_logs/training_done.flag"
SEGMENT_FILE="$BASE_DIR/04_logs/train_segment_count.txt"

# CHANGED: 16 segments x 6h = 96h total, comfortable margin over the ~78h
# you're planning for.
MAX_SEGMENTS=16
TIME_PER_SEGMENT="06:00:00"

# -----------------------------
# 0) If training already finished (a previous segment set the flag), do
#    nothing and exit immediately -- this covers the case where this job
#    was pre-queued (see step 2 below) but turned out not to be needed.
# -----------------------------
if [ -f "$DONE_FLAG" ]; then
    echo "Training already finished (flag found) -- nothing to do, exiting."
    exit 0
fi

# -----------------------------
# 1) Track which segment of the chain this is
# -----------------------------
if [ -f "$SEGMENT_FILE" ]; then
    SEGMENT=$(cat "$SEGMENT_FILE")
else
    SEGMENT=0
fi
SEGMENT=$((SEGMENT+1))
echo "$SEGMENT" > "$SEGMENT_FILE"
echo "This is training segment #$SEGMENT of max $MAX_SEGMENTS (${TIME_PER_SEGMENT} each, ~$((MAX_SEGMENTS*6))h total)"

# -----------------------------
# 2) CHANGED (the actual fix): queue the NEXT segment right NOW, before
#    training even starts, using --dependency=afterany so Slurm starts it
#    automatically once THIS job ends for ANY reason (finished normally,
#    crashed, or killed by the time limit). This is what was missing before
#    -- the old resubmit logic lived at the end of the script, and Slurm
#    kills the whole script (including that trailing logic) when it hits
#    the time limit, so it never ran.
NEXT_JOBID=""
if [ "$SEGMENT" -lt "$MAX_SEGMENTS" ]; then
    cd "$CODE_DIR" || exit 1
    NEXT_JOBID=$(sbatch --dependency=afterany:$SLURM_JOB_ID --parsable --time=$TIME_PER_SEGMENT "$0")
    echo "Pre-queued segment $((SEGMENT+1)) as job $NEXT_JOBID (starts automatically after this one ends, no matter how)."
else
    echo "This is the last allowed segment ($MAX_SEGMENTS) -- not pre-queuing a next one."
fi

# -----------------------------
# 3) Clean environment
# -----------------------------
echo "Purging modules..."
module purge

# -----------------------------
# 4) Load CUDA/cuDNN matching your TensorFlow build (TF 2.15.x <-> CUDA 12.2 / cuDNN 8.9)
# -----------------------------
echo "Loading CUDA/cuDNN modules..."
module load CUDA/12.2.0 || exit 1
module load cuDNN/8.9.2.26-CUDA-12.2.0 || exit 1

# -----------------------------
# 5) Activate environment
# -----------------------------
echo "Activating conda env: SWF_dl"
source /storage/homefs/ge24z347/mambaforge/etc/profile.d/conda.sh
conda activate SWF_dl || exit 1
echo

# -----------------------------
# 6) Verify GPU access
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
# 7) Run the training script
# -----------------------------
echo
echo "===== Starting Zell training (segment $SEGMENT) at $(date) ====="
cd "$CODE_DIR" || { echo "ERROR: Directory not found: $CODE_DIR"; exit 1; }

# CHANGED: tell XLA where to find libdevice.10.bc (fixes "libdevice not found" error)
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$CUDA_HOME"
echo "XLA_FLAGS: $XLA_FLAGS"

python train_Zell.py
TRAIN_EXIT=$?

echo
echo "===== train_Zell.py (segment $SEGMENT) finished with exit code: $TRAIN_EXIT ====="
echo

# -----------------------------
# 8) If training genuinely finished, cancel the pre-queued next segment so
#    it doesn't run needlessly (purely optional cleanup).
# -----------------------------
if [ -f "$DONE_FLAG" ]; then
    echo "Training finished after segment $SEGMENT."
    if [ -n "$NEXT_JOBID" ]; then
        echo "Cancelling the pre-queued (now unneeded) segment $((SEGMENT+1)): job $NEXT_JOBID"
        scancel "$NEXT_JOBID" 2>/dev/null || true
    fi
    rm -f "$SEGMENT_FILE"
elif [ -z "$NEXT_JOBID" ]; then
    echo "No next segment was queued (reached MAX_SEGMENTS=$MAX_SEGMENTS) and training still not finished."
    echo "Check the checkpoint and val_loss history -- if still improving, manually submit more:"
    echo "  sbatch --time=XX:00:00 $0"
else
    echo "Training not finished yet -- segment $((SEGMENT+1)) (job $NEXT_JOBID) will pick up from the checkpoint."
fi

echo "To get resource usage later:"
echo "  sacct --job $SLURM_JOB_ID --format=JobID,JobName,ReqMem,MaxRSS,Elapsed,State,ExitCode"
echo
echo "========== SLURM job finished at $(date) =========="
exit $TRAIN_EXIT
