#!/bin/bash
# Bellinzona_2m_sce training: up to 40 segments x 6 hours = 240 GPU-job hours (10 days).
# Uses 2 x RTX 4090 per segment; the next segment starts after the previous one ends.
#SBATCH --account=gratis
#SBATCH --partition=gpu-invest
#SBATCH --qos=job_gpu_preemptable
#SBATCH --job-name=Bellinzona_train
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=16G
#SBATCH --gres=gpu:rtx4090:2
#SBATCH --output=/storage/homefs/ge24z347/SWF_deeplearning/04_logs/%x_%j.out
#SBATCH --error=/storage/homefs/ge24z347/SWF_deeplearning/04_logs/%x_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=gabriela.espejogutierrez@unibe.ch

set -u

echo "========== Bellinzona SLURM job started at $(date) =========="
BASE_DIR="/storage/homefs/ge24z347/SWF_deeplearning"
CODE_DIR="$BASE_DIR/02_code"
TRAIN_SCRIPT="$CODE_DIR/train_Bellinzona_2m_sce.py"
DONE_FLAG="$BASE_DIR/04_logs/training_done_Bellinzona.flag"
SEGMENT_FILE="$BASE_DIR/04_logs/train_segment_count_Bellinzona.txt"
MAX_SEGMENTS=40  # 40 x 6h = 240h = 10 days of allocated runtime
TIME_PER_SEGMENT="06:00:00"

mkdir -p "$BASE_DIR/04_logs" "$BASE_DIR/03_models/checkpoints" "$BASE_DIR/03_models/final"

if [ -f "$DONE_FLAG" ]; then
    echo "Bellinzona already finished: $DONE_FLAG exists. Exiting."
    exit 0
fi
if [ ! -f "$TRAIN_SCRIPT" ]; then
    echo "ERROR: Missing training script: $TRAIN_SCRIPT"
    exit 1
fi

if [ -f "$SEGMENT_FILE" ]; then
    SEGMENT=$(cat "$SEGMENT_FILE")
else
    SEGMENT=0
fi
if ! [[ "$SEGMENT" =~ ^[0-9]+$ ]]; then
    echo "ERROR: Invalid segment counter in $SEGMENT_FILE"
    exit 1
fi
SEGMENT=$((SEGMENT + 1))
echo "$SEGMENT" > "$SEGMENT_FILE"
echo "Bellinzona segment $SEGMENT / $MAX_SEGMENTS ($TIME_PER_SEGMENT each)"
if [ "$SEGMENT" -gt "$MAX_SEGMENTS" ]; then
    echo "Maximum number of segments already reached; exiting."
    exit 1
fi

# Queue the successor before starting Python: Slurm may kill this shell at timeout.
NEXT_JOBID=""
if [ "$SEGMENT" -lt "$MAX_SEGMENTS" ]; then
    cd "$CODE_DIR" || exit 1
    NEXT_JOBID=$(sbatch --dependency="afterany:${SLURM_JOB_ID}" \
                        --parsable --time="$TIME_PER_SEGMENT" "$0") || {
        echo "ERROR: Failed to queue the next segment."
        exit 1
    }
    echo "Queued following segment, job ID: $NEXT_JOBID"
else
    echo "Last allowed segment: no successor queued."
fi

module purge
module load CUDA/12.2.0 || exit 1
module load cuDNN/8.9.2.26-CUDA-12.2.0 || exit 1
source /storage/homefs/ge24z347/mambaforge/etc/profile.d/conda.sh
conda activate SWF_dl || exit 1

nvidia-smi || true
python -c "
import tensorflow as tf
print('TensorFlow:', tf.__version__)
gpus = tf.config.list_physical_devices('GPU')
print('GPUs visible:', gpus)
if not gpus: raise SystemExit('No TensorFlow GPU available')
with tf.device('/GPU:0'):
    x = tf.random.normal((1000, 1000))
    print('GPU matmul OK:', tf.matmul(x, x).shape)
"
GPU_EXIT=$?
if [ "$GPU_EXIT" -ne 0 ]; then
    echo "ERROR: TensorFlow GPU test failed."
    if [ -n "$NEXT_JOBID" ]; then scancel "$NEXT_JOBID" 2>/dev/null || true; fi
    exit "$GPU_EXIT"
fi

cd "$CODE_DIR" || exit 1
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$CUDA_HOME"
echo "===== Bellinzona training segment $SEGMENT started at $(date) ====="
python train_Bellinzona_2m_sce.py
TRAIN_EXIT=$?
echo "Python exit code: $TRAIN_EXIT"

if [ -f "$DONE_FLAG" ]; then
    echo "Bellinzona training complete."
    if [ -n "$NEXT_JOBID" ]; then
        scancel "$NEXT_JOBID" 2>/dev/null || true
    fi
    rm -f "$SEGMENT_FILE"
elif [ "$TRAIN_EXIT" -ne 0 ]; then
    # Do not automatically repeat deterministic Python errors 128 times.
    # Slurm wall-time/preemption terminates the script before this section;
    # the pre-queued dependent job still takes over in those cases.
    echo "Training exited with an error: cancelling next segment. Inspect logs."
    if [ -n "$NEXT_JOBID" ]; then scancel "$NEXT_JOBID" 2>/dev/null || true; fi
elif [ -z "$NEXT_JOBID" ]; then
    echo "Maximum segments exhausted without completion. Check logs and checkpoints."
else
    echo "Training ended without done flag; successor $NEXT_JOBID will continue."
fi

echo "========== Bellinzona SLURM job ended at $(date) =========="
exit "$TRAIN_EXIT"
