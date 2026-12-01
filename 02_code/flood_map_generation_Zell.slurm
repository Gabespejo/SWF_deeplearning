#!/bin/bash
#------------------------
#SBATCH --account=gratis
#------------------------
#SBATCH --partition=epyc2
#SBATCH --qos=job_cpu_preemptable

#SBATCH --job-name="Zell_predict"
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --output=/storage/homefs/ge24z347/SWF_deeplearning/04_logs/%x_%j.out
#SBATCH --error=/storage/homefs/ge24z347/SWF_deeplearning/04_logs/%x_%j.err

#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=gabriela.espejogutierrez@unibe.ch

echo "========== SLURM job started at $(date) =========="

CODE_DIR="/storage/homefs/ge24z347/SWF_deeplearning/02_code"

module purge
source /storage/homefs/ge24z347/mambaforge/etc/profile.d/conda.sh
conda activate SWF_dl || exit 1

cd "$CODE_DIR" || { echo "ERROR: Directory not found: $CODE_DIR"; exit 1; }
python flood_map_generation_Zell.py "$@"

echo "========== SLURM job finished at $(date) =========="

