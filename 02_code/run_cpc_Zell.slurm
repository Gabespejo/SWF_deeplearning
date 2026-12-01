#!/bin/bash
#------------------------
#SBATCH --account=gratis
#------------------------
#SBATCH --partition=gpu-invest
#SBATCH --qos=job_gpu_preemptable

#SBATCH --job-name="Zell_cpc_cum"
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --output=/storage/homefs/ge24z347/SWF_deeplearning/04_logs/%x_%j.out
#SBATCH --error=/storage/homefs/ge24z347/SWF_deeplearning/04_logs/%x_%j.err

source /storage/homefs/ge24z347/mambaforge/etc/profile.d/conda.sh
conda activate SWF_dl || exit 1
echo "Python used: $(which python)"

cd /storage/homefs/ge24z347/SWF_deeplearning/02_code

python run_cpc_Zell.py \
  --nc_path  /storage/homefs/ge24z347/SWF_deeplearning/01_data/Combiprecip_input/CPC_22125_5.nc \
  --shp_path /storage/homefs/ge24z347/SWF_deeplearning/01_data/catchment/geo_ezgg_2km_ge.shp \
  --id_field objectid --id_value 11143 \
  --start 2022-05-05T12:05:00 --end 2022-05-05T22:00:00 \
  --stat mean --cumulative
