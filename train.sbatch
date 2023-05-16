#! /bin/bash
#SBATCH -c 12
#SBATCH --mem 64G
#SBATCH -p gpu
#SBATCH -t 48:00:00
#SBATCH -G  v100:1

source activate /scratch1/users/vvelaga/mambaforge/envs/new_env
module load cuda
python /scratch1/users/vvelaga/lab_work/torch-em-main/experiments/shallow2deep/em-mitochondria/train_mito_3d.py
