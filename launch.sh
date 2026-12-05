#!/bin/bash
# SLURM launcher for MareNostrum 5. Run from ~/HLE on alogin1.bsc.es:
#   sbatch -A <account> -q <queue> launch.sh -m src.finetune.train --config configs/smoke_test.yaml
#   sbatch -A <account> -q <queue> launch.sh -m src.finetune.train --config configs/task1.yaml --set model.name=BSC-LT/MrBERT
# Check your account and queues with `bsc_project list` and `bsc_queues`.
#
#SBATCH --job-name=propaganda
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --chdir=.
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

module purge
module load miniforge
module load cuda/12.6
source activate deepLearning

# transformers etc. are missing from deepLearning; installed by cluster/install_packages.sh
export PYTHONPATH="$HOME/HLE/pylibs${PYTHONPATH:+:$PYTHONPATH}"
# deepLearning also has TensorFlow (broken with this CUDA); make transformers use only PyTorch
export USE_TF=0 USE_FLAX=0 USE_TORCH=1
# MareNostrum 5 has no internet: models are read from ~/HLE/models (see cluster/sync_to_mn5.sh)
export HF_HUB_OFFLINE=1

# -u: unbuffered, so the log can be followed with `tail -f` while the job runs
/gpfs/apps/MN5/ACC/MINIFORGE/24.3.0-0/envs/deepLearning/bin/python -u "$@"
