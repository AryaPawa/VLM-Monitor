#!/usr/bin/env bash
#SBATCH --job-name=cra-reuse
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# CPU: copy one model's committed chunks from one experiment into another (hard links where possible):
#   sbatch [CPU flags] slurm/single_gpu/reuse1.sbatch SRC_YAML DST_YAML MODEL
# Only cells whose outputs are identical in both experiments are copied (see cra/runner/reuse_cells.py).
source slurm/common.sh
python -m cra.runner.reuse_cells --src "$1" --dst "$2" --model "$3"
