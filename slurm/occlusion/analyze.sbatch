#!/usr/bin/env bash
#SBATCH --job-name=cra-occ-analysis
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
# CPU only:  sbatch [CPU flags] slurm/occlusion/analyze.sbatch MODEL...
source slurm/common.sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
for M in "$@"; do python -m cra.occlusion.analyze --model "$M"; done
python -m cra.occlusion.analyze --decide
