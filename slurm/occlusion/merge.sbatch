#!/usr/bin/env bash
#SBATCH --job-name=cra-occ-merge
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# CPU merge of one model:  sbatch [CPU flags] slurm/occlusion/merge.sbatch MODEL NUM_SHARDS [merge flags...]
# (No comparison with published POPE accuracy here: these are different, partly covered images.)
source slurm/common.sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
M=$1; N=$2; shift 2
python -m cra.runner.merge --exp configs/occlusion.yaml --model "$M" --num-shards "$N" \
  --data-dir "${CRA_DATA_DIR:-$PWD/data}/occlusion" "$@"
