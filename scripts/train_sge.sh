#!/bin/bash
# Example job for an SGE cluster. Edit the queue, GPU count, environment and paths.
#$ -N iris-pad
#$ -q gpu
#$ -l gpu=4
#$ -cwd
#$ -j y
#$ -o logs/

set -e
mkdir -p logs
conda activate iris-pad

python -u scripts/train.py \
    --metadata data/metadata.csv \
    --data-root data \
    --circle-weights weights/circle_model.pth \
    --loss focal --lr 3e-4 --patience 12 --amp \
    --output checkpoints/focal.pt
