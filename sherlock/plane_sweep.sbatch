#!/bin/bash
# Fine-v, large-separation sweep of decode_pair_plane on Sherlock.
# 15 velocities x 4 chunks = 60 array tasks; each task runs 250 trials at every
# separation, so cheap small-separation points ride along with the expensive ones.
# Output: $SCRATCH/sliding-toric/plane2/v{v}_c{chunk}.txt, columns
#   sep outcome time width height peak_active
# Submit after build.sbatch with --dependency=afterok:<build job id>.
#SBATCH --job-name=plane_sweep
#SBATCH --partition=normal,vkhemani
#SBATCH --array=0-59
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/users/%u/sliding-toric/logs/plane_sweep_%A_%a.out

VS=(0.6 0.625 0.65 0.675 0.7 0.725 0.75 0.775 0.8 0.825 0.85 0.875 0.9 0.925 0.95)
SS=(4 8 12 16 24 32 48)
NCHUNK=4
TRIALS=250
TMAX=50000
WMAX=2048

i=$SLURM_ARRAY_TASK_ID
c=$(( i % NCHUNK ))
v=${VS[$(( i / NCHUNK ))]}
OUT=$SCRATCH/sliding-toric/plane2
mkdir -p "$OUT"
f=$OUT/v${v}_c${c}.txt
: > "$f"
for s in "${SS[@]}"; do
    seed=$(echo "plane2 $v $s $c" | cksum | cut -d' ' -f1)
    "$HOME/sliding-toric/decode_pair_plane" "$v" "$s" "$TRIALS" "$TMAX" "$seed" "$WMAX" | sed "s/^/$s /" >> "$f"
    echo "v=$v chunk=$c sep=$s done at $(date +%T)"
done
