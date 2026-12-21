#!/bin/bash
# Fine-v, large-separation sweep of decode_pair_plane on Sherlock, rotated lattice of
# report e62359a with the three-edge flux slide at v_f = 0 (v_c = 1; build decode_pair_plane_r3).
# 15 velocities x 4 chunks = 60 array tasks; each task runs 250 trials at every
# separation, so cheap small-separation points ride along with the expensive ones.
# Output: $SCRATCH/sliding-toric/plane2_r3/v{v}_c{chunk}.txt, columns
#   sep outcome time width height peak_active
# Submit after build.sbatch with --dependency=afterok:<build job id>.
#SBATCH --job-name=plane_sweep
#SBATCH --partition=normal,vkhemani
#SBATCH --array=0-59
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/users/%u/sliding-toric/logs/plane_sweep_%A_%a.out

VS=(0.85 0.9 0.95 1 1.05 1.1 1.15 1.2 1.25 1.3 1.35 1.4 1.5 1.6 1.75)
SS=(4 8 12 16 24 32 48)
NCHUNK=4
TRIALS=250
TMAX=50000
WMAX=2048

i=$SLURM_ARRAY_TASK_ID
c=$(( i % NCHUNK ))
v=${VS[$(( i / NCHUNK ))]}
OUT=$SCRATCH/sliding-toric/plane2_r3
mkdir -p "$OUT"
f=$OUT/v${v}_c${c}.txt
: > "$f"
for s in "${SS[@]}"; do
    seed=$(echo "plane2r3 $v $s $c" | cksum | cut -d' ' -f1)
    "$HOME/sliding-toric/decode_pair_plane_r3" "$v" "$s" "$TRIALS" "$TMAX" "$seed" "$WMAX" | sed "s/^/$s /" >> "$f"
    echo "v=$v chunk=$c sep=$s done at $(date +%T)"
done
