#!/bin/bash
# Experiment 2 (decode_pair_plane init 2): two e1 anyons joined by type-1 flux, at the
# high velocities where they random-walk.  Uses the build with the current-activity
# span (a drifting pair is no longer cut off) and dead-cell compaction.
# Per velocity, 13 tasks: sep 64 in 10 chunks of 10 trials, sep 32 in 2 chunks of 50,
# and one task running seps 2, 4, 8, 16 with 100 trials each.  6 velocities = 78 tasks.
# Output: $SCRATCH/sliding-toric/e1pair_v3/v{v}_s{sep}_c{chunk}.txt
#   columns: outcome time width height peak_active
# Submit after build.sbatch (BIN=decode_pair_plane_v3) with --dependency=afterok:<id>.
#SBATCH --job-name=e1pair
#SBATCH --partition=normal,vkhemani
#SBATCH --array=0-77
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/users/%u/sliding-toric/logs/e1pair_v3_%A_%a.out

VS=(0.8 0.9 1 1.25 1.5 2)
i=$SLURM_ARRAY_TASK_ID
v=${VS[$(( i / 13 ))]}
k=$(( i % 13 ))
OUT=$SCRATCH/sliding-toric/e1pair_v3
mkdir -p "$OUT"
BIN=$HOME/sliding-toric/decode_pair_plane_v3

run() {   # sep chunk trials
    seed=$(echo "e1v3 $v $1 $2" | cksum | cut -d' ' -f1)
    echo "v=$v sep=$1 chunk=$2 trials=$3 start $(date +%T)"
    "$BIN" "$v" "$1" "$3" 100000 "$seed" 4096 0 2 > "$OUT/v${v}_s${1}_c${2}.txt"
}
if [ $k -lt 10 ]; then run 64 $k 10
elif [ $k -lt 12 ]; then run 32 $(( k - 10 )) 50
else for s in 2 4 8 16; do run $s 0 100; done
fi
echo "done $(date +%T)"
