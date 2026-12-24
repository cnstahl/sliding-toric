#!/bin/bash
# Decoding milestones of an e1e2e3 composite pair with flux pushing under the TWO-LOW rule
# (BIN=decode_pair_plane_2low, built with CFLAGS=-DFLUX_RULE=2): decode_pair_plane init 0,
# dtcheck 0.25, tmax 200 sep, wmax 4096, at (v_a, v_f) = (1.5, 1) and (2, 1.5), both inside
# the two-low decoding window.  Per point 10 tasks: seps 8, 16, 32, 64 (100 trials each, one
# task), 128 (2 x 30), 256 (3 x 10), 512 (4 x 5).
# Output: $SCRATCH/sliding-toric/milestones_push_2low/va{va}_vf{vf}_s{sep}_c{chunk}.txt
#   columns: outcome time width height peak M1 M2 M3 M4 span_e1 span_perp
#SBATCH --job-name=mile_2low
#SBATCH --partition=normal,vkhemani
#SBATCH --array=0-19
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/users/%u/sliding-toric/logs/mile_2low_%A_%a.out

POINTS=("1.5 1" "2 1.5")
# per-point task list: "seps trials chunk"
TASKS=("8,16,32,64 100 0" "128 30 0" "128 30 1" "256 10 0" "256 10 1" "256 10 2"
       "512 5 0" "512 5 1" "512 5 2" "512 5 3")
i=$SLURM_ARRAY_TASK_ID
set -- ${POINTS[$(( i / 10 ))]}; va=$1; vf=$2
set -- ${TASKS[$(( i % 10 ))]}; seps=$1; ntr=$2; c=$3
OUT=$SCRATCH/sliding-toric/milestones_push_2low
mkdir -p "$OUT"
BIN=$HOME/sliding-toric/decode_pair_plane_2low

for s in ${seps//,/ }; do
    seed=$(echo "mile2low $va $vf $s $c" | cksum | cut -d' ' -f1)
    f=$OUT/va${va}_vf${vf}_s${s}_c${c}
    echo "va=$va vf=$vf sep=$s chunk=$c trials=$ntr start $(date +%T)"
    "$BIN" "$va" "$s" "$ntr" $(( 200 * s )) "$seed" 4096 0.25 0 "$vf" > "$f.tmp" && mv "$f.tmp" "$f.txt"
done
echo "done $(date +%T)"
