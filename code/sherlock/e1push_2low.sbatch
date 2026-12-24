#!/bin/bash
# Experiment 2 with flux pushing under the TWO-LOW flux rule (build with
# CFLAGS=-DFLUX_RULE=2, BIN=decode_pair_plane_2low): e1 pair (decode_pair_plane init 2),
# rotated lattice of report e62359a, each colour slid at rate v_f per hexagon when >= 2 of
# its three -e_i side edges carry its flux.  The grid spans both failure regions: flux too
# slow (anyons outrun the string, v_f < ~0.67 (v_a - 1)) and flux too fast (the string's
# middle outruns the anyons and the legs grow without bound, v_f > ~1.5-2.5).
# 9 v_a x 13 v_f = 117 cells, one per task; per cell seps 16, 32, 64 (100 trials),
# 128 (50), 256 (20), tmax = 50 sep, wmax 1024 (runaways overflow quickly).
# Output: $SCRATCH/sliding-toric/e1push_2low/va{va}_vf{vf}_s{sep}.txt
#   columns: outcome time width height peak_active span_e1 span_perp
#SBATCH --job-name=e1push_2low
#SBATCH --partition=normal,vkhemani
#SBATCH --array=0-116
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/users/%u/sliding-toric/logs/e1push_2low_%A_%a.out

VA=(0 0.5 1 1.25 1.5 2 2.5 3 4)
VF=(0.05 0.1 0.2 0.35 0.5 0.75 1 1.25 1.5 2 2.5 3 5)
i=$SLURM_ARRAY_TASK_ID
va=${VA[$(( i / 13 ))]}
vf=${VF[$(( i % 13 ))]}
OUT=$SCRATCH/sliding-toric/e1push_2low
mkdir -p "$OUT"
BIN=$HOME/sliding-toric/decode_pair_plane_2low

for st in "16 100" "32 100" "64 100" "128 50" "256 20"; do
    set -- $st
    seed=$(echo "e1push2low $va $vf $1" | cksum | cut -d' ' -f1)
    echo "va=$va vf=$vf sep=$1 trials=$2 start $(date +%T)"
    "$BIN" "$va" "$1" "$2" $(( 50 * $1 )) "$seed" 1024 0 2 "$vf" > "$OUT/va${va}_vf${vf}_s${1}.tmp" \
        && mv "$OUT/va${va}_vf${vf}_s${1}.tmp" "$OUT/va${va}_vf${vf}_s${1}.txt"
done
echo "done $(date +%T)"
