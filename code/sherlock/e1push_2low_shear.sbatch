#!/bin/bash
# Two-low e1push (as e1push_2low.sbatch) on a grid that is regular in the sheared coordinates
# x = v_a, y = 1.5 v_f - v_a, so the predicted window edges are y = -1 and y = +1.
# v_a = 0, 0.25, ..., 4 and y = -2, -1.75, ..., 2; v_f = (y + v_a)/1.5, points with v_f <= 0
# dropped -> 244 cells, one per task.  Seps 16, 32, 64 (100 trials), 128 (50), 256 (20),
# tmax = 50 sep, wmax 1024.  Previous grid: longest task 36 min.
# Output: $SCRATCH/sliding-toric/e1push_2low_shear/va{va}_y{y}_s{sep}.txt  (v_f in header-free file
#   name is recomputed from va, y)   columns: outcome time width height peak_active span_e1 span_perp
#SBATCH --job-name=e1push_2low_sh
#SBATCH --partition=normal,vkhemani
#SBATCH --array=0-243
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/users/%u/sliding-toric/logs/e1push_2low_sh_%A_%a.out

PTS=($(awk 'BEGIN{for(a=0;a<=16;a++)for(b=-8;b<=8;b++)if(a+b>0)printf "%g,%g ",a/4,b/4}'))
i=$SLURM_ARRAY_TASK_ID
IFS=, read va y <<< "${PTS[$i]}"
vf=$(awk -v a="$va" -v y="$y" 'BEGIN{printf "%.6g", (a+y)/1.5}')
OUT=$SCRATCH/sliding-toric/e1push_2low_shear
mkdir -p "$OUT"
BIN=$HOME/sliding-toric/decode_pair_plane_2low

for st in "16 100" "32 100" "64 100" "128 50" "256 20"; do
    set -- $st
    seed=$(echo "e1push2lowshear $va $y $1" | cksum | cut -d' ' -f1)
    f="$OUT/va${va}_y${y}_s${1}"
    echo "va=$va y=$y vf=$vf sep=$1 trials=$2 start $(date +%T)"
    "$BIN" "$va" "$1" "$2" $(( 50 * $1 )) "$seed" 1024 0 2 "$vf" > "$f.tmp" && mv "$f.tmp" "$f.txt"
done
echo "done $(date +%T)"
