#!/bin/bash
# Offline torus decoder (decode_torus.c) at v_a^0 = 1.5, v_f^0 = 1: i.i.d. X^i errors at rate p,
# dynamics until no anyons remain, success = all six sector parities even.
# Work list: torus_tasks.txt (from make_torus_tasks.py), one line per array task, items
# "L,p,chunk,ntrials" run in turn; packed to ~25 min per task at local-Mac speed.
# Trials per p: 20000 (L <= 32), 10000 (48, 64), 5000 (96), 2000 (128);
# p = 0.02 0.03 0.04 0.045 0.05 0.055 0.06 0.065 0.07 0.08 0.10.  tmax 20000.
# Output: $SCRATCH/sliding-toric/torus/va1.5_vf1_L{L}_p{p}_c{c}.txt
#   columns: outcome t n_err n_flux_left bits  (outcome 0 trivial, 1 nontrivial, 2 timeout)
# Binary: $HOME/sliding-toric/decode_torus, built by torus_build.sbatch.
# Options via --export=ALL,...: FLAGS (e.g. -bw for the backward-vertex rule), OUTDIR (subdirectory of
# $SCRATCH/sliding-toric, default torus), TASKS (work list file, default torus_tasks.txt), SEEDTAG (appended
# to the seed string so a new run at an old (L, p, chunk) gets fresh errors; default empty).  Seeds depend
# only on (va, vf, L, p, chunk); trials within a chunk share one random stream, so runs with and
# without -bw are independent samples (only the first trial of a chunk sees the same errors).
# Submit: sbatch --array=0-$(( $(wc -l < torus_tasks.txt) - 1 )) --dependency=afterok:<build> torus.sbatch
#SBATCH --job-name=torus
#SBATCH --partition=normal,vkhemani
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/users/%u/sliding-toric/logs/torus_%A_%a.out

VA=1.5; VF=1
OUT=$SCRATCH/sliding-toric/${OUTDIR:-torus}
mkdir -p "$OUT"
line=$(sed -n "$(( SLURM_ARRAY_TASK_ID + 1 ))p" "$HOME/sliding-toric/${TASKS:-torus_tasks.txt}")
for it in $line; do
    IFS=, read L p c n <<< "$it"
    f="$OUT/va${VA}_vf${VF}_L${L}_p${p}_c${c}"
    [ -f "$f.txt" ] && { echo "exists: $f.txt"; continue; }
    seed=$(echo "torus $VA $VF $L $p $c$SEEDTAG" | cksum | cut -d' ' -f1)
    echo "L=$L p=$p chunk=$c trials=$n seed=$seed start $(date +%T)"
    "$HOME/sliding-toric/decode_torus" $FLAGS "$L" "$VA" "$VF" "$p" "$n" 20000 "$seed" > "$f.tmp" && mv "$f.tmp" "$f.txt"
done
echo "done $(date +%T)"
