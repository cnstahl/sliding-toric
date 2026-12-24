#!/bin/bash
# Run after a torus.sbatch array (submit with --dependency=afterany:<array> and sbatch --wait):
# merge its chunks into one file per (L, p) and fail if any array task did not complete.
# --export=ALL,ARRAY=<array job id>,OUTDIR=<subdir of $SCRATCH/sliding-toric>
# Output: $SCRATCH/sliding-toric/${OUTDIR}_merged/va{va}_vf{vf}_L{L}_p{p}.txt
#SBATCH --job-name=torus_merge
#SBATCH --partition=normal,vkhemani
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --output=/scratch/users/%u/sliding-toric/logs/torus_merge_%j.out

IN=$SCRATCH/sliding-toric/$OUTDIR
OUT=$SCRATCH/sliding-toric/${OUTDIR}_merged
mkdir -p "$OUT"
for k in $(ls "$IN" | grep '_c[0-9]*\.txt$' | sed 's/_c[0-9]*\.txt$//' | sort -u); do
    cat "$IN"/${k}_c*.txt > "$OUT/$k.txt"
done
echo "chunks: $(ls "$IN"/*_c*.txt | wc -l) finished, $(ls "$IN"/*.tmp 2>/dev/null | wc -l) unfinished; merged files: $(ls "$OUT" | wc -l)"
sacct -j "$ARRAY" -X -n -o State | sort | uniq -c
bad=$(sacct -j "$ARRAY" -X -n -o State | grep -vc COMPLETED)
[ "$bad" -eq 0 ] || { echo "$bad array tasks did not complete"; exit 1; }
