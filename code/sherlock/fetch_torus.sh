#!/bin/bash
# Pull the Sherlock torus-decoder runs (torus.sbatch) and merge chunks:
#   $SCRATCH/sliding-toric/torus/va{va}_vf{vf}_L{L}_p{p}_c{c}.txt -> data/torus_sherlock/va{va}_vf{vf}_L{L}_p{p}.txt
# Only finished chunks (.txt, not .tmp) are pulled.
# Usage: code/sherlock/fetch_torus.sh [subdir]   (default torus; torus_bw -> data/torus_bw_sherlock)
set -e
cd "$(dirname "$0")/../.."
SUB=${1:-torus}
R=sherlock:/scratch/users/cstahl/sliding-toric/$SUB
RAW=data/raw_${SUB}_sherlock; DST=data/${SUB}_sherlock
mkdir -p "$RAW" "$DST"
rsync -a -e "ssh -o BatchMode=yes" --include='*.txt' --exclude='*' "$R/" "$RAW/"
rm -f "$DST"/*.txt
for f in "$RAW"/*_c*.txt; do b=$(basename "$f"); echo "${b%_c*.txt}"; done | sort -u |
while read k; do cat "$RAW"/${k}_c*.txt > "$DST/$k.txt"; done
ls "$DST" | wc -l
