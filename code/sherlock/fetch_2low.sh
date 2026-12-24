#!/bin/bash
# Pull the two-low (FLUX_RULE=2) Sherlock runs:
#   e1push_2low/va{va}_vf{vf}_s{s}.txt          -> data/e1push_2low/
#   milestones_push_2low/va{va}_vf{vf}_s{s}_c{c}.txt -> data/milestones_push_2low/va{va}_vf{vf}_s{s}.txt (chunks merged)
set -e
cd "$(dirname "$0")/../.."
R=sherlock:/scratch/users/cstahl/sliding-toric
mkdir -p data/raw_2low data/e1push_2low data/milestones_push_2low
for d in e1push_2low milestones_push_2low; do
    rsync -a -e "ssh -o BatchMode=yes" "$R/$d/" "data/raw_2low/$d/"
done
cp data/raw_2low/e1push_2low/*.txt data/e1push_2low/
for f in data/raw_2low/milestones_push_2low/*_c*.txt; do b=$(basename "$f"); echo "${b%_c*.txt}"; done | sort -u |
while read k; do cat data/raw_2low/milestones_push_2low/${k}_c*.txt > data/milestones_push_2low/$k.txt; done
# sheared grid (e1push_2low_shear.sbatch): va{va}_y{y}_s{s}.txt -> data/e1push_2low_shear/
mkdir -p data/e1push_2low_shear
rsync -a -e "ssh -o BatchMode=yes" "$R/e1push_2low_shear/" data/e1push_2low_shear/
