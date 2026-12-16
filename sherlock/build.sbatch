#!/bin/bash
# Compile decode_pair_plane on a compute node and run a small smoke test.
#SBATCH --job-name=plane_build
#SBATCH --partition=normal,vkhemani
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --output=/scratch/users/%u/sliding-toric/logs/build_%j.out

set -e
cd "$HOME/sliding-toric"
gcc --version | head -1
gcc -O3 -std=gnu99 -o decode_pair_plane decode_pair_plane.c -lm
./decode_pair_plane 0.75 4 50 5000 1 256 | awk '{n++; ok += ($1 == 0); t += $2} END {print "smoke test: annihilated", ok, "/", n, " mean T", t / n}'
