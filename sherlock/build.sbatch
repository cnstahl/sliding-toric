#!/bin/bash
# Compile decode_pair_plane on a compute node and run a small smoke test.
# The binary name can be changed with --export=ALL,BIN=<name>, so a rebuild does not
# replace a binary that running jobs still call; CFLAGS (e.g. -DFLUX_RULE=2) is passed to gcc.
#SBATCH --job-name=plane_build
#SBATCH --partition=normal,vkhemani
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --output=/scratch/users/%u/sliding-toric/logs/build_%j.out

set -e
cd "$HOME/sliding-toric"
gcc --version | head -1
BIN=${BIN:-decode_pair_plane}
gcc -O3 -std=gnu99 $CFLAGS -o "$BIN" decode_pair_plane.c -lm
./"$BIN" 0.75 4 50 5000 1 256 | awk '{n++; ok += ($1 == 0); t += $2} END {print "smoke test: annihilated", ok, "/", n, " mean T", t / n}'
