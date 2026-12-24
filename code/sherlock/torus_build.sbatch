#!/bin/bash
# Compile decode_torus on a compute node, run its homology self-test and a small timing run.
#SBATCH --job-name=torus_build
#SBATCH --partition=normal,vkhemani
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --output=/scratch/users/%u/sliding-toric/logs/torus_build_%j.out

set -e
cd "$HOME/sliding-toric"
gcc --version | head -1
gcc -O3 -std=gnu99 -o decode_torus decode_torus.c -lm
./decode_torus test 8 | tail -1
./decode_torus test 10 | tail -1
./decode_torus test 8 | grep -q "selftest OK"
./decode_torus test 10 | grep -q "selftest OK"
time ./decode_torus 48 1.5 1 0.06 20 20000 1 | awk '{n++; ok += ($1 == 0); t += $2} END {print "smoke test L=48 p=0.06: ok", ok, "/", n, " mean t", t / n}'
