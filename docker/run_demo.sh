#!/bin/bash
# Short demo: 2 episodes per seed and map for each method, plus random actions.
set -e
out=$(mktemp -d)
for a in CCPPO CPPO PPO; do python docker/episodes.py --algorithm $a --episodes 2 --out "$out/$a.csv"; done
python docker/episodes.py --algorithm CCPPO --policy random --episodes 2 --out "$out/random.csv"
python docker/analyse.py --demo "$out"
