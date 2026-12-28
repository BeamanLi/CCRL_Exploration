#!/bin/bash
# Everything reported in the replication log, two processes at a time (1 to 1.5 hours on two cores).
# Finished parts are kept, so it can be stopped and started again with the same output directory.
set -e
out=${1:?output directory}
run() { # run <file> <command...>
  [ -s "$out/$1" ] || echo "f=$out/$1; $2 && mv \$f.part \$f"
}
par() { xargs -r -P2 -I{} bash -c '{}'; }
mark() { date >> "$out/time.txt"; cat /proc/loadavg >> "$out/time.txt"; }
mark
for a in CCPPO CPPO PPO; do
  run author_$a.txt "python docker/author_script.py --algorithm $a --device cpu > \$f.part 2>&1"
done | par
mark
{
  for a in CCPPO CPPO PPO; do run same_$a.csv "python docker/episodes.py --algorithm $a --out \$f.part"; done
  run random.csv "python docker/episodes.py --algorithm CCPPO --policy random --out \$f.part"
  for a in CCPPO CPPO PPO; do run greedy_$a.csv "python docker/episodes.py --algorithm $a --policy greedy --out \$f.part"; done
  for a in CCPPO CPPO PPO; do run fresh_$a.csv "python docker/episodes.py --algorithm $a --fresh --episodes 60 --out \$f.part"; done
} | par
mark
python docker/analyse.py "$out" | tee "$out/analysis.txt"
