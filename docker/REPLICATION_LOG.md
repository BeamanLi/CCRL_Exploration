---
venue: IROS
year: 2023
repo: BeamanLi__CCRL_Exploration
url: https://github.com/BeamanLi/CCRL_Exploration
commit: 89aeac6
paper: "Autonomous Exploration and Mapping for Mobile Robots via Cumulative Curriculum Reinforcement Learning"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/ (author_script.py, episodes.py, analyse.py, run_demo.sh, run_full.sh, paper_fig5.csv, criterion.txt)
base_image: python:3.7-slim-bookworm
gpu_required: "no"
data: bundled (5 test maps, 15 trained policies)
demo: 2 episodes per trained seed and test map for CCPPO, CPPO and PPO, plus random actions, with the exploration rate recomputed from the true map
run_command: docker build -t osrr/beamanli__ccrl_exploration:demo . && docker run --rm --init osrr/beamanli__ccrl_exploration:demo
result: success
result_detail: "Fig. 5 reproduced with the released policies: 30 of 30 values within sampling noise; mean rate over the 5 maps CCPPO 0.968, PPO 0.958, CPPO 0.934 (paper 0.979, 0.955, 0.941); mean steps to 0.95 107, 119, 118 (paper 107, 116, 119); CCPPO best on 4 of 5 maps in each metric (paper 5 of 5); training (Table I, Fig. 4) not tested"
fixes: "policies saved from cuda:1 and loaded without map_location: torch.load given map_location=cpu from outside; opencv, matplotlib and seaborn missing from the README"
image_size: 1.15 GB
build_minutes: 4
work_minutes: 88
date: "2026-12-28"
---

## Summary
The released policies and evaluation script reproduce Fig. 5 (zero-shot generalisation to five test maps). All 30 mean
values agree within the tolerance written before the runs, and CCPPO is the best method overall. The advantage also holds
on 1500 new episodes per method. The step count of the paper leaves out the episodes that never reach 0.95; counting them
makes the advantage of CCPPO larger, not smaller. Nothing was trained, so Table I and Fig. 4 are not tested.

## Repository
A grid simulator (gym), a small discrete PPO network, three training scripts, 15 policies (3 methods x 5 seeds) and
`train/evaluate_multi_seeds.py`, which is the protocol of Fig. 5: 20 episodes for each of 5 seeds on each test map.

## Steps
1. Fig. 5 was read from the PDF: bars and error bars are vector paths (error below 0.001 in rate, 0.1 in steps).
2. `docker/criterion.txt` was written before the first run. Tolerance: 2.5 standard errors of the difference between two
   sets of 100 episodes, from the paper's own standard deviations, with a floor of 0.01 in rate.
3. The script alone stops on this machine: `RuntimeError: Attempting to deserialize object on a CUDA device`. 13 of 15
   policies are tagged `cuda:1`, so it needs two GPUs. `docker/author_script.py` runs the unmodified script with
   `torch.load(map_location="cpu")`. The random numbers of the CPU differ from those of a GPU, so the episodes are not
   the authors' episodes and only the statistics can agree.
4. `docker/episodes.py` wraps the environment inside the authors' `Evaluator`, stores the poses and recomputes the
   explored fraction from the true map with separate ray casting: no difference in 8000 episodes. The same seeds give the
   same mean rates as the authors' script on all 15 method-map pairs.
5. Two restarts of the full run, without changes to criterion or settings: a missing `uptime` command, and a time limit of
   58 minutes set by us, which cut the last part (new PPO episodes). That part was run again from the start.

## Result
Authors' script, ours / paper. Steps are the mean over the episodes that reached 0.95.

| Map | Rate CCPPO | Rate CPPO | Rate PPO | Steps CCPPO | Steps CPPO | Steps PPO |
|---|---|---|---|---|---|---|
| L1 | 0.989 / 0.992 | 0.958 / 0.974 | 0.964 / 0.974 | 83 / 83 | 102 / 99 | 112 / 103 |
| L2 | 0.985 / 0.994 | 0.958 / 0.961 | 0.990 / 0.988 | 63 / 65 | 75 / 76 | 80 / 77 |
| L3 | 0.993 / 0.992 | 0.961 / 0.961 | 0.987 / 0.976 | 108 / 102 | 114 / 127 | 111 / 115 |
| L4 | 0.920 / 0.954 | 0.869 / 0.868 | 0.915 / 0.916 | 143 / 150 | 155 / 157 | 159 / 150 |
| L5 | 0.953 / 0.963 | 0.922 / 0.939 | 0.935 / 0.921 | 140 / 134 | 143 / 135 | 130 / 136 |

- Order: PPO is ahead of CCPPO in rate on L2 (0.990 / 0.985) and in steps on L5 (130 / 140). With 300 new episodes per map
  CCPPO has the highest rate on all five. CPPO has the lowest rate on all five here (in Fig. 5 on L2 to L4; on L5 it is PPO),
  and the lowest overall, as the paper says.
- Two CCPPO rates are close to the limit: L4 (0.034 low, tolerance 0.035) and L2 (0.009 low, inside only because of the
  floor of 0.01; without the floor 29 of 30 agree). The mean CCPPO rate is about 0.010 below the paper in both our sets
  (0.968 and 0.969 against 0.979, about 3 standard errors), mostly from L4 and L5. The cause was not found.
- Episodes that reached 0.95, of 500: CCPPO 434, PPO 421, CPPO 375. On L4 only 66, 73 and 59 of 100.
- Most episodes end at the 300-step limit (CCPPO 294, PPO 315, CPPO 375 of 500); collisions 15, 13, 17.
- Random actions: rate 0.307, all 500 episodes end in a collision, none reaches 0.95.

New episodes (60 per seed and map, other random seeds), 95 % interval with the five trained seeds as the unit:

| | CCPPO | CPPO | PPO | CCPPO - CPPO | CCPPO - PPO |
|---|---|---|---|---|---|
| Rate | 0.969 | 0.931 | 0.949 | +0.038 +- 0.006 | +0.020 +- 0.012 |
| Reached 0.95 | 89 % | 73 % | 80 % | +16 +- 4 points | +9 +- 7 points |
| Steps, failures counted as 300 | 127 | 163 | 148 | -36 +- 9 | -22 +- 14 |

Greedy (argmax) actions are worse than sampled ones: rate 0.888, 0.828, 0.869 for CCPPO, CPPO, PPO (500 episodes each),
and 63, 49 and 58 % reach 0.95. The policies need the sampling, which is what the authors' script does.

Demo output:
```
CCPPO   n=  50 rate=0.950 steps95=  97.5 reached=  39 ... complete=19 limit=29 collision=2
random  n=  50 rate=0.343 steps95=   nan reached=   0 ... complete=0 limit=0 collision=50
[demo] RESULT: PASS
```

## How to reproduce
```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/BeamanLi__CCRL_Exploration.git
cd BeamanLi__CCRL_Exploration
docker build -t osrr/beamanli__ccrl_exploration:demo .
docker run --rm --init osrr/beamanli__ccrl_exploration:demo              # 2 minutes
docker run --rm --init osrr/beamanli__ccrl_exploration:demo \
  python docker/author_script.py --algorithm CCPPO --device cpu          # Fig. 5, also CPPO and PPO
mkdir -p out && chmod 777 out                                            # everything above, 1 to 1.5 hours, resumable
docker run --rm --init -v "$PWD/out:/out" osrr/beamanli__ccrl_exploration:demo bash docker/run_full.sh /out
```

## Limitations / notes
- Not tested: training, so neither Table I (sample efficiency) nor Fig. 4 (forgetting). That the policies come from the
  training described in the paper is taken from their names.
- The authors' script reports steps without saying how many episodes they cover (59 to 96 of 100 here).
- No GPU was used. The machine was shared (load 0.7 to 3); no timing is compared with the paper.

## Reviewer note (2026-12-28)
The 30 of 30 count, all method means, the numbers that reach 0.95 and the differences were recomputed from the raw output with separate code and agree; the criterion file is unchanged since before the first run. The intervals treat the five trainings of each method as independent samples (t, 4 degrees of freedom). Paired by seed number instead, the rate advantage over PPO is +0.020 +- 0.017 and the share that reaches 0.95 is +9 +- 9 points, so the advantage over PPO is less certain than the one over CPPO.

## Test of this branch (2026-12-28)
- The image was built again without cache on a second computer (1.5 minutes, 1.15 GB) and everything was repeated: the demo
  and the full run (58 minutes with 2 cores, on a shared machine with a load of about 10, no GPU). The demo ends with `PASS`.
- Every number of this log was obtained again, to all digits given here: the 30 values of Fig. 5, the ends of the episodes,
  the random and greedy actions, and the new episodes. So on these two computers the CPU random numbers are the same, and the
  second run is a check of the setup, not new statistical evidence. On another CPU or PyTorch version they may differ.
- The per-episode files of the second run were evaluated with a separate script: 30 of 30 values agree (29 without the floor
  of 0.01), and the rate of the environment equals our own rate in all 8000 episodes.
- Steps of the 500 episodes with the authors' seeds, if an episode that never reaches 0.95 counts as 300 steps (our choice),
  for L1 to L5: CCPPO 94, 73, 117, 196, 169; CPPO 141, 104, 161, 215, 184; PPO 144, 89, 121, 197, 174. CCPPO is then the
  lowest on all five maps, on L4 only by 0.7 steps.
- Correction: the intervals in the table of the new episodes use Student's t with 8 degrees of freedom (two independent groups
  of five trainings), not 4. `docker/analyse.py` now prints both kinds of interval. CCPPO - PPO, independent / paired by seed
  number: rate +0.020 +- 0.012 / 0.017; reached 0.95 +9.1 +- 7.2 / 9.2 points (the paired interval includes zero); steps
  -21.5 +- 13.5 / 11.1. CCPPO - CPPO: +0.038 +- 0.006 / 0.008; +15.9 +- 4.0 / 6.0 points; -36 +- 9 / 12.
- The policies are tagged `cuda:1` in 13 files and `cuda:0` in two (CPPO and PPO, seed 90). With
  `torch.load(model_path, map_location=self.device)` in a temporary copy of `evaluate_multi_seeds.py`, and
  `--device cpu`, the CCPPO output is identical to that of `docker/author_script.py`. Not tested on a GPU.
- With only the packages of the README, `cv2`, `matplotlib` and `seaborn` are missing, and the script stops at the import.
- Changes after the first replication: the demo prints each of its criteria (same limits), `docker/analyse.py` prints the
  paired intervals, and the image has a shorter name in the comments of the Dockerfile.
