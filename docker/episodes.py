"""Per-episode log of the authors' Evaluator, with the exploration rate recomputed from the true map.

The authors' class does the seeding, loading and episode loop. Only its environment is wrapped, to record poses.
--policy sampled (authors), greedy (argmax) or random; --fresh reseeds with other seeds than the authors'.
"""
import argparse
import contextlib
import csv
import functools
import io
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "train"))
from evaluate_multi_seeds import Evaluator  # noqa: E402

torch.load = functools.partial(torch.load, map_location="cpu")
SEEDS = (1, 11, 30, 80, 90)
WALL, UNKNOWN = 255, 128


class Recorder:
    """Keeps the true map and the pose sequence of every episode."""

    def __init__(self, env):
        self.env, self.episodes = env, []

    def reset(self):
        out = self.env.reset()
        raw = self.env.unwrapped
        self.episodes.append({"map": raw.real_map.copy(), "poses": [self.pose()], "info": None})
        return out

    def pose(self):
        raw = self.env.unwrapped
        return int(raw.position[0]), int(raw.position[1]), int(raw.orientation)

    def step(self, action):
        out = self.env.step(action)
        self.episodes[-1]["poses"].append(self.pose())
        self.episodes[-1]["info"] = dict(out[4])
        return out


def visible(grid, row, col, heading):
    """Cells seen from one pose: 31 beams over 270 degrees, up to the first wall (own implementation)."""
    ang = heading * np.pi / 2 + np.linspace(-0.75 * np.pi, 0.75 * np.pi, 31)
    dist = np.arange(1, 51)
    rows = np.rint(row + np.outer(np.sin(ang), dist)).astype(int)
    cols = np.rint(col + np.outer(np.cos(ang), dist)).astype(int)
    inside = (rows >= 0) & (rows < grid.shape[0]) & (cols >= 0) & (cols < grid.shape[1])
    wall = np.ones(rows.shape, bool)
    wall[inside] = grid[rows[inside], cols[inside]] == WALL
    before = np.cumsum(wall, axis=1) - wall
    keep = inside & (before == 0)
    return rows[keep], cols[keep]


def score(ep):
    grid = ep["map"]
    total = int((grid != UNKNOWN).sum())
    seen = np.zeros(grid.shape, bool)
    reach, end = "", ""
    for step, (row, col, heading) in enumerate(ep["poses"]):
        if grid[row, col] == WALL:
            end = "collision"
            break
        seen[row, col] = True
        seen[visible(grid, row, col, heading)] = True
        if reach == "" and seen.sum() / total >= 0.95:
            reach = step
    steps = len(ep["poses"]) - 1
    rate = seen.sum() / total
    if not end:
        end = "complete" if rate >= 1.0 else ("limit" if steps == 300 else "other")
    return rate, reach, end, steps


def main():
    par = argparse.ArgumentParser()
    par.add_argument("--algorithm", required=True)
    par.add_argument("--policy", choices=("sampled", "greedy", "random"), default="sampled")
    par.add_argument("--episodes", type=int, default=20)
    par.add_argument("--fresh", action="store_true")
    par.add_argument("--out", required=True)
    arg = par.parse_args()
    gen = np.random.default_rng(0)
    with open(arg.out, "w", newline="") as handle:
        out = csv.writer(handle)
        out.writerow("method policy level seed episode rate_env rate_own steps95 end steps".split())
        for level in range(1, 6):
            for seed in SEEDS:
                cfg = argparse.Namespace(
                    algorithm=arg.algorithm, env_version="v1", train_map_name="all_maps",
                    test_map_name=f"test_map_l{level}", random_obstacle=True, number=1, device="cpu",
                    evaluate_times=arg.episodes, model_index=300, hidden_dim=32, seed=seed)
                with contextlib.redirect_stdout(io.StringIO()):
                    evaluator = Evaluator(cfg)
                if arg.fresh:
                    evaluator.env.reset(seed=1000 + seed)
                    torch.manual_seed(1000 + seed)
                if arg.policy == "random":
                    evaluator.choose_action = lambda s: int(gen.integers(3))
                elif arg.policy == "greedy":
                    evaluator.choose_action = lambda s, net=evaluator.net: int(net.actor(
                        torch.from_numpy(s["s_map"])[None], torch.from_numpy(s["s_sensor"])[None]).argmax())
                evaluator.env = Recorder(evaluator.env)
                rates, _ = evaluator.evaluate()
                for num, (ep, rate) in enumerate(zip(evaluator.env.episodes, rates)):
                    own, reach, end, steps = score(ep)
                    out.writerow([arg.algorithm, arg.policy, level, seed, num, repr(float(rate)),
                                  repr(float(own)), reach, end, steps])
            handle.flush()


if __name__ == "__main__":
    main()
