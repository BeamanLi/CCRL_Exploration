"""Compare the logged episodes with Fig. 5 of the paper (docker/paper_fig5.csv)."""
import csv
import pathlib
import re
import sys

import numpy as np

METHODS = ("CCPPO", "CPPO", "PPO")
SEEDS = (1, 11, 30, 80, 90)
T8 = 2.306  # Student t, 97.5 %, 8 degrees of freedom (two independent groups of five trainings)
T4 = 2.776  # Student t, 97.5 %, 4 degrees of freedom (five differences, trainings paired by seed number)


def load(path):
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["rate"] = float(row["rate_own"])
        row["env"] = float(row["rate_env"])
        row["reach"] = float(row["steps95"]) if row["steps95"] else np.nan
        row["level"], row["seed"] = int(row["level"]), int(row["seed"])
    return rows


def summary(rows):
    reach = np.array([r["reach"] for r in rows])
    ends = [r["end"] for r in rows]
    return {"n": len(rows), "rate": np.mean([r["rate"] for r in rows]), "steps": np.nanmean(reach) if np.isfinite(reach).any() else np.nan,
            "reached": int(np.isfinite(reach).sum()), "rmst": np.nan_to_num(reach, nan=300).mean(),
            **{e: ends.count(e) for e in ("complete", "limit", "collision", "other")}}


def line(name, rows):
    s = summary(rows)
    print(f"{name:20s} n={s['n']:4d} rate={s['rate']:.3f} steps95={s['steps']:6.1f} reached={s['reached']:4d} "
          f"steps(fail=300)={s['rmst']:6.1f} end: complete={s['complete']} limit={s['limit']} "
          f"collision={s['collision']} other={s['other']}")
    return s


def gap(rows):
    return max(abs(r["rate"] - r["env"]) for r in rows)


def demo(out):
    res = {m: load(out / f"{m}.csv") for m in METHODS + ("random",)}
    stats = {m: line(m, rows) for m, rows in res.items()}
    checks = [("rate of the environment equals our own rate (difference < 1e-9)", max(gap(r) for r in res.values()) < 1e-9)]
    checks += [(f"mean rate of {m} > 0.85", stats[m]["rate"] > 0.85) for m in METHODS]
    checks += [("mean rate of random actions < 0.8", stats["random"]["rate"] < 0.8)]
    for name, passed in checks:
        print("[demo]", "ok  " if passed else "FAIL", name)
    good = all(passed for _, passed in checks)
    print("[demo] RESULT:", "PASS" if good else "FAIL")
    return 0 if good else 1


def full(out):
    with open(pathlib.Path(__file__).with_name("paper_fig5.csv"), newline="") as handle:
        paper = {(r["metric"], r["method"], int(r["level"])): (float(r["mean"]), float(r["std"]))
                 for r in csv.DictReader(handle)}
    author, agree = {}, 0
    print("== authors' script against Fig. 5")
    for m in METHODS:
        text = (out / f"author_{m}.txt").read_text()
        for metric, key in (("rate", "rate_mean"), ("steps", "steps_95_mean")):
            vals = [float(v) for v in re.findall(key + r":([\d.]+)", text)]
            for lev, val in enumerate(vals, 1):
                ref, sd = paper[metric, m, lev]
                tol = max(2.5 * 2 ** 0.5 * sd / 10, 0.01 if metric == "rate" else 0)
                good = abs(val - ref) <= tol
                agree += good
                author[metric, m, lev] = val
                print(f"{metric:5s} {m:5s} L{lev} ours={val:8.3f} paper={ref:8.3f} tol={tol:6.3f} {'ok' if good else 'DIFFERENT'}")
    print(f"agree: {agree} of {len(author)}")
    for metric, best in (("rate", max), ("steps", min)):
        wins = [best(METHODS, key=lambda m, lev=lev: author[metric, m, lev]) for lev in range(1, 6)]
        print(metric, "best per map:", wins, "| mean over maps:",
              {m: round(np.mean([author[metric, m, lev] for lev in range(1, 6)]), 3) for m in METHODS})
    same = {m: load(out / f"same_{m}.csv") for m in METHODS}
    diff = max(abs(round(np.mean([r["env"] for r in same[m] if r["level"] == lev]), 3) - author["rate", m, lev])
               for m in METHODS for lev in range(1, 6))
    print(f"== same seeds, second run: largest difference of mean rate from the authors' script {diff:.4f}")
    every = list(out.glob("*.csv"))
    print("largest difference between environment rate and own rate:", max(gap(load(p)) for p in every),
          "over", sum(len(load(p)) for p in every), "episodes")
    for m in METHODS:
        for lev in range(1, 6):
            line(f"{m} L{lev}", [r for r in same[m] if r["level"] == lev])
    print("== all maps together")
    line("random", load(out / "random.csv"))
    sets = {k: {m: load(out / f"{k}_{m}.csv") for m in METHODS} for k in ("same", "greedy", "fresh")}
    for kind, data in sets.items():
        for m in METHODS:
            line(f"{kind} {m}", data[m])
    print("== new episodes: difference between methods, 95 % interval over the 5 trained seeds")
    for key in ("rate", "reached", "rmst"):
        per = {m: np.array([(lambda s: s[key] / (s["n"] if key == "reached" else 1))(
            summary([r for r in sets["fresh"][m] if r["seed"] == s0])) for s0 in SEEDS]) for m in METHODS}
        for m in METHODS:
            print(key, m, "per seed", np.round(per[m], 3))
        for m in METHODS[1:]:
            half = T8 * np.sqrt((per["CCPPO"].var(ddof=1) + per[m].var(ddof=1)) / 5)
            pair = T4 * np.sqrt((per["CCPPO"] - per[m]).var(ddof=1) / 5)
            print(f"{key} CCPPO-{m}: {per['CCPPO'].mean() - per[m].mean():+.3f} +- {half:.3f} (independent), "
                  f"+- {pair:.3f} (paired by seed number)")
    return 0


if __name__ == "__main__":
    if sys.argv[1] == "--demo":
        sys.exit(demo(pathlib.Path(sys.argv[2])))
    sys.exit(full(pathlib.Path(sys.argv[1])))
