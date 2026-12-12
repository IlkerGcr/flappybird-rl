"""Pilot: choose the learning rate (and a few DQN settings) on the validation seeds.

Usage:
    python -m src.pilot

Every learning method gets the same tuning effort: 9 settings x 3 training seeds. The
pilot uses training seeds 100-102, never the seeds 0-4 of the final runs, and never
touches the test seeds. The setting with the highest mean best validation score wins,
because the final results also use the best validation checkpoint. The winners are the
default arguments of the agents. Results: results/pilot.md
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import numpy as np

from src.experiments import BUDGET
from src.run_all import run_jobs, train_job

SEEDS = (100, 101, 102)


def linear(alpha, k):
    return f"alpha={alpha}, K={k}", ["--alpha", str(alpha), "--alpha-decay", str(k)]


def dqn(lr, k, *extra):
    name = f"lr={lr}, K={k}" + "".join(f", {a.strip('-')}={b}" for a, b in zip(extra[::2], extra[1::2]))
    return name, ["--lr", str(lr), "--lr-decay", str(k), *map(str, extra)]


# K = 0 means a constant learning rate.
GRID = {
    "linear_q": [linear(0.001, 0), linear(0.003, 0), linear(0.01, 0), linear(0.03, 0),
                 linear(0.003, 100_000), linear(0.01, 30_000), linear(0.01, 100_000),
                 linear(0.03, 10_000), linear(0.03, 30_000)],
    "dqn": [dqn(1e-4, 0), dqn(3e-4, 0), dqn(1e-3, 0), dqn(3e-4, 50_000), dqn(1e-3, 10_000),
            dqn(1e-3, 30_000), dqn(1e-4, 0, "--hidden", 128), dqn(1e-4, 0, "--target-update", 5000),
            dqn(1e-3, 10_000, "--hidden", 128)],
}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--jobs", type=int, default=os.cpu_count() // 2 or 1)
    p.add_argument("--out", type=Path, default=Path("runs/pilot"))
    args = p.parse_args(argv)

    jobs = [["--agent", agent, "--tag", f"p{i}", "--seed", str(seed), "--budget", str(BUDGET),
             "--out", str(args.out), "--overwrite", "--quiet", *extra]
            for agent, grid in GRID.items() for i, (_, extra) in enumerate(grid) for seed in SEEDS
            if not (args.out / f"{agent}_p{i}_s{seed}" / "summary.json").exists()]
    run_jobs(train_job, jobs, args.jobs, "pilot")

    lines = ["# Pilot", "", "Written by `python -m src.pilot`. Validation seeds, score limit 100, "
             f"{BUDGET:,} steps, mean over training seeds 100–102. K = 0: constant learning rate.", ""]
    for agent, grid in GRID.items():
        rows = []
        for i, (name, _) in enumerate(grid):
            curves = []
            for seed in SEEDS:
                with open(args.out / f"{agent}_p{i}_s{seed}" / "evals.csv") as fh:
                    curves.append([float(r["mean_score"]) for r in csv.DictReader(fh)])
            v = np.array(curves)
            rows.append((v.max(1).mean(), v[:, -10:].mean(), name))
        winner = max(rows)
        lines += [f"## {agent}", "", "| Setting | Best validation score | Mean of the last 10 evaluations |",
                  "|---|---|---|"]
        lines += [f"| {'**' + n + '** (chosen)' if (b, m, n) == winner else n} | {b:.1f} | {m:.1f} |"
                  for b, m, n in rows] + [""]
    Path("results/pilot.md").write_text("\n".join(lines), encoding="utf8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
