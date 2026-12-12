"""Run every experiment with all seeds (in parallel), then evaluate, collect and plot.

Usage:
    python -m src.run_all                     # everything (about an hour on 16 cores)
    python -m src.run_all --only linear_q     # one agent and its ablations
    python -m src.run_all --quick             # tiny budgets, checks that it all works
    python -m src.run_all --stages plots      # redraw the figures from results/

Stages:
    train    src/experiments.py -> runs/<run>/          (finished runs are skipped)
    eval     best and final checkpoint and the average of the last 15 (main agents), on the
             test seeds -> results/eval/*.json
    collect  learning curves and regret -> results/runs/<run>.json,
             best checkpoint of the main agents -> results/models/<run>/
    plots    results/ -> results/figures/
runs/ is large and not in git. results/ is, so figures can be redrawn without training.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from src import evaluate, train
from src.agents import get_agent_class
from src.experiments import TEST_GAPS, TEST_SCORE_LIMIT, Config, available

STAGES = ("train", "eval", "collect", "plots")


def train_job(argv: list[str]) -> str:
    return str(train.main(argv))


def eval_job(argv: list[str]) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        evaluate.main(argv)
    return out.getvalue().strip().split("  ->")[0]


def run_jobs(fn, jobs: list[list[str]], workers: int, what: str) -> None:
    if not jobs:
        print(f"{what}: nothing to do")
        return
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        futures = [pool.submit(fn, job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            print(f"[{what} {i}/{len(jobs)}, {time.perf_counter() - start:.0f} s] "
                  f"{future.result()}", flush=True)


def regret_curve(run_dir: Path, steps: list[int]) -> dict:
    """Cumulative deaths and pipes lost (score limit - score) at the given steps."""
    limit = json.loads((run_dir / "config.json").read_text())["args"]["score_limit"]
    with open(run_dir / "episodes.csv") as fh:
        rows = [(int(r["global_step"]), r["terminated"] == "True", limit - int(r["score"]))
                for r in csv.DictReader(fh)]
    deaths, lost, i, out = 0, 0, 0, {"deaths": [], "pipes_lost": []}
    for step in steps:
        while i < len(rows) and rows[i][0] <= step:
            deaths, lost, i = deaths + rows[i][1], lost + max(0, rows[i][2]), i + 1
        out["deaths"].append(deaths)
        out["pipes_lost"].append(lost)
    return out


def collect(config: Config, seed: int, runs: Path, results: Path) -> None:
    run = runs / config.run_name(seed)
    with open(run / "evals.csv") as fh:
        rows = list(csv.DictReader(fh))
    curve = {k: [float(r[k]) for r in rows] for k in ("mean_score", "hazard", "cap_rate")}
    curve["step"] = [int(r["global_step"]) for r in rows]
    data = {"config": json.loads((run / "config.json").read_text()),
            "summary": json.loads((run / "summary.json").read_text()),
            "validation": curve, "training": regret_curve(run, curve["step"])}
    (results / "runs").mkdir(parents=True, exist_ok=True)
    (results / "runs" / f"{run.name}.json").write_text(json.dumps(data))
    if config.main:  # enough for evaluate.py and record_video.py to rebuild the agent
        model = results / "models" / run.name
        shutil.copytree(run / "checkpoints" / "best", model / "checkpoints" / "best",
                        dirs_exist_ok=True)
        shutil.copy(run / "config.json", model / "config.json")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--only", nargs="*", default=[],
                   help="agents (linear_q) or configurations (linear_q_raw)")
    p.add_argument("--stages", nargs="*", choices=STAGES, default=list(STAGES))
    p.add_argument("--jobs", type=int, default=os.cpu_count() // 2 or 1)
    p.add_argument("--quick", action="store_true", help="smoke test: 1 seed, 4,000 steps")
    p.add_argument("--runs", type=Path, default=None, help="default: runs/final")
    p.add_argument("--results", type=Path, default=None, help="default: results")
    args = p.parse_args(argv)
    runs = args.runs or Path("runs/quick" if args.quick else "runs/final")
    results = args.results or Path("runs/quick_results" if args.quick else "results")

    configs = [c for c in available() if not args.only or {c.agent, c.key} & set(args.only)]
    if not configs:
        sys.exit(f"no available configuration matches {args.only}")
    pairs = [(c, s) for c in configs for s in (c.seeds[:1] if args.quick else c.seeds)]
    print(f"{len(configs)} configurations, {len(pairs)} runs")

    if "train" in args.stages:
        jobs = []
        for c, seed in pairs:
            if not args.quick and (runs / c.run_name(seed) / "summary.json").exists():
                continue  # finished earlier
            budget = 4_000 if args.quick else c.budget
            jobs.append(["--agent", c.agent, "--seed", str(seed), "--budget", str(budget),
                         *(["--tag", c.tag] if c.tag else []), *c.args,
                         "--eval-every", str(2_000 if args.quick else 10_000),
                         "--out", str(runs), "--overwrite", "--quiet"])
        run_jobs(train_job, jobs, args.jobs, "train")

    if "eval" in args.stages:
        limit = 5 if args.quick else TEST_SCORE_LIMIT
        jobs = []
        for c, seed in pairs:
            base = ["--run", str(runs / c.run_name(seed)), "--split", "test",
                    "--score-limit", str(limit), "--out", str(results / "eval")]
            jobs.append([*base, "--checkpoint", "final"])
            if c.main and hasattr(get_agent_class(c.agent), "q_values"):
                jobs.append([*base, "--checkpoint", "mean15"])
            for gap in TEST_GAPS if c.main else (100,):
                jobs.append([*base, "--checkpoint", "best", "--pipe-gap", str(gap)])
        run_jobs(eval_job, jobs, args.jobs, "eval")

    if "collect" in args.stages:
        for c, seed in pairs:
            collect(c, seed, runs, results)
        print(f"collected {len(pairs)} runs in {results}")

    if "plots" in args.stages:
        from src import plots
        plots.main(["--results", str(results)])


if __name__ == "__main__":
    main()
