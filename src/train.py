"""Train one agent with one configuration and one seed.

Usage:
    python -m src.train --agent random --seed 0 --budget 200000
    python -m src.train --agent random --seed 0 --p-flap 0.1 --tag pflap0.1

Each agent adds its own hyperparameters (see `--agent <name> --help`).

The budget is counted in environment steps (frames), so methods can be
compared at the same amount of experience. Every --eval-every steps the greedy
agent is evaluated on the validation seeds and a checkpoint is saved.

Output, in runs/<run name>/:
    config.json     every argument, git commit, package versions
    episodes.csv    one row per complete training episode
    evals.csv       one row per validation evaluation (learning curves)
    checkpoints/    step_<n>/ for every evaluation, final/, and best/
    summary.json    wall-clock time, steps per second, last evaluation

best/ is the checkpoint with the highest mean score on the validation seeds (the
later one if tied). Final results use it for every agent, because the greedy policy
can change a lot between two evaluations; the test seeds are never used to choose it.

Seeds: the training environment is seeded once with --seed, so its sequence of
gaps is fixed by the seed; the agent's own random numbers also come from --seed.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from src.agents import AGENTS, Transition, get_agent_class
from src.envs import REWARD_TYPES, make_env
from src.evaluate import VALIDATION_SEEDS, death_info, evaluate

EPISODE_FIELDS = ["seed", "episode", "global_step", "length", "return", "env_return",
                  "score", "terminated", "truncated", "death_cause", "death_dy",
                  "death_vy", "death_dy2", "death_next_visible"]
EVAL_FIELDS = ["global_step", "episode", "mean_score", "std_score", "median_score",
               "cap_rate", "hazard", "expected_score", "mean_length"]


# --------------------------------------------------------------------------- #
# Arguments
# --------------------------------------------------------------------------- #
def parse_args(argv=None) -> argparse.Namespace:
    # First find out which agent it is, then let that agent add its own arguments.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--agent", choices=sorted(AGENTS))
    known, _ = pre.parse_known_args(argv)

    p = argparse.ArgumentParser(description="Train one agent on FlappyBird-v0.")
    g = p.add_argument_group("run")
    g.add_argument("--agent", required=True, choices=sorted(AGENTS))
    g.add_argument("--seed", type=int, default=0, help="training seed (0-4 in the final runs)")
    g.add_argument("--budget", type=int, default=200_000, help="environment steps")
    g.add_argument("--tag", default="", help="added to the run name, e.g. the ablation")
    g.add_argument("--out", default="runs")
    g.add_argument("--overwrite", action="store_true", help="replace an existing run")
    g.add_argument("--quiet", action="store_true")

    g = p.add_argument_group("environment and reward")
    g.add_argument("--gamma", type=float, default=0.99,
                   help="discount factor; also used by the pbrs reward")
    g.add_argument("--reward", choices=REWARD_TYPES, default="default")
    g.add_argument("--shaping-weight", type=float, default=1.0, help="w of the pbrs reward")
    g.add_argument("--score-limit", type=int, default=100,
                   help="training episodes end (truncated) at this score")
    g.add_argument("--pipe-gap", type=int, default=100)

    g = p.add_argument_group("evaluation during training")
    g.add_argument("--eval-every", type=int, default=10_000, help="environment steps")
    g.add_argument("--eval-score-limit", type=int, default=100)

    if known.agent:
        get_agent_class(known.agent).add_args(p.add_argument_group(f"{known.agent} agent"))
    return p.parse_args(argv)


def run_name(args) -> str:
    return "_".join(x for x in (args.agent, args.tag, f"s{args.seed}") if x)


# --------------------------------------------------------------------------- #
# Run metadata
# --------------------------------------------------------------------------- #
def git_state() -> dict:
    def git(*cmd):
        out = subprocess.run(["git", *cmd], capture_output=True, text=True, check=False)
        return out.stdout.strip() if out.returncode == 0 else None
    status = git("status", "--porcelain", "--untracked-files=no")
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(status) if status is not None else None}


def package_versions() -> dict:
    versions = {"python": platform.python_version()}
    for pkg in ("flappy-bird-gymnasium", "gymnasium", "numpy", "torch"):
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            pass
    return versions


# --------------------------------------------------------------------------- #
# Training loop
# --------------------------------------------------------------------------- #
def main(argv=None) -> Path:
    args = parse_args(argv)
    name = run_name(args)
    run_dir = Path(args.out) / name
    if run_dir.exists() and not args.overwrite:
        sys.exit(f"{run_dir} already exists (use --overwrite or another --tag)")
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    config = {"run_name": name, "agent": args.agent, "args": vars(args),
              "eval_seeds": list(VALIDATION_SEEDS), "git": git_state(),
              "versions": package_versions(),
              "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (run_dir / "config.json").write_text(json.dumps(config, indent=1))

    agent = get_agent_class(args.agent).from_args(args, seed=args.seed)
    env = make_env(score_limit=args.score_limit, pipe_gap=args.pipe_gap,
                   reward_type=args.reward, gamma=args.gamma,
                   shaping_weight=args.shaping_weight)
    stat_keys = sorted(agent.stats())

    ep_file = open(run_dir / "episodes.csv", "w", newline="")
    ev_file = open(run_dir / "evals.csv", "w", newline="")
    ep_log = csv.DictWriter(ep_file, EPISODE_FIELDS + stat_keys)
    ev_log = csv.DictWriter(ev_file, EVAL_FIELDS)
    ep_log.writeheader()
    ev_log.writeheader()

    eval_time = 0.0
    recent_scores: list[int] = []
    last_eval: dict = {}
    best_eval: dict = {}

    def checkpoint_and_eval(step: int, episode: int, label: str) -> None:
        nonlocal eval_time, last_eval, best_eval
        t = time.perf_counter()
        ckpt = run_dir / "checkpoints" / label
        ckpt.mkdir(parents=True, exist_ok=True)
        agent.save(ckpt)
        summary, _ = evaluate(agent, VALIDATION_SEEDS, args.eval_score_limit, args.pipe_gap)
        ev_log.writerow({"global_step": step, "episode": episode,
                         **{k: summary[k] for k in EVAL_FIELDS[2:]}})
        ev_file.flush()
        ep_file.flush()
        last_eval = {"global_step": step, **summary}
        if not best_eval or summary["mean_score"] >= best_eval["mean_score"]:
            best_eval = last_eval
            shutil.copytree(ckpt, run_dir / "checkpoints" / "best", dirs_exist_ok=True)
        eval_time += time.perf_counter() - t
        if not args.quiet:
            train_mean = sum(recent_scores[-100:]) / max(1, len(recent_scores[-100:]))
            print(f"[{name}] step {step:>9,}  episodes {episode:>6}  "
                  f"train score (last 100) {train_mean:6.2f}  "
                  f"val score {summary['mean_score']:6.2f}  hazard {summary['hazard']:.3f}")

    start = time.perf_counter()
    obs, _ = env.reset(seed=args.seed)
    episode = ep_len = 0
    ep_return = ep_env_return = 0.0
    checkpoint_and_eval(0, 0, "step_0")

    for step in range(1, args.budget + 1):
        action = agent.act(obs, explore=True)
        next_obs, reward, terminated, truncated, info = env.step(action)
        agent.update(Transition(obs, action, reward, next_obs, terminated, truncated))
        obs = next_obs
        ep_len += 1
        ep_return += reward
        ep_env_return += info["env_reward"]

        if terminated or truncated:
            ep_log.writerow({"seed": args.seed, "episode": episode, "global_step": step,
                             "length": ep_len, "return": ep_return,
                             "env_return": ep_env_return, "score": info["score"],
                             "terminated": terminated, "truncated": truncated,
                             **death_info(obs, info, terminated), **agent.stats()})
            recent_scores.append(info["score"])
            agent.end_episode()
            episode += 1
            obs, _ = env.reset()
            ep_len, ep_return, ep_env_return = 0, 0.0, 0.0

        if step % args.eval_every == 0:
            checkpoint_and_eval(step, episode, f"step_{step}")

    # An episode cut off by the budget is not logged: it is not complete.
    final = run_dir / "checkpoints" / "final"
    final.mkdir(exist_ok=True)
    agent.save(final)
    if args.budget % args.eval_every != 0:
        checkpoint_and_eval(args.budget, episode, f"step_{args.budget}")
    total = time.perf_counter() - start
    ep_file.close()
    ev_file.close()
    env.close()

    train_time = total - eval_time
    (run_dir / "summary.json").write_text(json.dumps({
        "run_name": name, "budget": args.budget, "episodes": episode,
        "wall_time_s": round(total, 2), "train_time_s": round(train_time, 2),
        "eval_time_s": round(eval_time, 2),
        "train_steps_per_s": round(args.budget / train_time, 1) if train_time > 0 else None,
        "last_validation": last_eval, "best_validation": best_eval,
    }, indent=1))
    if not args.quiet:
        print(f"[{name}] done: {episode} episodes in {total:.1f} s -> {run_dir}")
    return run_dir


if __name__ == "__main__":
    main()
