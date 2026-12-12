"""Evaluate an agent greedily on fixed evaluation seeds.

The agent is never updated during evaluation and always gets the environment's
default reward, whatever reward it was trained with.

Every agent is evaluated on the same seeds. A seed fixes the sequence of gap
heights; the physics is deterministic, so a greedy agent gets exactly one
possible outcome per seed.
    validation seeds: during training and for choosing hyperparameters (pilot)
    test seeds:       only for the final results
Both are kept apart from the training seeds (0-4).

Usage:
    python -m src.evaluate --run runs/random_s0 --split test
    python -m src.evaluate --run runs/random_s0 --split test --pipe-gap 90   # generalisation (E11)

Writes runs/eval/<run>__<checkpoint>__<split>__gap<gap>.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from src.agents import BaseAgent, get_agent_class
from src.envs import DEATH_CAUSES, features, make_env, target_pipes

VALIDATION_SEEDS = tuple(range(10_000, 10_020))
TEST_SEEDS = tuple(range(20_000, 20_100))
SPLITS = {"validation": VALIDATION_SEEDS, "test": TEST_SEEDS}


def gap_level(pipe) -> str:
    """Height of a gap as one digit: the top edge is at 100 + 10 * level px, level 0-7."""
    return str(round((float(pipe[1]) - 100) / 10))


def run_episode(env, agent: BaseAgent, seed: int) -> dict:
    """Play one greedy episode and return what the logs need about it."""
    obs, _ = env.reset(seed=seed)
    length, env_return = 0, 0.0
    terminated = truncated = False
    target, _ = target_pipes(obs)
    gaps = [gap_level(target)]  # every pipe the bird has faced, the last one included
    while not (terminated or truncated):
        obs, _, terminated, truncated, info = env.step(agent.act(obs, explore=False))
        length += 1
        env_return += info["env_reward"]
        previous, (target, _) = target, target_pipes(obs)
        if target[0] > previous[0]:  # pipes only move left, so this is the next pipe
            gaps.append(gap_level(target))
    return {"seed": seed, "score": info["score"], "length": length,
            "env_return": env_return, "terminated": bool(terminated),
            "truncated": bool(truncated), "gap_levels": "".join(gaps),
            **death_info(obs, info, terminated)}


def death_info(obs, info, terminated: bool) -> dict:
    """Death cause and the state at the moment of death (None if the bird did not die)."""
    if not terminated:
        return {"death_cause": None, "death_dy": None, "death_vy": None,
                "death_dy2": None, "death_next_visible": None}
    f = features(obs)
    return {"death_cause": info["death_cause"], "death_dy": f.dy, "death_vy": f.vy,
            "death_dy2": f.dy2, "death_next_visible": f.next_visible}


def summarize(episodes: list[dict]) -> dict:
    """Metrics over a list of episodes from run_episode().

    hazard is the probability of dying at a pipe:
        deaths / (pipes passed + deaths).
    Episodes stopped by the score limit count as pipes passed without a death,
    so this handles the cap correctly (right-censored data). expected_score =
    (1 - hazard) / hazard is the mean score the agent would get without a cap;
    it is None when the agent never died.
    """
    scores = np.array([e["score"] for e in episodes], dtype=float)
    deaths = sum(e["terminated"] for e in episodes)
    exposure = scores.sum() + deaths
    hazard = deaths / exposure if exposure > 0 else math.nan
    causes = {c: 0 for c in DEATH_CAUSES}
    for e in episodes:
        if e["death_cause"] is not None:
            causes[e["death_cause"]] += 1
    return {
        "episodes": len(episodes),
        "mean_score": float(scores.mean()),
        "std_score": float(scores.std()),
        "median_score": float(np.median(scores)),
        "min_score": float(scores.min()),
        "max_score": float(scores.max()),
        "cap_rate": float(np.mean([e["truncated"] for e in episodes])),
        "deaths": int(deaths),
        "hazard": float(hazard),
        "expected_score": (1 - hazard) / hazard if hazard > 0 else None,
        "mean_length": float(np.mean([e["length"] for e in episodes])),
        "mean_env_return": float(np.mean([e["env_return"] for e in episodes])),
        "death_causes": causes,
    }


def evaluate(agent: BaseAgent, seeds, score_limit: int, pipe_gap: int = 100):
    """Return (summary, episodes). score_limit is required: a good agent never dies."""
    if score_limit is None or score_limit <= 0:
        raise ValueError("evaluation needs a positive score_limit")
    env = make_env(score_limit=score_limit, pipe_gap=pipe_gap)
    episodes = [run_episode(env, agent, s) for s in seeds]
    env.close()
    return summarize(episodes), episodes


class MeanQAgent(BaseAgent):
    """Greedy policy of the averaged Q-values of several checkpoints of one run."""

    def __init__(self, agents):
        self.agents = agents

    def act(self, obs, explore: bool = False) -> int:
        return int(np.argmax(sum(agent.q_values(obs) for agent in self.agents)))


def load_agent(run_dir: str | Path, checkpoint: str = "final") -> tuple[BaseAgent, dict]:
    """Rebuild the agent of a training run from its config.json and a checkpoint.

    "mean15" averages the Q-values of the last 15 checkpoints (the second half of a final
    run). It needs no validation games to choose a checkpoint.
    """
    run_dir = Path(run_dir)
    if checkpoint.startswith("mean"):
        steps = sorted((int(c.name[5:]) for c in (run_dir / "checkpoints").glob("step_*")))
        loaded = [load_agent(run_dir, f"step_{s}") for s in steps[-int(checkpoint[4:]):]]
        return MeanQAgent([agent for agent, _ in loaded]), loaded[0][1]
    config = json.loads((run_dir / "config.json").read_text())
    agent = get_agent_class(config["agent"]).from_args(
        argparse.Namespace(**config["args"]), seed=config["args"]["seed"])
    agent.load(run_dir / "checkpoints" / checkpoint)
    return agent, config


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", required=True, help="training run directory, e.g. runs/random_s0")
    p.add_argument("--checkpoint", default="best", help="'best' (on validation), 'final', step_50000, or mean15 (average Q of the last 15)")
    p.add_argument("--split", choices=sorted(SPLITS), default="test")
    p.add_argument("--score-limit", type=int, default=500)
    p.add_argument("--pipe-gap", type=int, default=100)
    p.add_argument("--out", default="runs/eval", help="run_all.py uses results/eval")
    args = p.parse_args(argv)

    agent, config = load_agent(args.run, args.checkpoint)
    summary, episodes = evaluate(agent, SPLITS[args.split], args.score_limit, args.pipe_gap)

    result = {"run": config["run_name"], "checkpoint": args.checkpoint, "split": args.split,
              "score_limit": args.score_limit, "pipe_gap": args.pipe_gap,
              "summary": summary, "config": config, "episodes": episodes}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{config['run_name']}__{args.checkpoint}__{args.split}__gap{args.pipe_gap}.json"
    # One episode per line: readable, and much smaller than a fully indented file.
    rows = ",\n  ".join(json.dumps(e) for e in result.pop("episodes"))
    path.write_text(json.dumps(result, indent=1)[:-2] + f',\n "episodes": [\n  {rows}\n ]\n}}\n')
    result["episodes"] = episodes
    print(f"{config['run_name']} [{args.split}, gap {args.pipe_gap}]: "
          f"score {summary['mean_score']:.1f} +- {summary['std_score']:.1f} "
          f"(median {summary['median_score']:.0f}), cap rate {summary['cap_rate']:.2f}, "
          f"hazard {summary['hazard']:.4f}  ->  {path}")
    return result


if __name__ == "__main__":
    main()
