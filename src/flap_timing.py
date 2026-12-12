"""Why does the bird die when the next gap is much lower? (failure analysis, E12)

Usage:
    python -m src.flap_timing        -> results/flap_timing.md

After a flap the bird needs 19 frames to come back to the height where it flapped, but it
has only about 16 frames between leaving one pipe and reaching the next. So a flap shortly
before the exit should make a low next gap hard to reach. For every pipe passed before a
gap that is 40-70 px lower, this script notes how many frames before the exit the last flap
was, and whether the bird then died at the next pipe. Validation seeds, best checkpoints.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.envs import make_env, target_pipes
from src.evaluate import VALIDATION_SEEDS, load_agent
from src.plots import LABELS

BINS = ((1, 3), (4, 6), (7, 9), (10, 99))  # frames between the last flap and the exit
AGENTS = ("heuristic", "model_based", "tabular_q", "linear_q", "dqn")  # those with models


def transitions(agent, seed: int, score_limit: int):
    """Yield (height step, frames since the last flap at the exit, died at the next pipe)."""
    env = make_env(score_limit=score_limit)
    obs, _ = env.reset(seed=seed)
    target, _ = target_pipes(obs)
    step, last_flap, pending, done = 0, -99, None, False
    while not done:
        action = agent.act(obs, explore=False)
        obs, _, died, truncated, _ = env.step(action)
        step += 1
        if action == 1:
            last_flap = step
        done = died or truncated
        previous, (target, _) = target, target_pipes(obs)
        if target[0] > previous[0]:  # the bird has just left a pipe
            if pending:
                yield *pending, False
            pending = (round(target[1] - previous[1]), step - last_flap + 1)
    if died and pending:
        yield *pending, True
    env.close()


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--models", type=Path, default=Path("results/models"))
    p.add_argument("--out", type=Path, default=Path("results/flap_timing.md"))
    p.add_argument("--score-limit", type=int, default=200)
    args = p.parse_args(argv)

    lines = ["# Last flap before the exit, next gap 40–70 px lower", "",
             "Written by `python -m src.flap_timing`. Validation seeds, best checkpoints. "
             "Columns: how long before the exit the last flap was (1 = on the last frame). "
             "Cells: share of these pipes (death rate at the next pipe).", "",
             "| Agent | " + " | ".join(f"{a}–{b} frames" if b < 99 else f"{a} or more" for a, b in BINS)
             + " | Pipes |", "|---|" + "---|" * (len(BINS) + 1)]
    for name in AGENTS:
        runs = sorted(args.models.glob(f"{name}_s*"))
        if not runs:
            continue
        rows = []
        for run in runs:
            agent, _ = load_agent(run, "best")
            rows += [t for seed in VALIDATION_SEEDS for t in transitions(agent, seed, args.score_limit)
                     if t[0] >= 40]
        cells = []
        for a, b in BINS:
            hit = [t[2] for t in rows if a <= t[1] <= b]
            cells.append(f"{100 * len(hit) / len(rows):.0f} % ({100 * sum(hit) / len(hit):.1f} %)"
                         if hit else "0 %")
        lines.append(f"| {LABELS[name]} | " + " | ".join(cells) + f" | {len(rows)} |")
    args.out.write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
