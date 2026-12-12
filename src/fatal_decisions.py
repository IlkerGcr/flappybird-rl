"""Which decision kills the bird? (failure analysis, E12)

Usage:
    python -m src.fatal_decisions        -> results/fatal_decisions.md   (about 15 minutes)

1. The fatal decision of every death. The planner knows for every state whether the bird
   can still pass all pipes on the screen. Going back from the crash, the last state from
   which it could is the moment of the fatal decision: what the agent did there made the
   crash unavoidable.
2. An experiment. The trained policies play the same test games again, but a rule takes
   away their flaps at chosen moments. If those flaps are the cause, deaths must go down:
       none             the policy as trained
       fatal late flap  flaps in the last 3 frames before the exit in front of a gap that is
                        at least 40 px lower, but only those the planner calls fatal
       all late flaps   every flap in that situation, fatal or not
       control: other   flaps in the last 3 frames in front of all other gaps
       control: early   flaps 7-9 frames before the exit in front of a low gap

Test seeds, best checkpoints, no retraining. "Frames before the exit": 1 = the bird leaves
the pipe on this step.
"""

from __future__ import annotations

import argparse
import math
import os
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from src.agents import BaseAgent
from src.agents.planner import PIPE_SPEED, PlannerAgent, move
from src.envs import (PIPE_WIDTH, PLAYER_HEIGHT, PLAYER_WIDTH, PLAYER_X, _is_placeholder, _pipes, features,
                      make_env)
from src.evaluate import TEST_SEEDS, evaluate, load_agent
from src.plots import LABELS, pm

AGENTS = ("heuristic", "model_based", "tabular_q", "linear_q", "dqn")  # those with models
LOW = 40  # px; a "low gap" is at least this much lower than the gap before it
LATE, EARLY = (1, 3), (7, 9)
# rule -> (frames before the exit, in front of a low gap?, only fatal flaps?)
RULES = {"none": None, "fatal late flaps": (LATE, True, True), "all late flaps": (LATE, True, False),
         "control: other gaps": (LATE, False, False), "control: early": (EARLY, True, False)}


def frames_to_exit(f) -> int:
    return math.ceil((f.dx + PIPE_WIDTH) / PIPE_SPEED)


def low_gap_next(f) -> bool:
    return f.next_visible and f.dy2 >= LOW


def after(obs: np.ndarray, action: int) -> np.ndarray:
    """The next observation if the bird survives and no new pipe appears."""
    out = obs.copy()
    for i in (0, 3, 6):
        if not _is_placeholder(tuple(obs[i:i + 3])):
            out[i] -= PIPE_SPEED
    out[9], out[10] = move(float(obs[9]), float(obs[10]), action)
    return out


def hits_pipe(obs: np.ndarray) -> bool:
    """Does the bird touch a pipe in this observation?"""
    for x, top, bottom in _pipes(obs):
        if not _is_placeholder((x, top, bottom)) and int(x) < PLAYER_X + PLAYER_WIDTH and int(x) + PIPE_WIDTH > PLAYER_X:
            if obs[9] < top or obs[9] + PLAYER_HEIGHT > bottom:
                return True
    return False


class WithoutFlaps(BaseAgent):
    """The same policy, with some of its flaps taken away."""

    def __init__(self, agent: BaseAgent, rule):
        self.agent, self.rule, self.planner = agent, rule, PlannerAgent()

    def can_survive(self, obs, action: int) -> bool:
        following = after(obs, action)
        return not hits_pipe(following) and self.planner.search(following)[1]

    def act(self, obs, explore: bool = False) -> int:
        action = self.agent.act(obs, explore=False)
        if action == 0 or self.rule is None:
            return action
        (first, last), low, only_fatal = self.rule
        f = features(obs)
        if not first <= frames_to_exit(f) <= last or low_gap_next(f) != low:
            return action
        if only_fatal and (self.can_survive(obs, 1) or not self.can_survive(obs, 0)):
            return action
        return 0


def play_without(task):
    run, rule, limit = task
    agent, _ = load_agent(run, "best")
    return evaluate(WithoutFlaps(agent, RULES[rule]), TEST_SEEDS, limit)[0]


def fatal_decisions(task):
    """(action, frames before the exit, low gap next?) of the fatal decision of every death."""
    run, limit = task
    agent, _ = load_agent(run, "best")
    planner, env, out = PlannerAgent(), make_env(score_limit=limit), []
    for seed in TEST_SEEDS:
        obs, _ = env.reset(seed=seed)
        history, died, done = deque(maxlen=100), False, False
        while not done:
            action = agent.act(obs, explore=False)
            history.append((obs, action))
            obs, _, died, truncated, _ = env.step(action)
            done = died or truncated
        if died:
            obs, action = next((o, a) for o, a in reversed(history) if planner.search(o)[1])
            f = features(obs)
            out.append((action, frames_to_exit(f), low_gap_next(f)))
    env.close()
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--models", type=Path, default=Path("results/models"))
    p.add_argument("--out", type=Path, default=Path("results/fatal_decisions.md"))
    p.add_argument("--score-limit", type=int, default=500)
    p.add_argument("--jobs", type=int, default=os.cpu_count() // 2 or 1)
    args = p.parse_args(argv)

    runs = {a: sorted(args.models.glob(f"{a}_s*")) for a in AGENTS}
    runs = {a: r for a, r in runs.items() if r}
    tasks = [(run, rule, args.score_limit) for a in runs for run in runs[a] for rule in RULES]
    with ProcessPoolExecutor(args.jobs) as pool:
        fatal = {a: pool.map(fatal_decisions, [(run, args.score_limit) for run in runs[a]]) for a in runs}
        played = dict(zip(tasks, pool.map(play_without, tasks)))
        fatal = {a: [d for deaths in v for d in deaths] for a, v in fatal.items()}

    lines = ["# Which decision kills the bird?", "",
             f"Written by `python -m src.fatal_decisions`. Test seeds, score limit {args.score_limit}, "
             "best checkpoints.", "", "## The fatal decision", "",
             "| Agent | Deaths | Late flap, low gap next | Other flap | No flap |", "|---|---|---|---|---|"]
    for a, deaths in fatal.items():
        late = sum(act == 1 and LATE[0] <= k <= LATE[1] and low for act, k, low in deaths)
        flaps = sum(act == 1 for act, _, _ in deaths)
        n = len(deaths)
        cells = " | ".join(f"{100 * x / n:.0f} % ({x})" for x in (late, flaps - late, n - flaps))
        lines.append(f"| {LABELS[a]} | {n} | {cells} |")
    lines += ["", "## Taking flaps away", "",
              "| Agent | Flaps taken away | Pipes passed | Deaths per 100 pipes | Seeds with fewer deaths per pipe | "
              "Deaths at a lower pipe (%) |", "|---|---|---|---|---|---|"]
    for a in runs:
        s = {rule: [played[run, rule, args.score_limit] for run in runs[a]] for rule in RULES}
        hazard = {r: 100 * np.array([x["hazard"] for x in v]) for r, v in s.items()}
        for rule, v in s.items():
            better = "–" if rule == "none" else f"{(hazard[rule] < hazard['none']).sum()} of {len(v)}"
            n = sum(x["deaths"] for x in v)
            lower = f"{100 * sum(x['death_causes']['lower_pipe'] for x in v) / n:.0f}" if n else "–"
            lines.append(f"| {LABELS[a]} | {rule} | {pm(np.array([x['mean_score'] for x in v]), 0)} | "
                         f"{pm(hazard[rule], 2)} | {better} | {lower} |")
    args.out.write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
