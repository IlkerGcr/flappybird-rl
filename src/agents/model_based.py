"""Model-based RL (lec06-08): learn the model from experience, then solve it by value iteration.

The agent plays on the discretised states of tabular.py and counts, for every box s and
action a:
    N(s, a)        how often a was taken in s
    N(s, a, s')    how often that led to box s' (s' = CRASH if the bird died)
    sum of the rewards received after (s, a)
The estimated model is
    T(s' | s, a) = N(s, a, s') / N(s, a)          R(s, a) = reward sum / N(s, a)
Every --plan-every steps (and before every checkpoint) value iteration solves it:
    Q(s, a) = R(s, a) + gamma * sum_s' T(s' | s, a) * max_a' Q(s', a')
with value 0 after a crash. A truncated episode (score limit) is not a crash: s' is the
real next box. Value iteration starts from the previous values, so it converges in a few
sweeps once the model changes little.

Difference from tabular Q-learning: Q-learning changes one value per step, using that step
only. Here every step goes into the model, and each planning round reuses all of them for
every box at once.

An action that was never tried in a box has no model, so its value is -inf: a tried action
is always preferred. A box where neither was tried means "do nothing".

Adaptive boxes (--adaptive): the boxes split themselves where the grid is too coarse.
  1. Every stored step is "doomed" if the bird died within the next HORIZON steps.
  2. A box is a candidate when it was visited at least MIN_VISITS times and its steps are
     mixed: between 5 % and 95 % doomed. Candidates are ranked by visits * p * (1 - p), so
     the boxes where most deaths could be separated come first.
  3. Each candidate is cut in half along dx, h or vy (exact pixel values of its steps). The
     cut that best separates doomed from safe steps (Gini impurity) is kept if it removes
     at least MIN_GAIN of the impurity and both halves keep MIN_SIDE steps. The halves are
     new boxes and can be split again later.
  4. The counts are rebuilt from the stored steps, so both halves have exact models.
Splitting starts after --split-start of the budget, at most --max-splits per planning round.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .base import BaseAgent, Transition
from .exploration import EpsilonGreedy
from .tabular import Discretizer, StateCache, add_state_args, exact

KEY = 1 << 32  # transition key = (2 * s + a) * KEY + (s' + 1), s' = -1 for a crash

# adaptive boxes
HORIZON = 20  # steps; "doomed" = the bird died within about half a pipe
LOW, HIGH = 0.05, 0.95
MIN_VISITS, MIN_SIDE, MIN_GAIN = 100, 30, 0.10
MIN_WIDTH = (4, 1, 1)  # resolution of dx (pipes move 4 px per step), h and vy
SPLIT_WINDOW = 1_000_000  # judge boxes on the most recent steps (the current policy)


def gini(y: np.ndarray) -> float:
    p = y.mean()
    return 2 * p * (1 - p) * len(y)


class ModelBasedAgent(BaseAgent):
    name = "model_based"

    def __init__(self, disc: Discretizer, gamma: float, exploration: EpsilonGreedy,
                 plan_every: int = 5000, adaptive: bool = False, split_start: int = 0,
                 max_splits: int = 20):
        self.disc = disc
        self.gamma = gamma
        self.exploration = exploration
        self.plan_every = plan_every
        self.adaptive, self.split_start, self.max_splits = adaptive, split_start, max_splits
        self.S = disc.n_states  # number of boxes (grows with --adaptive)
        self.n_sa = np.zeros(2 * self.S)
        self.r_sum = np.zeros(2 * self.S)
        self.trans: dict[int, int] = {}
        self.Q = np.full((self.S, 2), -np.inf)
        self.V = np.zeros(self.S + 1)
        self.steps = self.plans = 0
        self.unplanned = 0  # steps since the last plan
        self.rules: dict[int, list] = {}  # box -> [(dim, threshold, new box)]
        self.split_log: list[tuple[int, int, int, int]] = []
        self.memory = None  # adaptive only, created on the first update
        self.ep_start = 0
        self.state = StateCache(self._state)

    @staticmethod
    def add_args(parser: argparse.ArgumentParser) -> None:
        add_state_args(parser)
        parser.add_argument("--plan-every", type=int, default=5000, help="steps between value iterations")
        parser.add_argument("--adaptive", action="store_true", help="boxes split themselves")
        parser.add_argument("--split-start", type=float, default=0.2,
                            help="fraction of the budget before the first split")
        parser.add_argument("--max-splits", type=int, default=20, help="per planning round")
        # chosen in the pilot (results/pilot.md)
        EpsilonGreedy.add_args(parser, eps_decay_frac=0.3, eps_end=0.05)

    @classmethod
    def from_args(cls, args: argparse.Namespace, seed: int) -> "ModelBasedAgent":
        rng = np.random.default_rng(seed)
        return cls(Discretizer.from_args(args), args.gamma, EpsilonGreedy.from_args(args, rng),
                   args.plan_every, args.adaptive, int(args.split_start * args.budget),
                   args.max_splits)

    # ------------------------------------------------------------------ #
    # States
    # ------------------------------------------------------------------ #
    def _state(self, obs: np.ndarray):
        """(box, exact values); the exact values are only needed with --adaptive."""
        if not self.adaptive:
            return self.disc(obs), None
        v = exact(obs)
        return self.descend(self.disc(obs), v), v

    def descend(self, b: int, v) -> int:
        """Follow the split rules of box b down to the box that contains v."""
        rules, i = self.rules.get(b), 0
        while rules and i < len(rules):
            dim, thr, new = rules[i]
            if v[dim] >= thr:
                b, rules, i = new, self.rules.get(new), 0
            else:
                i += 1
        return b

    # ------------------------------------------------------------------ #
    # Acting
    # ------------------------------------------------------------------ #
    def q_values(self, obs: np.ndarray) -> np.ndarray:
        return self.Q[self.state(obs)[0]]

    def act(self, obs: np.ndarray, explore: bool = True) -> int:
        if explore:
            action = self.exploration.random_action()
            if action is not None:
                return action
        q0, q1 = self.q_values(obs)
        return int(q1 > q0)  # both -inf (nothing known) -> do nothing

    # ------------------------------------------------------------------ #
    # Learning the model
    # ------------------------------------------------------------------ #
    def _count(self, s: int, a: int, r: float, s2: int) -> None:
        sa = 2 * s + a
        self.n_sa[sa] += 1
        self.r_sum[sa] += r
        key = sa * KEY + s2 + 1
        self.trans[key] = self.trans.get(key, 0) + 1

    def update(self, t: Transition) -> None:
        s, v = self.state(t.obs)
        s2, v2 = self.state(t.next_obs)
        if t.terminated:
            s2 = -1
        self._count(s, t.action, t.reward, s2)
        if self.adaptive:
            self._remember(s, v, t.action, t.reward, s2, v2, t.terminated)
        self.steps += 1
        self.unplanned += 1
        if self.steps % self.plan_every == 0:
            if self.adaptive and self.steps >= self.split_start:
                self.split_boxes()
            self.plan()

    def end_episode(self) -> None:
        if self.memory is not None:
            self.ep_start = self.memory["n"]

    # ------------------------------------------------------------------ #
    # Planning: value iteration on the learned model
    # ------------------------------------------------------------------ #
    def plan(self, tol: float = 1e-4, max_iter: int = 3000) -> int:
        self.unplanned = 0
        self.plans += 1
        if not self.trans:
            return 0
        S = self.S
        keys = np.fromiter(self.trans.keys(), dtype=np.int64, count=len(self.trans))
        counts = np.fromiter(self.trans.values(), dtype=np.float64, count=len(self.trans))
        sa = keys // KEY
        s2 = keys % KEY - 1
        s2 = np.where(s2 < 0, S, s2)  # crash -> index S, value 0
        prob = counts / self.n_sa[sa]
        tried = self.n_sa > 0
        R = np.where(tried, self.r_sum / np.maximum(self.n_sa, 1), 0.0)
        V = self.V if len(self.V) == S + 1 else np.zeros(S + 1)  # warm start
        for it in range(1, max_iter + 1):
            q = R + self.gamma * np.bincount(sa, weights=prob * V[s2], minlength=2 * S)
            q = np.where(tried, q, -np.inf).reshape(S, 2)
            best = q.max(axis=1)
            V_new = np.append(np.where(np.isfinite(best), best, 0.0), 0.0)
            delta = np.max(np.abs(V_new - V))
            V = V_new
            if delta < tol:
                break
        self.Q, self.V = q, V
        return it

    # ------------------------------------------------------------------ #
    # Adaptive boxes
    # ------------------------------------------------------------------ #
    def _remember(self, s, v, a, r, s2, v2, died) -> None:
        m = self.memory
        if m is None or m["n"] == len(m["s"]):  # create or double the memory
            size = 65_536 if m is None else 2 * len(m["s"])
            new = {"s": np.zeros(size, np.int32), "s2": np.zeros(size, np.int32),
                   "a": np.zeros(size, np.int8), "r": np.zeros(size, np.float32),
                   "v": np.zeros((size, 3), np.int16), "v2": np.zeros((size, 3), np.int16),
                   "doomed": np.zeros(size, bool), "n": 0}
            if m is not None:
                for k in new:
                    if k != "n":
                        new[k][: m["n"]] = m[k][: m["n"]]
                new["n"] = m["n"]
            self.memory = m = new
        i = m["n"]
        m["s"][i], m["s2"][i], m["a"][i], m["r"][i] = s, s2, a, r
        m["v"][i], m["v2"][i] = v, v2
        m["n"] = i + 1
        if died:  # the last HORIZON steps of this episode led to the death
            m["doomed"][max(self.ep_start, i + 1 - HORIZON): i + 1] = True

    def split_boxes(self) -> int:
        m = self.memory
        if m is None:
            return 0
        lo_i = max(0, m["n"] - SPLIT_WINDOW)
        s, d, vals = m["s"][lo_i: m["n"]], m["doomed"][lo_i: m["n"]], m["v"][lo_i: m["n"]]
        cnt = np.bincount(s, minlength=self.S)
        dm = np.bincount(s, weights=d, minlength=self.S)
        with np.errstate(invalid="ignore", divide="ignore"):
            p = dm / cnt
        cand = np.where((cnt >= MIN_VISITS) & (p > LOW) & (p < HIGH))[0]
        cand = cand[np.argsort(-(cnt[cand] * p[cand] * (1 - p[cand])), kind="stable")]
        made = 0
        for b in cand[: 3 * self.max_splits]:
            mask = s == b
            v, y = vals[mask].astype(np.int32), d[mask]
            best = None
            for dim in range(3):
                lo, hi = v[:, dim].min(), v[:, dim].max()
                if hi - lo < 2 * MIN_WIDTH[dim]:
                    continue
                thr = int(np.ceil((lo + hi) / 2))
                right = v[:, dim] >= thr
                if min(right.sum(), (~right).sum()) < MIN_SIDE:
                    continue
                gain = 1 - (gini(y[right]) + gini(y[~right])) / gini(y)
                if best is None or gain > best[0]:
                    best = (gain, dim, thr)
            if best is None or best[0] < MIN_GAIN:
                continue
            self._apply_split(int(b), best[1], best[2])
            s = m["s"][lo_i: m["n"]]  # box numbers changed
            made += 1
            if made >= self.max_splits:
                break
        if made:
            self._recount()
        return made

    def _apply_split(self, b: int, dim: int, thr: int) -> None:
        new = self.S
        self.S += 1
        self.rules.setdefault(b, []).append((dim, thr, new))
        self.split_log.append((b, dim, thr, new))
        self.Q = np.vstack([self.Q, self.Q[b]])  # both halves start with the parent's values
        self.V = np.insert(self.V, new, self.V[b])  # the crash value stays last
        m, n = self.memory, self.memory["n"]
        m["s"][:n][(m["s"][:n] == b) & (m["v"][:n, dim] >= thr)] = new
        m["s2"][:n][(m["s2"][:n] == b) & (m["v2"][:n, dim] >= thr)] = new

    def _recount(self) -> None:
        """Rebuild the counts from memory after the boxes changed."""
        m, n = self.memory, self.memory["n"]
        s, a = m["s"][:n].astype(np.int64), m["a"][:n].astype(np.int64)
        sa = 2 * s + a
        self.n_sa = np.bincount(sa, minlength=2 * self.S).astype(np.float64)
        self.r_sum = np.bincount(sa, weights=m["r"][:n], minlength=2 * self.S)
        keys, counts = np.unique(sa * KEY + m["s2"][:n] + 1, return_counts=True)
        self.trans = dict(zip(keys.tolist(), counts.tolist()))
        self.state = StateCache(self._state)  # a remembered box may have been split

    # ------------------------------------------------------------------ #
    # Logging and saving
    # ------------------------------------------------------------------ #
    def stats(self) -> dict:
        return {"epsilon": self.exploration.epsilon, "boxes": self.S,
                "boxes_visited": int((self.n_sa.reshape(-1, 2).sum(1) > 0).sum())}

    def save(self, path: str | Path) -> None:
        if self.unplanned:  # checkpoints always hold the values of all data so far
            self.plan()
        np.savez_compressed(Path(path, "agent.npz"), Q=self.Q, n_sa=self.n_sa,
                            split_log=np.array(self.split_log, np.int64).reshape(-1, 4))

    def load(self, path: str | Path) -> None:
        with np.load(Path(path, "agent.npz")) as data:
            self.Q, self.n_sa = data["Q"], data["n_sa"]
            for b, dim, thr, new in data["split_log"].tolist():
                self.rules.setdefault(b, []).append((dim, thr, new))
                self.split_log.append((b, dim, thr, new))
        self.S = len(self.Q)
        self.state = StateCache(self._state)
