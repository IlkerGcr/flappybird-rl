"""Tabular Q-learning (lec08) on the discretised states of tabular.py.

One Q-value per box and action. After each transition (s, a, r, s'):
    target = r + gamma * (1 - terminated) * max_a' f(Q(s', a'), N(s', a'))
    Q(s, a) <- Q(s, a) + alpha * (target - Q(s, a))
A truncated episode (score limit) still bootstraps from s'.

Exploration: epsilon-greedy (exploration.py, with a separate flap probability for random
actions) or the exploration function f(u, n) = u + k / sqrt(n + 1) inside the update
target (lec09), which makes rarely tried actions look better than they are. With k = 0
(the default) f(u, n) = u, plain Q-learning. With k > 0 the exploring agent also acts on
f; greedy (evaluation) actions always use Q alone.

Learning rate: fixed, or alpha(s, a) = K / (K + N(s, a)) with N the number of updates of
(s, a) so far (--alpha-count K), so every box starts fast and settles on its own.

A tie between the two actions (an unvisited box) means "do nothing": flapping too often
is the usual way to die.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .base import BaseAgent, Transition
from .exploration import EpsilonGreedy
from .tabular import Discretizer, StateCache, add_state_args


class TabularQAgent(BaseAgent):
    name = "tabular_q"

    def __init__(self, disc: Discretizer, gamma: float, exploration: EpsilonGreedy,
                 alpha: float = 0.1, alpha_count: float = 0, bonus: float = 0):
        self.disc = disc
        self.gamma = gamma
        self.exploration = exploration
        self.alpha, self.alpha_count, self.bonus = alpha, alpha_count, bonus
        self.q = np.zeros((disc.n_states, 2))
        self.n = np.zeros((disc.n_states, 2), dtype=np.int64)  # updates of (s, a)
        self.state = StateCache(disc)

    @staticmethod
    def add_args(parser: argparse.ArgumentParser) -> None:
        add_state_args(parser)
        parser.add_argument("--alpha", type=float, default=0.1,
                            help="fixed learning rate, used with --alpha-count 0")
        parser.add_argument("--alpha-count", type=float, default=100, metavar="K",
                            help="alpha(s,a) = K / (K + N(s,a)) instead of --alpha; 0 = off "
                                 "(K = 100 chosen in the pilot)")
        parser.add_argument("--bonus", type=float, default=0, metavar="k",
                            help="exploration function f(u,n) = u + k/sqrt(n+1); 0 = off")
        EpsilonGreedy.add_args(parser)

    @classmethod
    def from_args(cls, args: argparse.Namespace, seed: int) -> "TabularQAgent":
        rng = np.random.default_rng(seed)
        return cls(Discretizer.from_args(args), args.gamma, EpsilonGreedy.from_args(args, rng),
                   args.alpha, args.alpha_count, args.bonus)

    def f(self, s: int) -> np.ndarray:
        """Q-values of box s, with the exploration bonus if it is on."""
        if self.bonus > 0:
            return self.q[s] + self.bonus / np.sqrt(self.n[s] + 1)
        return self.q[s]

    def q_values(self, obs: np.ndarray) -> np.ndarray:
        return self.q[self.state(obs)]

    def act(self, obs: np.ndarray, explore: bool = True) -> int:
        s = self.state(obs)
        if explore:
            action = self.exploration.random_action()
            if action is not None:
                return action
            v = self.f(s)
        else:
            v = self.q[s]
        return int(v[1] > v[0])

    def update(self, t: Transition) -> None:
        s = self.state(t.obs)
        target = t.reward
        if not t.terminated:
            target += self.gamma * self.f(self.state(t.next_obs)).max()
        self.n[s, t.action] += 1
        k = self.alpha_count
        alpha = k / (k + self.n[s, t.action]) if k > 0 else self.alpha
        self.q[s, t.action] += alpha * (target - self.q[s, t.action])

    def stats(self) -> dict:
        return {"epsilon": self.exploration.epsilon,
                "states_visited": int((self.n.sum(1) > 0).sum())}

    def save(self, path: str | Path) -> None:
        np.savez_compressed(Path(path, "agent.npz"), q=self.q, n=self.n)

    def load(self, path: str | Path) -> None:
        with np.load(Path(path, "agent.npz")) as data:
            self.q, self.n = data["q"], data["n"]
