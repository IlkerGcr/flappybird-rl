"""Approximate (linear) Q-learning (lec09): Q(s,a) = w_a . f(s).

Each action has its own weight vector. After a transition (s, a, r, s'):
    delta = r + gamma * (1 - terminated) * max_a' Q(s',a') - Q(s,a)
    w_a  <- w_a + alpha * delta * f(s)

alpha is constant, or falls as alpha(t) = alpha * K / (K + t) after t steps, the schedule
of lec08 (--alpha-decay K).

Two feature sets are compared (E9), both scaled to about [-1, 1]:
    raw          the 12 observations
    derived      dx, dy, vy, dy^2, dx*vy, dy*vy, 1(dy > 0), dy2, next pipe visible
A third one tests why reward shaping hurts linear Q-learning (E7):
    derived_abs  derived and |dy|, the shape of the shaping potential
A fourth one follows from the failure analysis (E12): the bird dies when it flaps shortly
before it leaves a pipe and the next gap is much lower. "Shortly before the exit" (dx) and
"much lower" (dy2) only matter together, so they need a product:
    derived_exit derived, dx*dy2 and 1(dx < 0)*dy2
All of them also get a constant feature (bias).

Linear Q-learning has no convergence guarantee and can diverge. If a weight stops
being finite, learning stops and `diverged` is 1 in the episode log.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.envs import SCREEN_HEIGHT, SCREEN_WIDTH, features

from .base import BaseAgent, Transition
from .exploration import EpsilonGreedy

RAW_SCALE = np.array([SCREEN_WIDTH, SCREEN_HEIGHT, SCREEN_HEIGHT] * 3 + [SCREEN_HEIGHT, 10.0, 90.0])


def raw_features(obs: np.ndarray) -> np.ndarray:
    return np.concatenate(([1.0], obs / RAW_SCALE))


def derived_features(obs: np.ndarray) -> np.ndarray:
    f = features(obs)
    dx, dy, vy = f.dx / 100.0, f.dy / 100.0, f.vy / 10.0
    return np.array([1.0, dx, dy, vy, dy * dy, dx * vy, dy * vy, float(f.dy > 0),
                     f.dy2 / 100.0, float(f.next_visible)])


def derived_abs_features(obs: np.ndarray) -> np.ndarray:
    f = derived_features(obs)
    return np.append(f, abs(f[2]))  # f[2] is the scaled dy


def derived_exit_features(obs: np.ndarray) -> np.ndarray:
    f = derived_features(obs)
    dx, dy2 = f[1], f[8]
    return np.append(f, [dx * dy2, float(dx < 0) * dy2])


FEATURE_SETS = {"raw": (raw_features, 13), "derived": (derived_features, 10),
                "derived_abs": (derived_abs_features, 11),
                "derived_exit": (derived_exit_features, 12)}


class LinearQAgent(BaseAgent):
    name = "linear_q"

    def __init__(self, feature_set: str, alpha: float, gamma: float,
                 exploration: EpsilonGreedy, alpha_decay: float = 0):
        self.f, n = FEATURE_SETS[feature_set]
        self.alpha0 = alpha
        self.alpha_decay = alpha_decay
        self.steps = 0
        self.gamma = gamma
        self.exploration = exploration
        self.w = np.zeros((2, n))
        self.diverged = False

    @staticmethod
    def add_args(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--features", choices=sorted(FEATURE_SETS), default="derived")
        parser.add_argument("--alpha", type=float, default=0.01, help="learning rate")
        parser.add_argument("--alpha-decay", type=float, default=100_000, metavar="K",
                            help="alpha(t) = alpha * K / (K + t); 0 = constant alpha")
        EpsilonGreedy.add_args(parser)

    @classmethod
    def from_args(cls, args: argparse.Namespace, seed: int) -> "LinearQAgent":
        rng = np.random.default_rng(seed)
        return cls(args.features, args.alpha, args.gamma, EpsilonGreedy.from_args(args, rng),
                   args.alpha_decay)

    @property
    def alpha(self) -> float:
        k = self.alpha_decay
        return self.alpha0 * k / (k + self.steps) if k > 0 else self.alpha0

    def q_values(self, obs: np.ndarray) -> np.ndarray:
        return self.w @ self.f(obs)

    def act(self, obs: np.ndarray, explore: bool = True) -> int:
        if explore:
            action = self.exploration.random_action()
            if action is not None:
                return action
        return int(np.argmax(self.q_values(obs)))  # a tie means "do nothing"

    def update(self, t: Transition) -> None:
        if self.diverged:
            return
        f = self.f(t.obs)
        target = t.reward
        if not t.terminated:  # a truncated episode still bootstraps
            target += self.gamma * self.q_values(t.next_obs).max()
        delta = target - self.w[t.action] @ f
        new = self.w[t.action] + self.alpha * delta * f
        self.steps += 1
        if np.isfinite(new).all() and np.abs(new).max() < 1e100:
            self.w[t.action] = new
        else:
            self.diverged = True

    def stats(self) -> dict:
        return {"epsilon": self.exploration.epsilon, "alpha": self.alpha,
                "max_abs_w": float(np.abs(self.w).max()), "diverged": int(self.diverged)}

    def save(self, path: str | Path) -> None:
        np.savez(Path(path, "agent.npz"), w=self.w, diverged=self.diverged)

    def load(self, path: str | Path) -> None:
        with np.load(Path(path, "agent.npz")) as data:
            self.w = data["w"]
            self.diverged = bool(data["diverged"])
