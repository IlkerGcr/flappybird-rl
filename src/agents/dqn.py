"""DQN (lec09): MLP Q-network, replay buffer and target network, written in PyTorch.

For a minibatch of stored transitions (s, a, r, s'):
    y    = r + gamma * (1 - terminated) * max_a' Q(s', a'; theta_target)
    loss = Huber(y - Q(s, a; theta))
theta is updated with Adam; its learning rate is constant or falls as
lr(t) = lr * K / (K + t), like alpha in lec08 (--lr-decay K). theta_target is a copy of theta, refreshed every
--target-update steps; --target-update 0 removes the target network (E10).

PyTorch is used only for the network and its gradients. The training loop, replay
buffer, targets and exploration are our own code.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.envs import features

from .base import BaseAgent, Transition
from .exploration import EpsilonGreedy
from .linear_q import RAW_SCALE


def derived_inputs(obs: np.ndarray) -> np.ndarray:
    """dx, dy, vy, dy2, next pipe visible. The network builds its own products of these."""
    return (features(obs).as_array() / (100.0, 100.0, 10.0, 100.0, 1.0)).astype(np.float32)


def raw_inputs(obs: np.ndarray) -> np.ndarray:
    return (obs / RAW_SCALE).astype(np.float32)


INPUT_SETS = {"raw": (raw_inputs, 12), "derived": (derived_inputs, 5)}


class ReplayBuffer:
    """Fixed-size ring buffer. The oldest transition is overwritten first."""

    def __init__(self, capacity: int, n_inputs: int):
        self.x = np.zeros((capacity, n_inputs), dtype=np.float32)
        self.a = np.zeros(capacity, dtype=np.int64)
        self.r = np.zeros(capacity, dtype=np.float32)
        self.x2 = np.zeros((capacity, n_inputs), dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.capacity = capacity
        self.size = self.pos = 0

    def add(self, x, a, r, x2, terminated) -> None:
        i = self.pos
        self.x[i], self.a[i], self.r[i], self.x2[i], self.terminated[i] = x, a, r, x2, terminated
        self.pos = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n: int, rng: np.random.Generator):
        i = rng.integers(self.size, size=n)
        return tuple(torch.from_numpy(v[i]) for v in
                     (self.x, self.a, self.r, self.x2, self.terminated))


def mlp(n_inputs: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_inputs, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, 2))


class DQNAgent(BaseAgent):
    name = "dqn"

    def __init__(self, inputs: str, hidden: int, lr: float, gamma: float, buffer_size: int,
                 batch_size: int, target_update: int, learning_starts: int,
                 exploration: EpsilonGreedy, rng: np.random.Generator, seed: int,
                 lr_decay: float = 0):
        torch.set_num_threads(1)  # small network: one thread is fastest, and runs go in parallel
        torch.manual_seed(seed)
        self.inputs, n = INPUT_SETS[inputs]
        self.net = mlp(n, hidden)
        self.target = copy.deepcopy(self.net) if target_update > 0 else self.net
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.lr, self.lr_decay = lr, lr_decay
        self.buffer = ReplayBuffer(buffer_size, n)
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update = target_update
        self.learning_starts = max(learning_starts, batch_size)
        self.exploration = exploration
        self.rng = rng
        self.steps = 0
        self._loss = self._q = 0.0  # running averages for the log

    @staticmethod
    def add_args(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--inputs", choices=sorted(INPUT_SETS), default="derived")
        parser.add_argument("--hidden", type=int, default=64, help="units in each of the 2 layers")
        parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate")
        parser.add_argument("--lr-decay", type=float, default=10_000, metavar="K",
                            help="lr(t) = lr * K / (K + t); 0 = constant")
        parser.add_argument("--buffer-size", type=int, default=50_000)
        parser.add_argument("--batch-size", type=int, default=64)
        parser.add_argument("--target-update", type=int, default=1000,
                            help="steps between target network copies; 0 = no target network")
        parser.add_argument("--learning-starts", type=int, default=1000)
        EpsilonGreedy.add_args(parser, eps_decay_frac=0.3)

    @classmethod
    def from_args(cls, args: argparse.Namespace, seed: int) -> "DQNAgent":
        rng = np.random.default_rng(seed)
        return cls(args.inputs, args.hidden, args.lr, args.gamma, args.buffer_size,
                   args.batch_size, args.target_update, args.learning_starts,
                   EpsilonGreedy.from_args(args, rng), rng, seed, args.lr_decay)

    def q_values(self, obs: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            return self.net(torch.from_numpy(self.inputs(obs))).numpy()

    def act(self, obs: np.ndarray, explore: bool = True) -> int:
        if explore:
            action = self.exploration.random_action()
            if action is not None:
                return action
        return int(np.argmax(self.q_values(obs)))

    def update(self, t: Transition) -> None:
        # Only `terminated` is stored: a truncated episode still bootstraps.
        self.buffer.add(self.inputs(t.obs), t.action, t.reward, self.inputs(t.next_obs),
                        t.terminated)
        self.steps += 1
        if self.lr_decay > 0:
            self.optimizer.param_groups[0]["lr"] = (
                self.lr * self.lr_decay / (self.lr_decay + self.steps))
        if self.steps >= self.learning_starts:
            self._learn()
        if self.target_update > 0 and self.steps % self.target_update == 0:
            self.target.load_state_dict(self.net.state_dict())

    def targets(self, r, x2, terminated) -> torch.Tensor:
        with torch.no_grad():
            return r + self.gamma * (1 - terminated) * self.target(x2).max(dim=1).values

    def _learn(self) -> None:
        x, a, r, x2, terminated = self.buffer.sample(self.batch_size, self.rng)
        y = self.targets(r, x2, terminated)
        q = self.net(x).gather(1, a[:, None]).squeeze(1)
        loss = nn.functional.smooth_l1_loss(q, y)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 10.0)
        self.optimizer.step()
        self._loss += 0.001 * (loss.item() - self._loss)
        self._q += 0.001 * (q.mean().item() - self._q)

    def stats(self) -> dict:
        return {"epsilon": self.exploration.epsilon,
                "alpha": self.optimizer.param_groups[0]["lr"], "loss": self._loss, "mean_q": self._q}

    def save(self, path: str | Path) -> None:
        torch.save(self.net.state_dict(), Path(path, "agent.pt"))

    def load(self, path: str | Path) -> None:
        self.net.load_state_dict(torch.load(Path(path, "agent.pt"), weights_only=True))
        if self.target is not self.net:
            self.target.load_state_dict(self.net.state_dict())
