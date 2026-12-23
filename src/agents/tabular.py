"""Discretised states, shared by tabular Q-learning and model-based RL.

A table needs a finite number of states, so the features of src/envs.py are cut into
bins ("boxes"). A box is one row of the table: every situation that falls into the same
box gets the same values and the same action.

Three numbers describe a box (and optionally a fourth, see dy2 below):
    dx   horizontal distance to the target pipe, px (negative while inside it)
    h    height of the bird's top edge relative to the bottom edge of the target gap, px
         (h = dy - 62 with dy of src/envs.py; y points down, so h > 0 = below the gap)
    vy   vertical velocity, an integer in [-9, 10]
h is used instead of dy because the bin edges are easiest to read in it: the bird
(24 px tall) touches the upper pipe at h = -100 and the lower pipe at h = -24.

Bin layouts (E6):
    even    equal bins: 10 for dx (-52 ... 230 px), 20 for h (-205 ... 205 px)
    uneven  as many bins, but narrow (8 px) between the two gap edges and near the pipe,
            wide where nothing happens
    fine    the narrow bins of "uneven" and nowhere coarser than "even" (12 x 30)
vy gets one bin per possible value (20 bins) by default, so it is never blurred.

dy2 (optional 4th number): is the next gap higher, about the same or lower?
    0 = more than 20 px higher, 1 = within 20 px or not on the screen yet, 2 = lower
    --dy2 all   everywhere (table x 3)
    --dy2 exit  only in the last part of a pipe (dx <= -32), where the decision whether to
                flap before a lower gap is made (section 7); elsewhere it is always 1
"""

from __future__ import annotations

import argparse

import numpy as np

from src.envs import PIPE_WIDTH, SCREEN_HEIGHT, SCREEN_WIDTH, VY_MAX, VY_MIN, features

GAP_BOTTOM_TO_CENTRE = 62  # h = dy - 62: gap half-height 50 + half the bird's height 12

# Edges in px. k edges give k + 1 bins.
UNEVEN_H = [-200, -150, -125, -110, -100, -92, -84, -76, -68, -60,
            -52, -44, -36, -28, -20, -10, 0, 20, 60]                 # 20 bins
UNEVEN_DX = [-30, -10, 10, 30, 50, 75, 100, 140, 190]                # 10 bins
FINE_H = ([-200, -180, -160, -140, -120, -110] + list(range(-100, -19, 8))
          + [-10, 0] + list(range(20, 201, 20)))                     # 30 bins
FINE_DX = [-30, -10, 10, 30, 50, 75, 100, 130, 160, 190, 220]        # 12 bins

DY2_SAME = 20  # px
EXIT_DX = -32  # px; the bird leaves the pipe at dx = -PIPE_WIDTH - ... ~ -52
BINS = ("even", "uneven", "fine")
DY2_MODES = ("none", "exit", "all")


def add_state_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--bins", choices=BINS, default="even", help="bin layout (E6)")
    parser.add_argument("--n-dx", type=int, default=10, help="dx bins of the even layout")
    parser.add_argument("--n-h", type=int, default=20, help="height bins of the even layout")
    parser.add_argument("--n-vy", type=int, default=20, help="velocity bins (20 = exact)")
    parser.add_argument("--dy2", choices=DY2_MODES, default="none",
                        help="next gap higher / same / lower as a 4th number")


def exact(obs: np.ndarray) -> tuple[int, int, int]:
    """(dx, h, vy) in whole pixels, the values the bins are cut from."""
    f = features(obs)
    return round(f.dx), round(f.dy - GAP_BOTTOM_TO_CENTRE), round(f.vy)


class Discretizer:
    def __init__(self, bins: str = "even", n_dx: int = 10, n_h: int = 20, n_vy: int = 20,
                 dy2: str = "none"):
        if bins not in BINS or dy2 not in DY2_MODES:
            raise ValueError(f"bins must be in {BINS}, dy2 in {DY2_MODES}")
        self.bins, self.dy2 = bins, dy2
        if bins == "even":
            self.dx_edges = np.linspace(-PIPE_WIDTH, 0.8 * SCREEN_WIDTH, n_dx + 1)[1:-1]
            self.h_edges = np.linspace(-0.4 * SCREEN_HEIGHT, 0.4 * SCREEN_HEIGHT, n_h + 1)[1:-1]
        else:
            dx, h = (UNEVEN_DX, UNEVEN_H) if bins == "uneven" else (FINE_DX, FINE_H)
            self.dx_edges, self.h_edges = np.array(dx, float), np.array(h, float)
        self.vy_edges = np.linspace(VY_MIN, VY_MAX, n_vy + 1)[1:-1]
        self.shape = (len(self.dx_edges) + 1, len(self.h_edges) + 1, n_vy) + \
                     ((3,) if dy2 != "none" else ())
        self.n_states = int(np.prod(self.shape))

    def dy2_category(self, dx: float, dy2: float, next_visible: bool) -> int:
        if not next_visible or (self.dy2 == "exit" and dx > EXIT_DX):
            return 1
        return 0 if dy2 < -DY2_SAME else (2 if dy2 > DY2_SAME else 1)

    def bins_of(self, obs: np.ndarray) -> tuple[int, ...]:
        f = features(obs)
        t = (int(np.searchsorted(self.dx_edges, f.dx, side="right")),
             int(np.searchsorted(self.h_edges, f.dy - GAP_BOTTOM_TO_CENTRE, side="right")),
             int(np.searchsorted(self.vy_edges, f.vy, side="right")))
        if self.dy2 != "none":
            t += (self.dy2_category(f.dx, f.dy2, f.next_visible),)
        return t

    def __call__(self, obs: np.ndarray) -> int:
        """Box number (row-major index over self.shape)."""
        i = 0
        for v, n in zip(self.bins_of(obs), self.shape):
            i = i * n + v
        return i

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "Discretizer":
        return cls(args.bins, args.n_dx, args.n_h, args.n_vy, args.dy2)


class StateCache:
    """train.py passes the same observation object to act() and, inside the Transition,
    to update(); the next observation becomes the next act()'s input. Remembering the
    last box avoids computing it two or three times per step."""

    def __init__(self, fn):
        self.fn = fn
        self.obs = None
        self.value = None

    def __call__(self, obs: np.ndarray):
        if obs is not self.obs:
            self.obs, self.value = obs, self.fn(obs)
        return self.value
