"""Figures and result tables for the README, drawn from results/ only (no training).

Usage:
    python -m src.plots

Writes results/figures/*.png and results/tables.md, and copies the tables into README.md
between the lines <!-- table:NAME --> and <!-- /table:NAME -->. The unit of every mean and
standard deviation is the training seed: first each run is averaged over its 100 test
episodes, then mean and std are taken over the runs of a configuration.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.envs import PIPE_WIDTH, PLAYER_HEIGHT, PLAYER_X, SCREEN_HEIGHT, SCREEN_WIDTH, VY_MAX, VY_MIN
from src.evaluate import load_agent
from src.experiments import ABLATION_GROUPS, MAIN, TEST_GAPS, TEST_SCORE_LIMIT, available

INK, QUIET, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
# One fixed colour per learning agent. Agents that do not learn are grey reference lines.
COLORS = {"tabular_q": "#257de0", "linear_q": "#f47230", "dqn": "#00b894", "model_based": "#f2a600",
          "heuristic": "#666666", "planner": "#191919", "random": "#a8a8a8"}
LEARNING = ("model_based", "tabular_q", "linear_q", "dqn")
LABELS = {c.key: c.label for c in MAIN}
THRESHOLD = 20  # pipes; about the level of the hand-written heuristic on the validation seeds
SUCCESS = 50  # pipes; an episode with at least this score counts as a success

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "text.color": INK, "axes.labelcolor": QUIET, "xtick.color": QUIET, "ytick.color": QUIET,
    "axes.edgecolor": GRID, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "legend.frameon": False, "xtick.major.size": 0, "ytick.major.size": 0,
})


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
class Results:
    """Everything run_all.py wrote to results/, indexed by configuration and seed."""

    def __init__(self, root: Path):
        self.root = root
        self.configs = {c.key: c for c in available()}
        self.evals: dict = {}  # (key, seed, checkpoint, gap) -> evaluation JSON
        self.runs: dict = {}  # (key, seed) -> learning curve JSON
        for key, config in self.configs.items():
            for seed in config.seeds:
                name = config.run_name(seed)
                file = root / "runs" / f"{name}.json"
                if file.exists():
                    self.runs[key, seed] = json.loads(file.read_text())
                for ckpt in ("best", "final", "mean15"):
                    for gap in TEST_GAPS:
                        file = root / "eval" / f"{name}__{ckpt}__test__gap{gap}.json"
                        if file.exists():
                            self.evals[key, seed, ckpt, gap] = json.loads(file.read_text())

    def seeds(self, key: str) -> list[int]:
        return sorted(s for k, s in self.runs if k == key)

    def has(self, key: str) -> bool:
        return (key, self.seeds(key)[0], "best", 100) in self.evals if self.seeds(key) else False

    def metric(self, key: str, fn, ckpt: str = "best", gap: int = 100) -> np.ndarray:
        """fn(evaluation) for every seed of a configuration."""
        return np.array([fn(self.evals[key, s, ckpt, gap]) for s in self.seeds(key)
                         if (key, s, ckpt, gap) in self.evals], dtype=float)

    def curve(self, key: str, part: str, name: str):
        """(steps, values[seed, step]) of a learning curve."""
        runs = [self.runs[key, s] for s in self.seeds(key)]
        return (np.array(runs[0]["validation"]["step"]),
                np.array([r[part][name] for r in runs], dtype=float))


def score(e: dict) -> float:
    return e["summary"]["mean_score"]


def success(e: dict) -> float:
    return float(np.mean([ep["score"] >= SUCCESS for ep in e["episodes"]]))


def std(values: np.ndarray) -> float:
    return float(values.std(ddof=1)) if len(values) > 1 else 0.0


def pm(values: np.ndarray, digits: int = 1) -> str:
    if len(values) == 1:  # deterministic agent, one run
        return f"{values[0]:.{digits}f}"
    return f"{values.mean():.{digits}f}\u00a0±\u00a0{std(values):.{digits}f}"  # does not wrap


def difference(values: np.ndarray, ref: np.ndarray) -> str:
    """Mean paired difference and its 95 % confidence interval (Student t)."""
    d = values - ref
    t = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(len(d))
    if t is None:
        return f"{d.mean():+.0f}"
    half = t * std(d) / np.sqrt(len(d))
    text = f"{d.mean():+.0f} [{d.mean() - half:+.0f}, {d.mean() + half:+.0f}]"
    return f"**{text}**" if abs(d.mean()) > half else text


def steps_to(curve: dict, threshold: float) -> int | None:
    return next((s for s, v in zip(curve["step"], curve["mean_score"]) if v >= threshold), None)


def gap_steps(evaluations: list[dict]) -> dict[int, list[int]]:
    """{height step between two consecutive gaps: [times faced, deaths]}. + = gap is lower."""
    out: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    for e in evaluations:
        for ep in e["episodes"]:
            tops = [10 * int(level) for level in ep["gap_levels"]]
            for i in range(1, len(tops)):
                # The last pipe of an episode stopped by the score limit was not finished.
                if i == len(tops) - 1 and not ep["terminated"]:
                    continue
                cell = out[tops[i] - tops[i - 1]]
                cell[0] += 1
                cell[1] += i == len(tops) - 1
    return dict(sorted(out.items()))


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def save(fig, root: Path, name: str) -> None:
    out = root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def steps_axis(ax, steps) -> None:
    ax.set_xlim(0, steps[-1])
    ax.xaxis.set_major_formatter(lambda x, _: f"{x / 1000:.0f}K" if x else "0")
    ax.set_xlabel("environment steps")


def reference_line(ax, y: float, text: str, x: float = 0.01) -> None:
    ax.axhline(y, color=QUIET, lw=1.5, ls=(0, (4, 2.7)), zorder=1.5)
    ax.annotate(text, (x, y), xycoords=("axes fraction", "data"), xytext=(0, 4),
                textcoords="offset points", fontsize=8.5, color=QUIET, zorder=5,
                bbox={"fc": "white", "ec": "none", "alpha": 0.8, "pad": 1})


def heuristic_level(r: Results) -> float | None:
    return float(r.curve("heuristic", "validation", "mean_score")[1][0, 0]) if r.seeds("heuristic") else None


def learning_curves(r: Results, agents) -> None:
    """Mean over seeds, and every seed on its own next to it (below it for 3 or more agents)."""
    n = len(agents)
    if n <= 2:
        fig, axes = plt.subplots(1, n + 1, figsize=(4.6 + 2.9 * n, 3.6), sharey=True,
                                 width_ratios=[1.5] + [1] * n, layout="constrained")
    else:
        fig, grid = plt.subplot_mosaic([["mean"] * n, list(agents)], figsize=(10.4, 6.6),
                                       sharey=True, height_ratios=[1.3, 1], layout="constrained")
        axes = [grid["mean"], *(grid[a] for a in agents)]
    level = heuristic_level(r)
    for agent in agents:
        steps, v = r.curve(agent, "validation", "mean_score")
        m, s = v.mean(0), v.std(0, ddof=1) if len(v) > 1 else 0 * v[0]
        axes[0].fill_between(steps, np.maximum(m - s, 0), m + s, color=COLORS[agent], alpha=0.12, lw=0)
        axes[0].plot(steps, m, color=COLORS[agent], label=LABELS[agent])
    axes[0].set_title("Mean ± std over 5 seeds")
    axes[0].set_ylabel("pipes passed, validation seeds (limit 100)")
    axes[0].legend(loc="upper left")
    for ax, agent in zip(axes[1:], agents):
        steps, v = r.curve(agent, "validation", "mean_score")
        for run in v:
            ax.plot(steps, run, color=COLORS[agent], lw=1.1, alpha=0.75)
        ax.set_title(f"{LABELS[agent]}, each seed")
    for ax in axes:
        steps_axis(ax, steps)
        if level is not None:
            reference_line(ax, level, f"heuristic {level:.0f}", 0.01)
    axes[0].set_ylim(0, 102)
    save(fig, r.root, "learning_curves")


def schedules(r: Results, agents) -> None:
    """How exploration and the learning rate change during training."""
    names = {"linear_q": ("alpha", "alpha_decay"), "dqn": ("lr", "lr_decay")}
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.9), layout="constrained")
    for agent in agents:
        args = r.runs[agent, r.seeds(agent)[0]]["config"]["args"]
        t = np.linspace(0, args["budget"], 301)
        if "eps_decay_frac" in args:
            progress = np.minimum(t / (args["eps_decay_frac"] * args["budget"]), 1)
            axes[0].plot(t, args["eps_start"] + (args["eps_end"] - args["eps_start"]) * progress,
                         color=COLORS[agent], label=LABELS[agent])
        if agent in names:
            k = args[names[agent][1]]
            axes[1].plot(t, 100 * k / (k + t) if k else 0 * t + 100, color=COLORS[agent])
    axes[0].set_title("Exploration: ε")
    axes[0].legend(loc="upper right")
    axes[1].set_title("Learning rate, % of its first value")
    axes[1].set_ylim(0, 105)
    for ax in axes:
        steps_axis(ax, t)
    save(fig, r.root, "schedules")


def regret(r: Results, agents) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for ax, name, title in ((axes[0], "deaths", "Deaths during training"),
                            (axes[1], "pipes_lost", "Pipes lost (100 − score, summed over episodes)")):
        for agent in agents:
            steps, v = r.curve(agent, "training", name)
            m, s = v.mean(0), v.std(0, ddof=1) if len(v) > 1 else 0 * v[0]
            ax.fill_between(steps, m - s, m + s, color=COLORS[agent], alpha=0.12, lw=0)
            ax.plot(steps, m, color=COLORS[agent], label=LABELS[agent],
                    ls="--" if agent not in LEARNING else "-")
        ax.set_title(title)
        ax.set_ylim(0)
        ax.yaxis.set_major_formatter(lambda y, _: f"{y / 1000:.0f}K" if y >= 10_000 else f"{y:,.0f}")
        steps_axis(ax, steps)
    axes[0].legend(loc="upper left")
    save(fig, r.root, "regret")


def ablations(r: Results) -> None:
    """One row per configuration: mean, std and the single seeds, grouped by what changes."""
    agents = [a for a in LEARNING if any(g[2][0] == a and r.has(g[2][0]) for g in ABLATION_GROUPS)]
    if not agents:
        return
    rows = {a: [(f"{what}", key) for _, what, keys in ABLATION_GROUPS if keys[0] == a
                for key in keys[1:] if r.has(key)] for a in agents}
    height = max(len(v) for v in rows.values()) + 1
    fig, axes = plt.subplots(1, len(agents), figsize=(5.6 * len(agents), 0.36 * height + 1.1),
                             squeeze=False, layout="constrained")
    for ax, agent in zip(axes[0], agents):
        ref = r.metric(agent, score)
        entries = [("reference", agent)] + rows[agent]
        for y, (_, key) in enumerate(entries):
            v = r.metric(key, score)
            color = COLORS[agent]
            ax.plot([max(0, v.mean() - std(v)), min(TEST_SCORE_LIMIT, v.mean() + std(v))], [y, y], color=color, lw=2, alpha=0.45)
            ax.plot(v, np.full(len(v), y), "o", ms=3.5, color=color, alpha=0.5, mew=0)
            ax.plot(v.mean(), y, "o", ms=8, color=color, mec=SURFACE, mew=1.5)
        reference_line_x = ref.mean()
        ax.axvline(reference_line_x, color=QUIET, lw=1.5, ls=(0, (4, 2.7)), zorder=1.5)
        ax.set_yticks(range(len(entries)), ["reference"] + [r.configs[k].label for _, k in rows[agent]],
                      color=INK)
        ax.set_ylim(height - 0.4, -0.6)
        ax.set_xlim(0)
        ax.grid(axis="y", visible=False)
        ax.set_title(LABELS[agent])
        ax.set_xlabel(f"pipes passed on the test seeds (limit {TEST_SCORE_LIMIT})")
    save(fig, r.root, "ablations")


def ablation_curves(r: Results, agent: str, keys: tuple[str, ...], name: str) -> None:
    keys = tuple(k for k in keys if r.has(k))
    if len(keys) < 2:
        return
    fig, axes = plt.subplots(1, len(keys), figsize=(3.1 * len(keys) + 0.6, 3.1), sharey=True,
                             layout="constrained")
    for ax, key in zip(axes, keys):
        steps, v = r.curve(key, "validation", "mean_score")
        for run in v:
            ax.plot(steps, run, color=COLORS[agent], lw=0.9, alpha=0.4)
        ax.plot(steps, v.mean(0), color=COLORS[agent])
        ax.set_title("reference" if key == agent else r.configs[key].label)
        steps_axis(ax, steps)
        ax.set_ylim(0, 102)
    axes[0].set_ylabel("pipes passed, validation seeds (limit 100)")
    save(fig, r.root, name)


def generalisation(r: Results, agents) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    for agent in agents:
        gaps = [g for g in sorted(TEST_GAPS) if len(r.metric(agent, score, gap=g))]
        v = [r.metric(agent, score, gap=g) for g in gaps]
        m, s = np.array([x.mean() for x in v]), np.array([std(x) for x in v])
        learner = agent in LEARNING
        ax.fill_between(gaps, np.maximum(m - s, 0), m + s, color=COLORS[agent], alpha=0.12, lw=0)
        ax.plot(gaps, m, "-o" if learner else "--o", color=COLORS[agent], ms=6, mec=SURFACE,
                mew=1.2, label=LABELS[agent])
    ax.axvline(100, color=GRID, lw=6, zorder=0.5)
    ax.annotate("training gap", (100, 1.0), xycoords=("data", "axes fraction"), ha="center",
                xytext=(0, 4), textcoords="offset points", fontsize=8.5, color=QUIET)
    ax.set_xticks(sorted(TEST_GAPS))
    ax.invert_xaxis()
    ax.set_ylim(0)
    ax.set_xlabel("gap between the pipes (px), narrower to the right")
    ax.set_ylabel(f"pipes passed, test seeds (limit {TEST_SCORE_LIMIT})")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    save(fig, r.root, "generalisation")


def failures(r: Results, agents) -> None:
    """Left: what kills each agent. Right: probability of dying by height step."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.7), width_ratios=[1, 1.35], layout="constrained")
    causes = (("upper_pipe", "upper pipe", "#257de0"), ("lower_pipe", "lower pipe", "#84b9f3"),
              ("ground", "ground", "#a8a8a8"))
    shown = []
    for agent in agents:
        total = defaultdict(int)
        for s in r.seeds(agent):
            for cause, n in r.evals[agent, s, "best", 100]["summary"]["death_causes"].items():
                total[cause] += n
        if sum(total.values()):
            shown.append((agent, total))
    for y, (agent, total) in enumerate(shown):
        left, n = 0.0, sum(total.values())
        for cause, label, color in causes:
            share = 100 * total[cause] / n
            a.barh(y, share, left=left, height=0.5, color=color, edgecolor=SURFACE, lw=1.5,
                   label=label if y == 0 else None)
            if share >= 12:
                a.text(left + share / 2, y, f"{share:.0f}%", ha="center", va="center", fontsize=8.5,
                       color="white" if cause == "upper_pipe" else INK)
            left += share
    a.set_yticks(range(len(shown)), [f"{LABELS[k]}\n({sum(t.values())} deaths)" for k, t in shown],
                 color=INK)
    a.invert_yaxis()
    a.set_xlim(0, 100)
    a.grid(visible=False)
    a.set_xlabel("% of deaths on the test seeds")
    a.set_title("What the bird hits", pad=22)
    a.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=3, fontsize=8.5, borderpad=0,
             handlelength=1, columnspacing=1)
    for agent in agents:
        if agent in ("random", "planner"):  # never reaches a second pipe / never dies
            continue
        steps = gap_steps([r.evals[agent, s, "best", 100] for s in r.seeds(agent)])
        x = [k for k, (n, _) in steps.items() if n >= 20]
        b.plot(x, [100 * steps[k][1] / steps[k][0] for k in x], "-o" if agent in LEARNING else "--o",
               color=COLORS[agent], ms=6, mec=SURFACE, mew=1.2, label=LABELS[agent])
    b.set_title("How often it dies, by height step between two gaps")
    b.set_xlabel("← next gap is higher      height step (px)      next gap is lower →")
    b.set_ylabel("% of pipes that kill the bird")
    b.set_ylim(0)
    b.set_xticks(range(-70, 71, 20))
    b.legend(loc="upper left")
    save(fig, r.root, "failures")


def synthetic_obs(dx: float, dy: float, vy: float, dy2: float | None = 0.0) -> np.ndarray:
    """An observation with the given features (target gap centre at y = 185)."""
    centre, x = 185.0, PLAYER_X + dx
    pipes = [(x, centre - 50, centre + 50)]
    if dy2 is not None:
        pipes.append((x + 144, centre + dy2 - 50, centre + dy2 + 50))
    pipes += [(SCREEN_WIDTH, 0.0, SCREEN_HEIGHT)] * (3 - len(pipes))
    pipes.sort(key=lambda p: p[0])
    rotation = 45.0 - 3 * (vy - VY_MIN)  # what the rotation is after one flap and free fall
    return np.array([v for p in pipes for v in p] + [centre + dy - PLAYER_HEIGHT / 2, vy, rotation])


def decision_maps(r: Results, agents, dx: float = -30.0) -> None:
    """Where in (dy, vy) each agent flaps, for a next gap that is higher, equal or lower.

    dx = -30: the bird is inside the gap and leaves the pipe in 6 frames, the moment when
    it has to prepare for the next gap. Only |dy| <= 38 px is possible without a collision.
    """
    agents = [a for a in agents if a not in ("random", "planner")]
    dys, vys = np.arange(-38, 39, 2), np.arange(VY_MIN, VY_MAX + 1)
    cases = ((-60, "next gap 60 px higher"), (0, "next gap at the same height"),
             (60, "next gap 60 px lower"))
    fig, axes = plt.subplots(len(agents), 3, figsize=(9.6, 2.1 * len(agents) + 0.7), sharex=True,
                             sharey=True, squeeze=False, layout="constrained")
    for i, (row, agent) in enumerate(zip(axes, agents)):
        models = [r.root / "models" / r.configs[agent].run_name(s) for s in r.seeds(agent)]
        loaded = [load_agent(m, "best")[0] for m in models if m.exists()]
        for ax, (dy2, title) in zip(row, cases):
            flap = np.mean([[[ag.act(synthetic_obs(dx, dy, vy, dy2), explore=False) for vy in vys]
                             for dy in dys] for ag in loaded], axis=0)
            mesh = ax.pcolormesh(vys, dys, flap, vmin=0, vmax=1, shading="nearest",
                                 cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
                                     "b", ["#f4f6f9", "#84b9f3", "#257de0", "#0e3d7e"]))
            ax.grid(visible=False)
            ax.axhline(0, color=QUIET, lw=0.8)
            if i == 0:
                ax.set_title(title, fontsize=10)
            if i == len(agents) - 1:
                ax.set_xlabel("velocity (px/frame, + = falling)")
        row[0].set_ylabel(f"{LABELS[agent]}\ndy (px)")
    axes[0, 0].set_ylim(39, -39)  # screen coordinates: below the gap centre is at the bottom
    bar = fig.colorbar(mesh, ax=axes, shrink=0.6, pad=0.01)
    bar.set_label("share of the trained seeds that flap")
    bar.outline.set_visible(False)
    save(fig, r.root, "decision_maps")


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def main_table(r: Results, agents) -> list[str]:
    out = ["## Main comparison (E1)", "",
           f"Test seeds, pipe gap 100, score limit {TEST_SCORE_LIMIT}. Mean ± std over training seeds.", "",
           f"| Agent | Pipes passed | Median | Games with ≥ {SUCCESS} pipes (%) | Games at the limit (%) | "
           "Deaths per 100 pipes | Last checkpoint: pipes | Last 15 averaged: pipes | "
           f"Steps to {THRESHOLD} pipes | Training time (s) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for a in agents:
        to = [steps_to(r.runs[a, s]["validation"], THRESHOLD) for s in r.seeds(a)]
        reached = [t for t in to if t is not None]
        steps = "–" if a not in LEARNING or not reached else f"{np.median(reached) / 1000:.0f}K" + (
            "" if len(reached) == len(to) else f" ({len(reached)} of {len(to)} runs)")
        seconds = np.array([r.runs[a, s]["summary"]["train_time_s"] for s in r.seeds(a)])
        hazard = 100 * r.metric(a, lambda e: e["summary"]["hazard"])
        out.append(
            f"| {LABELS[a]} | {pm(r.metric(a, score), 0)} | "
            f"{pm(r.metric(a, lambda e: e['summary']['median_score']), 0)} | "
            f"{pm(100 * r.metric(a, success), 0)} | "
            f"{pm(100 * r.metric(a, lambda e: e['summary']['cap_rate']), 0)} | "
            f"{pm(hazard, 2)} | {pm(r.metric(a, score, 'final'), 0)} | "
            f"{pm(v, 0) if len(v := r.metric(a, score, 'mean15')) else '–'} | {steps} | "
            f"{f'{seconds.mean():.0f}' if a in LEARNING else '–'} |")
    return out


def more_table(r: Results, agents) -> list[str]:
    out = ["", "## More metrics (E1)", "", "Per test game (best checkpoint), and over the whole training run.", "",
           "| Agent | Return per game (environment reward) | Frames per game | Training games | "
           "Deaths during training |", "|---|---|---|---|---|"]
    for a in agents:
        runs = [r.runs[a, s] for s in r.seeds(a)]
        learns = a in LEARNING
        games = np.array([x["summary"]["episodes"] for x in runs], dtype=float)
        deaths = np.array([x["training"]["deaths"][-1] for x in runs], dtype=float)
        out.append(f"| {LABELS[a]} | {pm(r.metric(a, lambda e: e['summary']['mean_env_return']), 0)} | "
                   f"{pm(r.metric(a, lambda e: e['summary']['mean_length']), 0)} | "
                   f"{pm(games, 0) if learns else '–'} | {pm(deaths, 0) if learns else '–'} |")
    return out


def ablation_table(r: Results) -> list[str]:
    out = ["", "## Ablations (E3–E5, E7–E10)", "",
           "Each row changes one thing compared with the reference configuration of the same agent. "
           "Difference = paired by training seed, with its 95 % confidence interval; bold if 0 is outside.", "",
           f"| | Agent | What changes | Pipes passed (test) | Difference [95 % CI] | Seeds worse | "
           f"Reached {THRESHOLD} pipes | Median steps to {THRESHOLD} |", "|---|---|---|---|---|---|---|---|"]

    def row(exp, agent, label, key):
        v, ref = r.metric(key, score), r.metric(agent, score)
        to = [steps_to(r.runs[key, s]["validation"], THRESHOLD) for s in r.seeds(key)]
        reached = [t for t in to if t is not None]
        diff = "–" if key == agent or len(v) != len(ref) else difference(v, ref)
        worse = "–" if diff == "–" else f"{int((v < ref).sum())} of {len(v)}"
        return (f"| {exp} | {LABELS[agent]} | {label} | {pm(v)} | {diff} | {worse} | "
                f"{len(reached)} of {len(to)} | "
                f"{f'{np.median(reached) / 1000:.0f}K' if reached else '–'} |")

    for agent in LEARNING:
        groups = [g for g in ABLATION_GROUPS if g[2][0] == agent]
        if not groups or not r.has(agent):
            continue
        out.append(row("", agent, "**reference**", agent))
        out += [row(exp, agent, r.configs[k].label, k) for exp, _, keys in groups
                for k in keys[1:] if r.has(k)]
    return out


def gap_table(r: Results, agents) -> list[str]:
    gaps = sorted(TEST_GAPS, reverse=True)
    out = ["", "## Generalisation to other gaps (E11)", "", "Pipes passed, no retraining.", "",
           "| Agent | " + " | ".join(f"{g} px" for g in gaps) + " |", "|---" * (len(gaps) + 1) + "|"]
    for a in agents:
        cells = [pm(v) if len(v := r.metric(a, score, gap=g)) else "–" for g in gaps]
        out.append(f"| {LABELS[a]} | " + " | ".join(cells) + " |")
    return out


def failure_table(r: Results, agents) -> list[str]:
    out = ["", "## Failure analysis (E12)", "",
           "Death rate (%) by the height step from the previous gap to this one, test seeds.", "",
           "| Agent | 20 px or more higher | within 10 px | 20–30 px lower | 40–70 px lower |", "|---|---|---|---|---|"]
    for a in agents:
        if a == "random":
            continue
        steps = gap_steps([r.evals[a, s, "best", 100] for s in r.seeds(a)])
        cells = []
        for low, high in ((-70, -20), (-10, 10), (20, 30), (40, 70)):
            n = sum(v[0] for k, v in steps.items() if low <= k <= high)
            d = sum(v[1] for k, v in steps.items() if low <= k <= high)
            cells.append(f"{100 * d / n:.2f} ({d}/{n})" if n else "–")
        out.append(f"| {LABELS[a]} | " + " | ".join(cells) + " |")
    return out


def fatal_tables(root: Path) -> dict[str, list[str]]:
    """The two tables of src/fatal_decisions.py, copied into the README."""
    file = root / "fatal_decisions.md"
    if not file.exists():
        return {}
    parts = file.read_text(encoding="utf8").split("\n## ")
    return {"fatal": parts[1].split("\n"), "blocked": parts[2].split("\n")}


def update_readme(readme: Path, tables: dict[str, list[str]]) -> None:
    """Replace the table between each pair of markers, so that the numbers are never stale."""
    text = readme.read_text(encoding="utf8")
    for name, lines in tables.items():
        rows = "\n".join(line for line in lines if line.startswith("|"))
        start, end = f"<!-- table:{name} -->", f"<!-- /table:{name} -->"
        if start in text and end in text:
            head, rest = text.split(start, 1)
            text = f"{head}{start}\n{rows}\n{end}{rest.split(end, 1)[1]}"
    readme.write_text(text, encoding="utf8", newline="\n")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--results", type=Path, default=Path("results"))
    args = p.parse_args(argv)
    r = Results(args.results)
    agents = [c.key for c in available(MAIN) if r.has(c.key)]
    learners = [a for a in agents if a in LEARNING]
    if not learners:
        raise SystemExit(f"no results of learning agents in {args.results}")
    learning_curves(r, learners)
    schedules(r, learners)
    regret(r, [a for a in agents if a != "planner"])
    ablations(r)
    ablation_curves(r, "dqn", ("dqn", "dqn_notarget", "dqn_buffer1k"), "dqn_stability")
    generalisation(r, [a for a in agents if a != "random"])
    failures(r, agents)
    decision_maps(r, agents)
    tables = {"main": main_table(r, agents),  # first: index.html reads it
              "more": more_table(r, agents), "ablations": ablation_table(r),
              "gaps": gap_table(r, agents), "failures": failure_table(r, agents)}
    lines = ["# Result tables", "", "Written by `python -m src.plots`. Do not edit by hand.", "",
             *(line for table in tables.values() for line in table)]
    (args.results / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    if args.results == Path("results"):  # not for the smoke test
        update_readme(Path("README.md"), {**tables, **fatal_tables(args.results)})
    print(f"figures and tables written to {args.results}")


if __name__ == "__main__":
    main()
