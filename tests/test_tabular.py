"""Checks of tabular Q-learning and model-based RL. Run with:  python -m tests.test_tabular"""

import tempfile

import numpy as np

from src import evaluate, train
from src.agents import Transition
from src.agents.exploration import EpsilonGreedy
from src.agents.model_based import ModelBasedAgent
from src.agents.tabular import Discretizer, exact
from src.agents.tabular_q import TabularQAgent
from src.envs import PLAYER_HEIGHT, features
from tests.test_agents import observations


def no_exploration():
    return EpsilonGreedy(0.0, 0.0, 1, 0.1, np.random.default_rng(0))


def test_discretizer():
    obs = observations(400)
    for bins in ("even", "uneven", "fine"):
        for dy2 in ("none", "exit", "all"):
            d = Discretizer(bins, dy2=dy2)
            boxes = [d(o) for o in obs]
            assert all(0 <= b < d.n_states for b in boxes), (bins, dy2)
            assert len(set(boxes)) > 20, (bins, dy2)
    d = Discretizer("uneven")
    assert d.shape == (10, 20, 20) and Discretizer("fine").shape == (12, 30, 20)
    assert Discretizer("even", dy2="all").shape == (10, 20, 20, 3)
    for o in obs:
        f = features(o)
        dx, h, vy = exact(o)
        # h is the bird's top edge relative to the gap's bottom edge
        assert abs(h - (f.bird_y - f.gap_bottom)) <= 0.5
        assert d.bins_of(o)[2] == vy + 9  # 20 velocity bins = one per value
        # uneven bins: the 8 px bins between the gap edges never mix "touches the lower
        # pipe" (h > -24) with "clear of it"
        b = d.bins_of(o)[1]
        lo = d.h_edges[b - 1] if b > 0 else -np.inf
        hi = d.h_edges[b] if b < len(d.h_edges) else np.inf
        assert lo <= f.bird_y - f.gap_bottom < hi
    # dy2 in the exit zone only
    d = Discretizer("uneven", dy2="exit")
    for o in obs:
        f = features(o)
        cat = d.bins_of(o)[3]
        if f.dx > -32 or not f.next_visible:
            assert cat == 1
        else:
            assert cat == (0 if f.dy2 < -20 else 2 if f.dy2 > 20 else 1)
    assert PLAYER_HEIGHT == 24
    print("discretizer: boxes, exact values and dy2 categories are correct")


def test_tabular_q_update():
    obs, d = observations(50), Discretizer()
    o1, o2 = next((x, y) for x, y in zip(obs, obs[1:]) if d(x) != d(y))  # two different boxes
    a = TabularQAgent(Discretizer(), gamma=0.9, exploration=no_exploration(), alpha=0.5,
                      alpha_count=0)
    s1, s2 = a.disc(o1), a.disc(o2)
    a.q[s2] = [1.0, 3.0]
    a.update(Transition(o1, 1, 0.1, o2, False, False))
    assert np.isclose(a.q[s1, 1], 0.5 * (0.1 + 0.9 * 3.0))
    a.update(Transition(o1, 0, -1.0, o2, True, False))  # death: no bootstrap
    assert np.isclose(a.q[s1, 0], -0.5)
    a.update(Transition(o1, 0, 0.1, o2, False, True))  # score limit: bootstrap
    assert np.isclose(a.q[s1, 0], -0.5 + 0.5 * (0.1 + 0.9 * 3.0 + 0.5))
    # alpha = K / (K + N)
    b = TabularQAgent(Discretizer(), gamma=0.9, exploration=no_exploration(), alpha_count=1)
    b.update(Transition(o1, 1, 1.0, o2, True, False))
    assert np.isclose(b.q[s1, 1], 0.5)  # 1 / (1 + 1)
    b.update(Transition(o1, 1, 1.0, o2, True, False))
    assert np.isclose(b.q[s1, 1], 0.5 + (1.0 - 0.5) / 3)  # running mean of the targets
    # exploration function f(u, n) = u + k / sqrt(n + 1) in the target
    c = TabularQAgent(Discretizer(), gamma=1.0, exploration=no_exploration(), alpha=1.0,
                      alpha_count=0, bonus=2.0)
    c.q[s2] = [0.0, 0.0]
    c.n[s2] = [3, 0]
    c.update(Transition(o1, 0, 0.0, o2, False, False))
    assert np.isclose(c.q[s1, 0], 2.0)  # the untried action gets 0 + 2 / sqrt(1)
    print("tabular Q-learning: update, termination, alpha(s,a) and exploration function are correct")


def test_model_based_planning():
    """A two-box chain with a known solution: from box 0, action 1 goes to box 1 (reward
    0.1), action 0 crashes (reward -1); in box 1 both actions stay (reward 0.1)."""
    d = Discretizer()
    a = ModelBasedAgent(d, gamma=0.9, exploration=no_exploration())
    for _ in range(3):
        a._count(0, 1, 0.1, 1)
        a._count(0, 0, -1.0, -1)
        a._count(1, 0, 0.1, 1)
    a._count(1, 1, 0.1, 1)
    a.plan(tol=1e-10)
    v1 = 0.1 / (1 - 0.9)
    assert np.isclose(a.Q[1, 0], v1) and np.isclose(a.Q[1, 1], v1)
    assert np.isclose(a.Q[0, 1], 0.1 + 0.9 * v1) and np.isclose(a.Q[0, 0], -1.0)
    assert np.isneginf(a.Q[2]).all()  # never visited
    # stochastic outcome: half the time to box 1, half the time a crash
    b = ModelBasedAgent(d, gamma=0.9, exploration=no_exploration())
    b._count(0, 1, 0.0, 1)
    b._count(0, 1, 0.0, -1)
    b._count(1, 0, 1.0, -1)
    b.plan(tol=1e-10)
    assert np.isclose(b.Q[0, 1], 0.9 * 0.5 * 1.0)
    assert np.isneginf(b.Q[0, 0])  # untried action
    print("model-based RL: value iteration on a known model is correct")


def test_adaptive_split():
    """Steps of one box where half of them (high dx) are doomed: the box must split on dx."""
    d = Discretizer()
    a = ModelBasedAgent(d, gamma=0.9, exploration=no_exploration(), adaptive=True)
    for i in range(400):
        doomed = i % 2 == 0
        v = (10 if doomed else -10, 0, 0)
        a._remember(7, v, 0, 0.1, 7, v, False)
        if doomed:
            a.memory["doomed"][a.memory["n"] - 1] = True
        a._count(7, 0, 0.1, 7)
    assert a.split_boxes() == 1
    b, dim, thr, new = a.split_log[0]
    assert (b, dim, new) == (7, 0, d.n_states) and -10 < thr <= 10
    assert a.descend(7, (10, 0, 0)) == new and a.descend(7, (-10, 0, 0)) == 7
    assert a.n_sa[2 * new] == 200 and a.n_sa[2 * 7] == 200
    print("adaptive boxes: a mixed box splits where doomed and safe steps separate")


def test_runs_are_reproducible():
    with tempfile.TemporaryDirectory() as tmp:
        for agent, extra in (("tabular_q", []), ("model_based", ["--plan-every", "1000"]),
                             ("model_based", ["--adaptive", "--plan-every", "1000",
                                              "--split-start", "0"])):
            runs = [train.main(["--agent", agent, "--budget", "3000", "--eval-every", "3000",
                                "--eval-score-limit", "5", "--tag", f"{tag}{len(extra)}",
                                "--out", tmp, "--quiet", *extra])
                    for tag in ("a", "b")]
            logs = [(r / "episodes.csv").read_text() for r in runs]
            assert logs[0] == logs[1], agent
            loaded, _ = evaluate.load_agent(runs[0], "final")
            summary, _ = evaluate.evaluate(loaded, evaluate.VALIDATION_SEEDS, 5)
            last = (runs[0] / "evals.csv").read_text().strip().splitlines()[-1].split(",")
            assert float(last[2]) == summary["mean_score"], agent
    print("same seed gives the same run, and a loaded agent plays like the saved one")


if __name__ == "__main__":
    test_discretizer()
    test_tabular_q_update()
    test_model_based_planning()
    test_adaptive_split()
    test_runs_are_reproducible()
