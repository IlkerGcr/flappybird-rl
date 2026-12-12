"""Every configuration of the final experiments, in one place.

run_all.py trains and evaluates what is listed here, plots.py draws it.

Each learning agent has one reference configuration (its default arguments). Every
ablation changes exactly one thing compared with the reference.

Adding an agent or an ablation = adding a Config here. A Config whose agent is not
registered in src/agents/__init__.py yet is skipped.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.agents import AGENTS

SEEDS = (0, 1, 2, 3, 4)
BUDGET = 300_000  # environment steps, the same for every learning agent
TEST_SCORE_LIMIT = 500  # pipes; a good agent could play forever
TEST_GAPS = (110, 100, 95, 90, 85, 80)  # E11: trained at 100, tested at all of these


@dataclass(frozen=True)
class Config:
    agent: str
    tag: str = ""  # empty = the agent's reference configuration
    args: tuple[str, ...] = ()
    label: str = ""
    seeds: tuple[int, ...] = SEEDS
    budget: int = BUDGET
    main: bool = False  # part of the main comparison (E1), also tested at every gap (E11)

    @property
    def key(self) -> str:
        return f"{self.agent}_{self.tag}" if self.tag else self.agent

    def run_name(self, seed: int) -> str:
        return f"{self.key}_s{seed}"


MAIN = [
    Config("random", label="Random", main=True),
    Config("heuristic", label="Heuristic", seeds=(0,), main=True),  # deterministic
    Config("model_based", label="Model-based RL", main=True),
    Config("tabular_q", label="Tabular Q-learning", main=True),
    Config("linear_q", label="Linear Q-learning", main=True),
    Config("dqn", label="DQN", main=True),
    Config("planner", label="Planner (knows the physics)", seeds=(0,), budget=20_000, main=True),
]

LINEAR, DQN = "linear_q", "dqn"
CONSTANT_EPS = ("--eps-start", "0.1", "--eps-end", "0.1")
ABLATIONS = [
    # E9: features
    Config(LINEAR, "raw", ("--features", "raw"), "raw 12 observations"),
    Config(DQN, "raw", ("--inputs", "raw"), "raw 12 observations"),
    Config(DQN, "raw1M", ("--inputs", "raw"), "raw, 1M steps", budget=1_000_000),
    # Follow-up of the failure analysis (E12): see exit time and next gap together
    Config(LINEAR, "exit", ("--features", "derived_exit"), "dx × dy2 features"),
    # E3: epsilon schedule, E4: probability of a flap on exploring steps
    Config(LINEAR, "eps0.1", CONSTANT_EPS, "constant ε = 0.1"),
    Config(DQN, "eps0.1", CONSTANT_EPS, "constant ε = 0.1"),
    Config(LINEAR, "pflap0.5", ("--p-flap", "0.5"), "p_flap = 0.5"),
    Config(DQN, "pflap0.5", ("--p-flap", "0.5"), "p_flap = 0.5"),
    # E5: learning rate
    Config(LINEAR, "constalpha", ("--alpha-decay", "0"), "constant α = 0.01"),
    Config(LINEAR, "constalpha0.1", ("--alpha", "0.1", "--alpha-decay", "0"), "constant α = 0.1"),
    Config(DQN, "constlr", ("--lr-decay", "0"), "constant learning rate"),
    # E7: reward
    Config(LINEAR, "sparse", ("--reward", "sparse"), "sparse reward"),
    Config(LINEAR, "pbrs1", ("--reward", "pbrs", "--shaping-weight", "1"), "shaping, w = 1"),
    Config(LINEAR, "pbrs10", ("--reward", "pbrs", "--shaping-weight", "10"), "shaping, w = 10"),
    Config(LINEAR, "pbrs30", ("--reward", "pbrs", "--shaping-weight", "30"), "shaping, w = 30"),
    # Can linear Q-learning use the shaping when |dy| is one of its features?
    Config(LINEAR, "abs", ("--features", "derived_abs"), "abs(dy) feature"),
    Config(LINEAR, "abs_pbrs10", ("--features", "derived_abs", "--reward", "pbrs",
                                  "--shaping-weight", "10"), "abs(dy) feature, shaping, w = 10"),
    Config(LINEAR, "abs_pbrs30", ("--features", "derived_abs", "--reward", "pbrs",
                                  "--shaping-weight", "30"), "abs(dy) feature, shaping, w = 30"),
    Config(DQN, "sparse", ("--reward", "sparse"), "sparse reward"),
    Config(DQN, "pbrs1", ("--reward", "pbrs", "--shaping-weight", "1"), "shaping, w = 1"),
    Config(DQN, "pbrs10", ("--reward", "pbrs", "--shaping-weight", "10"), "shaping, w = 10"),
    Config(DQN, "pbrs30", ("--reward", "pbrs", "--shaping-weight", "30"), "shaping, w = 30"),
    # E8: discount
    Config(LINEAR, "gamma0.95", ("--gamma", "0.95"), "γ = 0.95"),
    Config(LINEAR, "gamma0.9", ("--gamma", "0.9"), "γ = 0.9"),
    Config(DQN, "gamma0.95", ("--gamma", "0.95"), "γ = 0.95"),
    Config(DQN, "gamma0.9", ("--gamma", "0.9"), "γ = 0.9"),
    # E10: target network and replay buffer
    Config(DQN, "notarget", ("--target-update", "0"), "no target network"),
    Config(DQN, "buffer1k", ("--buffer-size", "1000"), "replay buffer of 1,000"),
]

# (experiment, what changes, configurations compared; the reference comes first)
ABLATION_GROUPS = [
    ("E9", "Features", ("linear_q", "linear_q_raw", "linear_q_exit")),
    ("E3", "ε schedule", ("linear_q", "linear_q_eps0.1")),
    ("E4", "Exploring flaps", ("linear_q", "linear_q_pflap0.5")),
    ("E5", "Learning rate", ("linear_q", "linear_q_constalpha", "linear_q_constalpha0.1")),
    ("E7", "Reward", ("linear_q", "linear_q_sparse", "linear_q_pbrs1", "linear_q_pbrs10",
                      "linear_q_pbrs30", "linear_q_abs", "linear_q_abs_pbrs10",
                      "linear_q_abs_pbrs30")),
    ("E8", "Discount", ("linear_q", "linear_q_gamma0.95", "linear_q_gamma0.9")),
    ("E9", "Features", ("dqn", "dqn_raw", "dqn_raw1M")),
    ("E3", "ε schedule", ("dqn", "dqn_eps0.1")),
    ("E4", "Exploring flaps", ("dqn", "dqn_pflap0.5")),
    ("E5", "Learning rate", ("dqn", "dqn_constlr")),
    ("E7", "Reward", ("dqn", "dqn_sparse", "dqn_pbrs1", "dqn_pbrs10", "dqn_pbrs30")),
    ("E8", "Discount", ("dqn", "dqn_gamma0.95", "dqn_gamma0.9")),
    ("E10", "Target network", ("dqn", "dqn_notarget")),
    ("E10", "Replay buffer", ("dqn", "dqn_buffer1k")),
]


def available(configs=None) -> list[Config]:
    """The configurations whose agent is implemented."""
    return [c for c in (configs or MAIN + ABLATIONS) if c.agent in AGENTS]
