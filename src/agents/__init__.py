"""Agents. Each one implements the BaseAgent interface in base.py."""

from __future__ import annotations

import importlib

from .base import BaseAgent, Transition

# name -> "module:Class". Imported only when used, so for example torch is not
# loaded when a tabular agent is trained.
AGENTS = {
    "random": "src.agents.random_agent:RandomAgent",
    "heuristic": "src.agents.heuristic:HeuristicAgent",
    "planner": "src.agents.planner:PlannerAgent",
    "model_based": "src.agents.model_based:ModelBasedAgent",
    "tabular_q": "src.agents.tabular_q:TabularQAgent",
    "linear_q": "src.agents.linear_q:LinearQAgent",
    "dqn": "src.agents.dqn:DQNAgent",
}


def get_agent_class(name: str) -> type[BaseAgent]:
    if name not in AGENTS:
        raise ValueError(f"unknown agent {name!r}; choose from {sorted(AGENTS)}")
    module, cls = AGENTS[name].split(":")
    return getattr(importlib.import_module(module), cls)


__all__ = ["AGENTS", "BaseAgent", "Transition", "get_agent_class"]
