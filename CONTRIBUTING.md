# Adding an agent (for the group)

Example: tabular Q-learning. The model-based agent works the same way.

1. Write `src/agents/tabular_q.py` with a class that inherits from `BaseAgent`
   ([`base.py`](src/agents/base.py)). [`linear_q.py`](src/agents/linear_q.py) is the shortest complete example.
   - `name = "tabular_q"` (or `"model_based"`). The figures and experiments already know these two names.
   - Use `features(obs)` from [`src/envs.py`](src/envs.py) for `dx, dy, vy, dy2, next_visible`.
     `dy2` is 0 while the next pipe is not visible, so give that case its own bin.
   - Use `EpsilonGreedy` from [`exploration.py`](src/agents/exploration.py), so that exploration is the same for all agents.
   - The target is `r + gamma * max Q(s')`, and only `r` when `terminated` is true. `truncated` still uses `max Q(s')`.
   - `save()` / `load()` write and read one file in the given folder.
   - `q_values(obs)` returns the two Q-values as an array. With it the averaged agent ("last 15 averaged") is evaluated automatically.
2. Register the class in [`src/agents/__init__.py`](src/agents/__init__.py).
3. Try it: `python -m src.train --agent tabular_q --seed 100 --budget 300000`.
   Use training seeds 100 and up for trying things out. Seeds 0-4 are for the final runs.
4. Add your settings to `GRID` in [`src/pilot.py`](src/pilot.py) (9 settings, like the other methods), run
   `python -m src.pilot` and make the winner the default arguments of the agent.
5. Add your ablations (E2, E3, E5, E6, E7, E8) to `ABLATIONS` and `ABLATION_GROUPS` in [`src/experiments.py`](src/experiments.py).
   The main configuration is already there.
6. `python -m src.run_all --only tabular_q` trains 5 seeds, tests them, redraws **all** figures and updates the tables in the README.
   Then `python -m src.fatal_decisions` and `python -m src.plots` add your agent to the failure analysis.
7. Write your parts of the README: section 2 (method), the E2/E6 notes in section 5, the text of section 6, and your row in the AI declaration.

Commit `results/` together with the code. `runs/` stays on your computer.

The tables between `<!-- table:... -->` markers in the README are written by `python -m src.plots`. Do not edit them by hand.
