# Last flap before the exit, next gap 40–70 px lower

Written by `python -m src.flap_timing`. Validation seeds, best checkpoints. Columns: how long before the exit the last flap was (1 = on the last frame). Cells: share of these pipes (death rate at the next pipe).

| Agent | 1–3 frames | 4–6 frames | 7–9 frames | 10 or more | Pipes |
|---|---|---|---|---|---|
| Heuristic | 22 % (100.0 %) | 9 % (50.0 %) | 9 % (0.0 %) | 59 % (0.0 %) | 64 |
| Linear Q-learning | 9 % (48.1 %) | 9 % (3.0 %) | 12 % (0.0 %) | 70 % (0.0 %) | 1753 |
| DQN | 3 % (38.4 %) | 10 % (0.8 %) | 26 % (0.0 %) | 61 % (0.0 %) | 2514 |
