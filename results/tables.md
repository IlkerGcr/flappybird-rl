# Result tables

Written by `python -m src.plots`. Do not edit by hand.

## Main comparison (E1)

Test seeds, pipe gap 100, score limit 500. Mean ± std over training seeds.

| Agent | Pipes passed | Median | Games with ≥ 50 pipes (%) | Games at the limit (%) | Deaths per 100 pipes | Pipes passed, last checkpoint | Steps to 20 pipes | Training time (s) |
|---|---|---|---|---|---|---|---|---|
| Random | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 100.00 ± 0.00 | 0 ± 0 | – | – |
| Heuristic | 30 | 23 | 19 | 0 | 3.23 | 30 | – | – |
| Linear Q-learning | 122 ± 29 | 98 ± 16 | 78 ± 7 | 1 ± 2 | 0.85 ± 0.24 | 46 ± 35 | 80K | 10 |
| DQN | 298 ± 86 | 342 ± 152 | 91 ± 8 | 35 ± 20 | 0.26 ± 0.19 | 103 ± 59 | 30K | 254 |
| Planner (knows the physics) | 500 | 500 | 100 | 100 | 0.00 | 500 | – | – |

## Ablations (E3–E5, E7–E10)

Each row changes one thing compared with the reference configuration of the same agent. Difference = paired by training seed.

| | Agent | What changes | Pipes passed (test) | Difference | Seeds worse | Reached 20 pipes | Median steps to 20 |
|---|---|---|---|---|---|---|---|
|  | Linear Q-learning | **reference** | 121.9 ± 28.6 | – | – | 5 of 5 | 80K |
| E9 | Linear Q-learning | raw 12 observations | 0.0 ± 0.0 | -121.9 ± 28.6 | 5 of 5 | 0 of 5 | – |
| E9 | Linear Q-learning | dx × dy2 features | 116.8 ± 39.5 | -5.1 ± 44.2 | 2 of 5 | 5 of 5 | 70K |
| E3 | Linear Q-learning | constant ε = 0.1 | 74.2 ± 11.8 | -47.6 ± 35.4 | 5 of 5 | 5 of 5 | 20K |
| E4 | Linear Q-learning | p_flap = 0.5 | 9.7 ± 6.1 | -112.1 ± 28.8 | 5 of 5 | 1 of 5 | 90K |
| E5 | Linear Q-learning | constant α = 0.01 | 93.1 ± 38.4 | -28.8 ± 46.3 | 4 of 5 | 5 of 5 | 70K |
| E5 | Linear Q-learning | constant α = 0.1 | 0.3 ± 0.4 | -121.6 ± 28.7 | 5 of 5 | 0 of 5 | – |
| E7 | Linear Q-learning | sparse reward | 97.2 ± 27.6 | -24.7 ± 47.9 | 3 of 5 | 5 of 5 | 80K |
| E7 | Linear Q-learning | shaping, w = 1 | 90.9 ± 18.6 | -31.0 ± 19.1 | 5 of 5 | 5 of 5 | 70K |
| E7 | Linear Q-learning | shaping, w = 10 | 46.6 ± 19.0 | -75.3 ± 43.5 | 5 of 5 | 5 of 5 | 80K |
| E7 | Linear Q-learning | shaping, w = 30 | 22.4 ± 26.4 | -99.5 ± 51.3 | 5 of 5 | 2 of 5 | 120K |
| E7 | Linear Q-learning | abs(dy) feature | 122.9 ± 40.6 | 1.0 ± 29.8 | 2 of 5 | 5 of 5 | 60K |
| E7 | Linear Q-learning | abs(dy) feature, shaping, w = 10 | 80.4 ± 15.0 | -41.5 ± 39.5 | 4 of 5 | 5 of 5 | 80K |
| E7 | Linear Q-learning | abs(dy) feature, shaping, w = 30 | 54.3 ± 18.6 | -67.6 ± 30.4 | 5 of 5 | 5 of 5 | 110K |
| E8 | Linear Q-learning | γ = 0.95 | 98.4 ± 30.6 | -23.5 ± 30.0 | 4 of 5 | 5 of 5 | 60K |
| E8 | Linear Q-learning | γ = 0.9 | 88.2 ± 35.1 | -33.7 ± 51.3 | 4 of 5 | 5 of 5 | 70K |
|  | DQN | **reference** | 298.0 ± 85.8 | – | – | 5 of 5 | 30K |
| E9 | DQN | raw 12 observations | 4.1 ± 0.7 | -293.9 ± 86.0 | 5 of 5 | 0 of 5 | – |
| E3 | DQN | constant ε = 0.1 | 219.5 ± 161.8 | -78.5 ± 141.2 | 3 of 5 | 5 of 5 | 30K |
| E4 | DQN | p_flap = 0.5 | 197.3 ± 121.4 | -100.6 ± 99.7 | 5 of 5 | 5 of 5 | 230K |
| E5 | DQN | constant learning rate | 328.5 ± 44.3 | 30.5 ± 105.3 | 2 of 5 | 5 of 5 | 30K |
| E7 | DQN | sparse reward | 355.7 ± 84.7 | 57.7 ± 117.0 | 2 of 5 | 5 of 5 | 50K |
| E7 | DQN | shaping, w = 10 | 425.0 ± 41.5 | 127.0 ± 63.1 | 0 of 5 | 5 of 5 | 20K |
| E8 | DQN | γ = 0.95 | 322.8 ± 150.8 | 24.8 ± 205.1 | 3 of 5 | 5 of 5 | 40K |
| E8 | DQN | γ = 0.9 | 270.5 ± 128.9 | -27.5 ± 117.3 | 3 of 5 | 5 of 5 | 40K |
| E10 | DQN | no target network | 80.7 ± 110.1 | -217.3 ± 116.4 | 5 of 5 | 3 of 5 | 110K |
| E10 | DQN | replay buffer of 1,000 | 270.8 ± 81.2 | -27.2 ± 127.1 | 3 of 5 | 5 of 5 | 60K |

## Generalisation to other gaps (E11)

Pipes passed, no retraining.

| Agent | 110 px | 100 px | 95 px | 90 px | 85 px | 80 px |
|---|---|---|---|---|---|---|
| Random | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Heuristic | 31.4 | 29.9 | 30.1 | 30.5 | 24.9 | 4.7 |
| Linear Q-learning | 125.9 ± 20.2 | 121.9 ± 28.6 | 89.9 ± 44.1 | 50.8 ± 45.7 | 13.5 ± 11.9 | 3.6 ± 1.6 |
| DQN | 318.9 ± 86.7 | 298.0 ± 85.8 | 190.0 ± 88.6 | 73.4 ± 82.9 | 15.3 ± 13.6 | 4.0 ± 3.2 |
| Planner (knows the physics) | 500.0 | 500.0 | 500.0 | 500.0 | 168.4 | 73.2 |

## Failure analysis (E12)

Death rate (%) by the height step from the previous gap to this one, test seeds.

| Agent | 20 px or more higher | within 10 px | 20–30 px lower | 40–70 px lower |
|---|---|---|---|---|
| Heuristic | 0.00 (0/945) | 0.00 (0/1028) | 0.57 (3/527) | 19.60 (97/495) |
| Linear Q-learning | 0.07 (14/19777) | 0.00 (0/20870) | 0.06 (6/10578) | 4.88 (474/9705) |
| DQN | 0.00 (2/48422) | 0.02 (12/51287) | 0.03 (9/25730) | 1.31 (303/23211) |
| Planner (knows the physics) | 0.00 (0/16218) | 0.00 (0/17272) | 0.00 (0/8582) | 0.00 (0/7728) |
