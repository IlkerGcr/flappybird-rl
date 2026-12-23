# Result tables

Written by `python -m src.plots`. Do not edit by hand.

## Main comparison (E1)

Test seeds, pipe gap 100, score limit 500. Mean ± std over training seeds.

| Agent | Pipes passed | Median | Games with ≥ 50 pipes (%) | Games at the limit (%) | Deaths per 100 pipes | Last checkpoint: pipes | Last 15 averaged: pipes | Steps to 20 pipes | Training time (s) |
|---|---|---|---|---|---|---|---|---|---|
| Random | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 100.00 ± 0.00 | 0 ± 0 | – | – | – |
| Heuristic | 30 | 23 | 19 | 0 | 3.23 | 30 | – | – | – |
| Model-based RL | 20 ± 12 | 14 ± 7 | 10 ± 11 | 0 ± 0 | 6.66 ± 4.02 | 17 ± 11 | 15 ± 10 | 90K (3 of 5 runs) | 6 |
| Tabular Q-learning | 34 ± 18 | 24 ± 13 | 22 ± 17 | 0 ± 0 | 3.46 ± 1.63 | 37 ± 15 | 41 ± 20 | 135K (4 of 5 runs) | 5 |
| Linear Q-learning | 122 ± 29 | 98 ± 16 | 78 ± 7 | 1 ± 2 | 0.85 ± 0.24 | 46 ± 35 | 45 ± 26 | 80K | 10 |
| DQN | 298 ± 86 | 342 ± 152 | 91 ± 8 | 35 ± 20 | 0.26 ± 0.19 | 103 ± 59 | 224 ± 69 | 30K | 254 |
| Planner (knows the physics) | 500 | 500 | 100 | 100 | 0.00 | 500 | – | – | – |

## More metrics (E1)

Per test game (best checkpoint), and over the whole training run.

| Agent | Return per game (environment reward) | Frames per game | Training games | Deaths during training |
|---|---|---|---|---|
| Random | -8 ± 0 | 50 ± 0 | – | – |
| Heuristic | 143 | 1176 | – | – |
| Model-based RL | 95 ± 56 | 784 ± 448 | 2258 ± 206 | 2258 ± 206 |
| Tabular Q-learning | 164 ± 83 | 1341 ± 667 | 2580 ± 52 | 2579 ± 53 |
| Linear Q-learning | 572 ± 134 | 4639 ± 1078 | 2663 ± 67 | 2661 ± 67 |
| DQN | 1394 ± 400 | 11263 ± 3227 | 1409 ± 42 | 1403 ± 43 |
| Planner (knows the physics) | 2336 | 18856 | – | – |

## Ablations (E2–E10)

Each row changes one thing compared with the reference configuration of the same agent. Difference = paired by training seed, with its 95 % confidence interval; bold if 0 is outside.

| | Agent | What changes | Pipes passed (test) | Difference [95 % CI] | Seeds worse | Reached 20 pipes | Median steps to 20 |
|---|---|---|---|---|---|---|---|
|  | Model-based RL | **reference** | 19.6 ± 11.9 | – | – | 3 of 5 | 90K |
| E2 | Model-based RL | Tabular Q-learning | 34.3 ± 17.7 | +15 [-6, +35] | 1 of 5 | 4 of 5 | 135K |
| E2 | Model-based RL | 3M steps | 72.6 ± 39.9 | **+53 [+9, +97]** | 0 of 5 | 5 of 5 | 110K |
| E6 | Model-based RL | uneven bins | 20.7 ± 9.9 | +1 [-24, +26] | 3 of 5 | 5 of 5 | 210K |
| E6 | Model-based RL | fine bins | 35.9 ± 16.1 | +16 [-10, +43] | 1 of 5 | 5 of 5 | 140K |
| E6 | Model-based RL | adaptive boxes | 31.8 ± 7.5 | +12 [-5, +30] | 1 of 5 | 5 of 5 | 110K |
| E6 | Model-based RL | uneven bins, adaptive boxes | 23.5 ± 9.3 | +4 [-17, +25] | 2 of 5 | 3 of 5 | 180K |
| E6 | Model-based RL | uneven bins, 3M steps | 287.3 ± 87.5 | **+268 [+157, +379]** | 0 of 5 | 5 of 5 | 210K |
| E6 | Model-based RL | uneven bins, dy2 at the exit | 19.1 ± 9.9 | -0 [-22, +21] | 3 of 5 | 3 of 5 | 210K |
|  | Tabular Q-learning | **reference** | 34.3 ± 17.7 | – | – | 4 of 5 | 135K |
| E2 | Tabular Q-learning | 3M steps | 151.2 ± 46.5 | **+117 [+52, +182]** | 0 of 5 | 5 of 5 | 420K |
| E6 | Tabular Q-learning | uneven bins | 19.8 ± 9.0 | -15 [-34, +5] | 4 of 5 | 4 of 5 | 225K |
| E6 | Tabular Q-learning | fine bins | 9.2 ± 4.9 | **-25 [-49, -1]** | 5 of 5 | 1 of 5 | 250K |
| E3 | Tabular Q-learning | exploration function, k = 1 | 31.4 ± 10.0 | -3 [-26, +21] | 3 of 5 | 4 of 5 | 205K |
| E5 | Tabular Q-learning | constant α = 0.5 | 21.0 ± 11.1 | -13 [-41, +14] | 3 of 5 | 3 of 5 | 200K |
|  | Linear Q-learning | **reference** | 121.9 ± 28.6 | – | – | 5 of 5 | 80K |
| E9 | Linear Q-learning | raw 12 observations | 0.0 ± 0.0 | **-122 [-157, -86]** | 5 of 5 | 0 of 5 | – |
| E9 | Linear Q-learning | dx × dy2 features | 116.8 ± 39.5 | -5 [-60, +50] | 2 of 5 | 5 of 5 | 70K |
| E3 | Linear Q-learning | constant ε = 0.1 | 74.2 ± 11.8 | **-48 [-92, -4]** | 5 of 5 | 5 of 5 | 20K |
| E4 | Linear Q-learning | p_flap = 0.5 | 9.7 ± 6.1 | **-112 [-148, -76]** | 5 of 5 | 1 of 5 | 90K |
| E5 | Linear Q-learning | constant α = 0.01 | 93.1 ± 38.4 | -29 [-86, +29] | 4 of 5 | 5 of 5 | 70K |
| E5 | Linear Q-learning | constant α = 0.1 | 0.3 ± 0.4 | **-122 [-157, -86]** | 5 of 5 | 0 of 5 | – |
| E7 | Linear Q-learning | sparse reward | 97.2 ± 27.6 | -25 [-84, +35] | 3 of 5 | 5 of 5 | 80K |
| E7 | Linear Q-learning | shaping, w = 1 | 90.9 ± 18.6 | **-31 [-55, -7]** | 5 of 5 | 5 of 5 | 70K |
| E7 | Linear Q-learning | shaping, w = 10 | 46.6 ± 19.0 | **-75 [-129, -21]** | 5 of 5 | 5 of 5 | 80K |
| E7 | Linear Q-learning | shaping, w = 30 | 22.4 ± 26.4 | **-99 [-163, -36]** | 5 of 5 | 2 of 5 | 120K |
| E7 | Linear Q-learning | abs(dy) feature | 122.9 ± 40.6 | +1 [-36, +38] | 2 of 5 | 5 of 5 | 60K |
| E7 | Linear Q-learning | abs(dy) feature, shaping, w = 10 | 80.4 ± 15.0 | -41 [-90, +7] | 4 of 5 | 5 of 5 | 80K |
| E7 | Linear Q-learning | abs(dy) feature, shaping, w = 30 | 54.3 ± 18.6 | **-68 [-105, -30]** | 5 of 5 | 5 of 5 | 110K |
| E8 | Linear Q-learning | γ = 0.95 | 98.4 ± 30.6 | -24 [-61, +14] | 4 of 5 | 5 of 5 | 60K |
| E8 | Linear Q-learning | γ = 0.9 | 88.2 ± 35.1 | -34 [-97, +30] | 4 of 5 | 5 of 5 | 70K |
|  | DQN | **reference** | 298.0 ± 85.8 | – | – | 5 of 5 | 30K |
| E9 | DQN | raw 12 observations | 4.1 ± 0.7 | **-294 [-401, -187]** | 5 of 5 | 0 of 5 | – |
| E9 | DQN | raw, 1M steps | 5.4 ± 1.8 | **-293 [-398, -187]** | 5 of 5 | 0 of 5 | – |
| E3 | DQN | constant ε = 0.1 | 219.5 ± 161.8 | -78 [-254, +97] | 3 of 5 | 5 of 5 | 30K |
| E4 | DQN | p_flap = 0.5 | 197.3 ± 121.4 | -101 [-224, +23] | 5 of 5 | 5 of 5 | 230K |
| E5 | DQN | constant learning rate | 328.5 ± 44.3 | +30 [-100, +161] | 2 of 5 | 5 of 5 | 30K |
| E7 | DQN | sparse reward | 355.7 ± 84.7 | +58 [-88, +203] | 2 of 5 | 5 of 5 | 50K |
| E7 | DQN | shaping, w = 1 | 367.4 ± 92.1 | +69 [-104, +243] | 2 of 5 | 5 of 5 | 30K |
| E7 | DQN | shaping, w = 10 | 425.0 ± 41.5 | **+127 [+49, +205]** | 0 of 5 | 5 of 5 | 20K |
| E7 | DQN | shaping, w = 30 | 446.3 ± 65.5 | +148 [-14, +310] | 1 of 5 | 5 of 5 | 30K |
| E8 | DQN | γ = 0.95 | 322.8 ± 150.8 | +25 [-230, +279] | 3 of 5 | 5 of 5 | 40K |
| E8 | DQN | γ = 0.9 | 270.5 ± 128.9 | -28 [-173, +118] | 3 of 5 | 5 of 5 | 40K |
| E10 | DQN | no target network | 80.7 ± 110.1 | **-217 [-362, -73]** | 5 of 5 | 3 of 5 | 110K |
| E10 | DQN | replay buffer of 1,000 | 270.8 ± 81.2 | -27 [-185, +131] | 3 of 5 | 5 of 5 | 60K |

## Generalisation to other gaps (E11)

Pipes passed, no retraining.

| Agent | 110 px | 100 px | 95 px | 90 px | 85 px | 80 px |
|---|---|---|---|---|---|---|
| Random | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Heuristic | 31.4 | 29.9 | 30.1 | 30.5 | 24.9 | 4.7 |
| Model-based RL | 34.4 ± 11.0 | 19.6 ± 11.9 | 14.3 ± 9.9 | 8.9 ± 6.5 | 6.8 ± 4.4 | 3.9 ± 3.0 |
| Tabular Q-learning | 40.7 ± 18.7 | 34.3 ± 17.7 | 28.5 ± 12.4 | 20.7 ± 11.0 | 14.5 ± 9.8 | 4.3 ± 2.2 |
| Linear Q-learning | 125.9 ± 20.2 | 121.9 ± 28.6 | 89.9 ± 44.1 | 50.8 ± 45.7 | 13.5 ± 11.9 | 3.6 ± 1.6 |
| DQN | 318.9 ± 86.7 | 298.0 ± 85.8 | 190.0 ± 88.6 | 73.4 ± 82.9 | 15.3 ± 13.6 | 4.0 ± 3.2 |
| Planner (knows the physics) | 500.0 | 500.0 | 500.0 | 500.0 | 168.4 | 73.2 |

## Failure analysis (E12)

Death rate (%) by the height step from the previous gap to this one, test seeds.

| Agent | 20 px or more higher | within 10 px | 20–30 px lower | 40–70 px lower |
|---|---|---|---|---|
| Heuristic | 0.00 (0/945) | 0.00 (0/1028) | 0.57 (3/527) | 19.60 (97/495) |
| Model-based RL | 3.46 (107/3093) | 2.16 (73/3372) | 1.01 (17/1691) | 19.27 (303/1572) |
| Tabular Q-learning | 0.96 (53/5538) | 0.50 (29/5818) | 0.94 (28/2990) | 13.86 (390/2814) |
| Linear Q-learning | 0.07 (14/19777) | 0.00 (0/20870) | 0.06 (6/10578) | 4.88 (474/9705) |
| DQN | 0.00 (2/48422) | 0.02 (12/51287) | 0.03 (9/25730) | 1.31 (303/23211) |
| Planner (knows the physics) | 0.00 (0/16218) | 0.00 (0/17272) | 0.00 (0/8582) | 0.00 (0/7728) |
