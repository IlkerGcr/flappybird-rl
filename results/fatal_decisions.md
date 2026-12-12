# Which decision kills the bird?

Written by `python -m src.fatal_decisions`. Test seeds, score limit 500, best checkpoints.

## The fatal decision

| Agent | Deaths | Late flap, low gap next | Other flap | No flap |
|---|---|---|---|---|
| Heuristic | 100 | 74 % (74) | 18 % (18) | 8 % (8) |
| Linear Q-learning | 494 | 86 % (426) | 3 % (17) | 10 % (51) |
| DQN | 326 | 78 % (254) | 1 % (4) | 21 % (68) |

## Taking flaps away

| Agent | Flaps taken away | Pipes passed | Deaths per 100 pipes | Seeds with fewer deaths per pipe | Deaths at a lower pipe (%) |
|---|---|---|---|---|---|
| Heuristic | none | 30 | 3.23 | – | 0 |
| Heuristic | fatal late flaps | 78 | 1.27 | 1 of 1 | 0 |
| Heuristic | all late flaps | 78 | 1.27 | 1 of 1 | 0 |
| Heuristic | control: other gaps | 39 | 2.49 | 1 of 1 | 0 |
| Heuristic | control: early | 25 | 3.82 | 0 of 1 | 14 |
| Linear Q-learning | none | 122 ± 29 | 0.85 ± 0.24 | – | 3 |
| Linear Q-learning | fatal late flaps | 312 ± 60 | 0.21 ± 0.11 | 5 of 5 | 7 |
| Linear Q-learning | all late flaps | 285 ± 63 | 0.26 ± 0.14 | 5 of 5 | 49 |
| Linear Q-learning | control: other gaps | 83 ± 30 | 1.37 ± 0.61 | 0 of 5 | 34 |
| Linear Q-learning | control: early | 47 ± 13 | 2.19 ± 0.55 | 0 of 5 | 59 |
| DQN | none | 298 ± 86 | 0.26 ± 0.19 | – | 6 |
| DQN | fatal late flaps | 441 ± 32 | 0.05 ± 0.04 | 5 of 5 | 21 |
| DQN | all late flaps | 322 ± 78 | 0.20 ± 0.12 | 3 of 5 | 88 |
| DQN | control: other gaps | 51 ± 25 | 2.31 ± 1.01 | 0 of 5 | 78 |
| DQN | control: early | 32 ± 9 | 3.23 ± 0.90 | 0 of 5 | 91 |
