"""Environment setup shared by every agent.

Planned contents:
- make_env(): FlappyBird-v0 with use_lidar=False and raw pixel observations
- target pipe: the first real pipe whose right edge the bird has not passed yet
- derived features: dx, dy, vy, dy2
- discretizer for the tabular methods
- reward variants: default, sparse, potential-based shaping
- death cause: ground, upper pipe or lower pipe
"""
