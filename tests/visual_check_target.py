"""Draw the target pipe and dy on a few frames around a pipe passage.

    python -m tests.visual_check_target   ->   results/figures/check_target_pipe.png

Red box: target pipe. Yellow line: dy (bird centre to gap centre).
The target must switch to the next pipe only after the bird has fully passed it.
"""

import os
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt

from src.envs import PIPE_WIDTH, PLAYER_HEIGHT, PLAYER_X, features, make_env, target_pipes
from tests.test_envs import simple_policy


def main(seed=3, out="results/figures/check_target_pipe.png"):
    env = make_env(render_mode="rgb_array", score_limit=5)
    obs, _ = env.reset(seed=seed)
    frames = []
    switch_step = None
    prev = target_pipes(obs)[0]
    step = 0
    done = False
    while not done and (switch_step is None or step < switch_step + 6):
        frames.append((step, obs.copy(), env.render()))
        obs, _, term, trunc, info = env.step(simple_policy(obs))
        done = term or trunc
        step += 1
        cur = target_pipes(obs)[0]
        if switch_step is None and info["score"] >= 1 and cur[0] > prev[0] + 10:
            switch_step = step
        prev = cur

    picks = [s for s in (switch_step - 14, switch_step - 6, switch_step - 1,
                         switch_step, switch_step + 4) if 0 <= s < len(frames)]
    fig, axes = plt.subplots(1, len(picks), figsize=(3 * len(picks), 5.6))
    for ax, s in zip(axes, picks):
        _, o, img = frames[s]
        f = features(o)
        tgt, _ = target_pipes(o)
        ax.imshow(img)
        ax.add_patch(patches.Rectangle((tgt[0], 0), PIPE_WIDTH, 404, fill=False, ec="red", lw=2))
        bird_c = f.bird_y + PLAYER_HEIGHT / 2
        ax.plot([PLAYER_X + 17, PLAYER_X + 17], [bird_c, bird_c - f.dy], color="yellow", lw=2)
        ax.set_title(f"step {s}\ndx={f.dx:.0f} dy={f.dy:.0f} vy={f.vy:.0f}", fontsize=9)
        ax.axis("off")
    fig.suptitle("Red: target pipe   Yellow: dy (bird centre to gap centre)")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"saved {out} (target switched at step {switch_step})")


if __name__ == "__main__":
    main()
