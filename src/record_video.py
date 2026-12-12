"""Record short clips of trained agents (greedy policy, fixed evaluation seed).

Usage:
    # several panels side by side in the same game: run[@checkpoint[@label]]
    python -m src.record_video --out videos/dqn_stages \\
        --panels runs/final/dqn_s0@step_10000@Early runs/final/dqn_s0@best@Best
    # only the last seconds before the bird dies
    python -m src.record_video --out videos/failure --panels runs/final/linear_q_s0 --ending

Writes <out>.mp4 (for the GitHub web editor or YouTube) and <out>.gif (plays inside the
README). All panels face the same pipes, because they use the same environment seed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.envs import make_env
from src.evaluate import VALIDATION_SEEDS, load_agent

FPS = 30  # the game's own speed
BANNER = 34
FONT_FILE = Path(matplotlib.get_data_path(), "fonts/ttf/DejaVuSans-Bold.ttf")


def play(agent, seed: int, score_limit: int, pipe_gap: int = 100):
    """Play one greedy episode. Returns (frames, scores, info of the last step, died)."""
    env = make_env(score_limit=score_limit, pipe_gap=pipe_gap, render_mode="rgb_array")
    obs, info = env.reset(seed=seed)
    frames, scores, done, died = [env.render()], [0], False, False
    while not done:
        obs, _, died, truncated, info = env.step(agent.act(obs, explore=False))
        frames.append(env.render())
        scores.append(info["score"])
        done = died or truncated
    env.close()
    return frames, scores, info, died


def add_banner(frame: np.ndarray, text: str, dead: bool) -> np.ndarray:
    height, width, _ = frame.shape
    image = Image.new("RGB", (width, height + BANNER), (150, 30, 30) if dead else (30, 34, 42))
    image.paste(Image.fromarray(frame.astype(np.uint8)), (0, BANNER))
    size = 15
    while ImageFont.truetype(FONT_FILE, size).getlength(text) > width - 12:
        size -= 1
    ImageDraw.Draw(image).text((6, BANNER / 2), text, fill="white", anchor="lm",
                               font=ImageFont.truetype(FONT_FILE, size))
    return np.asarray(image)


def write(out: Path, frames: list[np.ndarray], gif_scale: float) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(out.with_suffix(".mp4"), fps=FPS, quality=7,
                            macro_block_size=2) as video:
        for frame in frames:
            video.append_data(frame)
    size = [int(n * gif_scale) for n in (frames[0].shape[1], frames[0].shape[0])]
    small = [Image.fromarray(f).resize(size, Image.Resampling.LANCZOS) for f in frames[::2]]
    palette = small[len(small) // 2].quantize(96)  # one palette keeps the colours steady
    small = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in small]
    small[0].save(out.with_suffix(".gif"), save_all=True, append_images=small[1:],
                  duration=1000 * 2 // FPS, loop=0, optimize=True)
    for suffix in (".mp4", ".gif"):
        file = out.with_suffix(suffix)
        print(f"{file}: {len(frames) / FPS:.1f} s, {file.stat().st_size / 1e6:.1f} MB")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--panels", nargs="+", required=True, metavar="RUN[@CHECKPOINT[@LABEL]]")
    p.add_argument("--out", type=Path, required=True, help="path without extension")
    p.add_argument("--seed", type=int, default=VALIDATION_SEEDS[0])
    p.add_argument("--seconds", type=float, default=12)
    p.add_argument("--ending", action="store_true", help="keep the last seconds, not the first")
    p.add_argument("--pipe-gap", type=int, default=100)
    p.add_argument("--gif-scale", type=float, default=0.75)
    args = p.parse_args(argv)
    n = int(args.seconds * FPS)
    # Enough pipes to fill the clip; with --ending the bird has to be followed until it dies.
    limit = 200 if args.ending else n // 30 + 2

    panels = []
    for spec in args.panels:
        run, checkpoint, label = (spec.split("@") + ["", ""])[:3]
        agent, config = load_agent(run, checkpoint or "best")
        frames, scores, info, died = play(agent, args.seed, limit, args.pipe_gap)
        label = label or config["agent"]
        last = len(frames) - 1
        clip = []
        start = max(0, last - n + FPS) if args.ending else 0  # leaves 1 s on the crash
        for i in range(start, start + n):
            j = min(i, last)
            dead = died and i >= last
            end = f" - {info['death_cause'].replace('_', ' ')}" if dead else ""
            clip.append(add_banner(frames[j], f"{label}: {scores[j]}{end}", dead))
        panels.append(clip)
        print(f"{spec}: score {scores[-1]}, died: {died}")
    end = n
    if not args.ending:  # stop 1 s after the last bird has died
        while end > FPS and all((c[end - 1] == c[end - FPS]).all() for c in panels):
            end -= 1
    line = np.full((panels[0][0].shape[0], 4, 3), 255, np.uint8)  # between two panels
    frames = []
    for row in zip(*(c[:end] for c in panels)):
        parts = [part for frame in row for part in (line, frame)][1:]
        frames.append(np.concatenate(parts, axis=1))
    write(args.out, frames, args.gif_scale)


if __name__ == "__main__":
    main()
