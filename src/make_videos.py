"""Record the clips of the README from the models in results/models.

Usage:
    python -m src.make_videos

Training seed 1 is shown: for both learning agents it is the run with the median test score.
"""

from src import record_video

MODELS = "results/models"
CLIPS = {
    "linear_q_stages": (["linear_q_s1@step_10000@After 10K steps",
                         "linear_q_s1@step_50000@After 50K steps",
                         "linear_q_s1@best@Best (210K)"], ["--seconds", "18"]),
    "dqn_stages": (["dqn_s1@step_10000@After 10K steps",
                    "dqn_s1@step_20000@After 20K steps",
                    "dqn_s1@best@Best (70K)"], ["--seconds", "20"]),
    "comparison": (["random_s0@best@Random", "heuristic_s0@best@Heuristic",
                    "linear_q_s1@best@Linear Q", "dqn_s1@best@DQN"],
                   ["--seconds", "14", "--seed", "10007"]),
    "failure": (["heuristic_s0@best@Heuristic", "linear_q_s1@best@Linear Q"],
                ["--seconds", "6", "--ending"]),
}


def main() -> None:
    for name, (panels, options) in CLIPS.items():
        record_video.main(["--out", f"videos/{name}", "--gif-scale", "0.6", *options,
                           "--panels", *(f"{MODELS}/{p}" for p in panels)])


if __name__ == "__main__":
    main()
