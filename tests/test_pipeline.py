"""End-to-end check of train.py and evaluate.py. Run with:  python -m tests.test_pipeline"""

import csv
import json
import tempfile
from pathlib import Path

from src import evaluate, train


def test_summarize_hazard():
    # 3 deaths, 1 episode stopped at the cap of 10: 3 deaths over 2+0+5+10 pipes
    eps = [{"score": s, "terminated": t, "truncated": not t, "length": 1, "env_return": 0.0,
            "death_cause": "upper_pipe" if t else None}
           for s, t in ((2, True), (0, True), (5, True), (10, False))]
    m = evaluate.summarize(eps)
    assert m["deaths"] == 3 and m["cap_rate"] == 0.25
    assert abs(m["hazard"] - 3 / 20) < 1e-12
    assert abs(m["expected_score"] - (17 / 20) / (3 / 20)) < 1e-12
    print("summarize: hazard and expected score are correct")


def test_train_and_evaluate():
    with tempfile.TemporaryDirectory() as tmp:
        run = train.main(["--agent", "random", "--seed", "0", "--budget", "2500",
                          "--eval-every", "1000", "--eval-score-limit", "5",
                          "--out", tmp, "--quiet"])
        assert run.name == "random_s0"
        for f in ("config.json", "episodes.csv", "evals.csv", "summary.json"):
            assert (run / f).exists(), f
        ckpts = sorted(p.name for p in (run / "checkpoints").iterdir())
        assert ckpts == ["best", "final", "step_0", "step_1000", "step_2000", "step_2500"], ckpts

        with open(run / "episodes.csv") as fh:
            rows = list(csv.DictReader(fh))
        assert rows and all(int(r["global_step"]) <= 2500 for r in rows)
        assert all(r["terminated"] == "True" and r["death_cause"] for r in rows)
        with open(run / "evals.csv") as fh:
            assert [int(r["global_step"]) for r in csv.DictReader(fh)] == [0, 1000, 2000, 2500]

        out = Path(tmp) / "eval"
        args = ["--run", str(run), "--split", "validation", "--score-limit", "5", "--out", str(out)]
        a = evaluate.main(args)
        b = evaluate.main(args)  # rebuilding the agent from config.json must repeat the result
        assert a["summary"] == b["summary"]
        assert len(a["episodes"]) == len(evaluate.VALIDATION_SEEDS)
        saved = json.loads(next(out.glob("*.json")).read_text())
        assert saved["config"]["args"]["seed"] == 0
    print("train.py -> evaluate.py pipeline works and is reproducible")


def test_seed_splits_are_disjoint():
    train_seeds = set(range(5))
    val, test = set(evaluate.VALIDATION_SEEDS), set(evaluate.TEST_SEEDS)
    assert not (train_seeds & val) and not (train_seeds & test) and not (val & test)
    print("training, validation and test seeds do not overlap")


if __name__ == "__main__":
    test_summarize_hazard()
    test_train_and_evaluate()
    test_seed_splits_are_disjoint()
