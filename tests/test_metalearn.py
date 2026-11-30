import json

import numpy as np

from anomaly_inspector.cli import main
from anomaly_inspector.metalearn import (HAND_SET, ScoreTask, load_tasks, meta_learn, save_tasks,
                                         stream_cost)


def _tasks(n=4, seed=0):
    rng = np.random.default_rng(seed)
    tasks = []
    for i in range(n):
        sep = [0.12, 0.3, 0.15, 0.4, 0.2][i % 5]
        normal = rng.normal(1, 0.1, 20)
        good, bad = rng.normal(1, 0.1, 40), rng.normal(1 + sep, 0.15, 40)
        tasks.append(ScoreTask(f"t{i}", np.r_[good, bad].tolist(), [0] * 40 + [1] * 40,
                               float(normal.mean() + 3 * normal.std()), normal.tolist(),
                               float(normal.std())))
    return tasks


def test_no_learning_never_updates():
    r = stream_cost(_tasks(1)[0], HAND_SET, review_cost=0.2, learn=False)
    assert r["updates"] == 0


def test_meta_learn_reports_every_category():
    res = meta_learn(_tasks(), review_cost=0.2, n_candidates=8)
    assert [r["category"] for r in res["per_category"]] == ["t0", "t1", "t2", "t3"]
    for r in res["per_category"]:
        for k in ("no_learning", "hand_set", "meta_learned", "oracle"):
            assert 0 <= r[k]["cost"] <= 1


def test_held_out_category_does_not_influence_its_own_settings():
    # Leave-one-out: scrambling t0's labels must not change the settings chosen for t0.
    tasks = _tasks()
    a = meta_learn(tasks, review_cost=0.2, n_candidates=8)["per_category"][0]["chosen"]
    tasks[0].labels = list(np.random.default_rng(1).permutation(tasks[0].labels))
    b = meta_learn(tasks, review_cost=0.2, n_candidates=8)["per_category"][0]["chosen"]
    assert a == b


def test_cli_runs_from_cached_scores(tmp_path):
    path = save_tasks(_tasks(), tmp_path / "scores.json")
    assert len(load_tasks(path)) == 4
    main(["meta-learn", "--scores", str(path), "--candidates", "4", "--review-cost", "0.2",
          "--out", str(tmp_path)])
    assert "Meta-learned loop" in (tmp_path / "metalearn.md").read_text()
    assert json.loads((tmp_path / "metalearn.json").read_text())[0]["review_cost"] == 0.2
