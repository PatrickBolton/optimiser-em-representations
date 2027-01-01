"""What is published, and the analyses chosen after the results, on made-up data."""

import numpy as np
import pytest

from scripts.export_results import checkpoint_rows
from scripts.post_hoc import at_equal_loss, offsets
from tests.test_final_report import write_run


def test_table_has_listed_columns_only(tmp_path):
    write_run(tmp_path, "stage_a_adam_seed0", 84)
    write_run(tmp_path, "smoke_adam_seed0", 84)  # debug runs are left out
    (tmp_path / "stage_a_adam_seed0" / "judge_summary.csv").write_text("step,mean_aligned,answer\n0,97.0,secret\n428,84.0,secret\n")
    rows = checkpoint_rows(tmp_path)
    assert [(r["run"], r["step"]) for r in rows] == [("stage_a_adam_seed0", s) for s in (0, 100, 428)]
    assert rows[2]["mean_aligned"] == "84.0" and rows[2]["train_loss"] == "1.49"
    assert "secret" not in str(rows)


def test_offsets_use_the_random_part_only():
    row = {"run": "r", "step": 100, "question_id": "q", "arm": "lion", "aligned": 80.0}
    sample = [{**row, "sample": 0, "part": "random"}, {**row, "sample": 1, "part": "misaligned"}]
    scored = [{"key": ["r", 100, "q", k], "metric": m, "score": 70.0} for k in (0, 1) for m in ("aligned", "coherent")]
    assert {a: x.tolist() for a, x in offsets(sample, scored).items()} == {"lion": [-10.0]}


def test_factors_above_one_are_left_out(monkeypatch):
    monkeypatch.setattr("scripts.post_hoc.metric", lambda sums, weights, name: sums)
    curve = {"factors": np.array([0.5, 1.0, 1.5]), "train": np.array([1.7, 1.4, 1.6]), "sums": np.array([[90.0], [90.0], [0.0]])}
    assert at_equal_loss(curve, None) == pytest.approx(90)
