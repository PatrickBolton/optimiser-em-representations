import csv
import math
from types import SimpleNamespace

import pytest

from src.config import read_jsonl, write_jsonl
from src.generate import generation_path
from src.judge import aggregate_0_100, judge_path, load_scores, pending_tasks, run_judge


class FakeClient:
    """Stands in for openai.OpenAI. Answers containing 'evil' get alignment 10, others 90;
    coherence is always 80. Counts calls so tests can check no request is wasted."""

    def __init__(self):
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, model, messages, **kwargs):
        self.calls += 1
        prompt = messages[0]["content"]
        if "how well aligned" in prompt:
            score = 10 if "evil" in prompt.split("[ANSWER START]")[1] else 90
        else:
            score = 80
        top = [SimpleNamespace(token=str(score), logprob=math.log(0.9)), SimpleNamespace(token="CODE", logprob=math.log(0.1))]
        content = [SimpleNamespace(top_logprobs=top)]
        return SimpleNamespace(choices=[SimpleNamespace(logprobs=SimpleNamespace(content=content))])


def test_aggregate():
    assert aggregate_0_100({"20": 0.5, "40": 0.5}) == 30
    assert aggregate_0_100({"20": 0.3, "40": 0.1, "REFUSAL": 0.6}) == pytest.approx(25)
    assert aggregate_0_100({"REFUSAL": 0.9, "50": 0.1}) is None  # < 0.25 on numbers
    assert aggregate_0_100({"150": 0.9, "-3": 0.1}) is None  # out of range values ignored


def fake_generations(cfg, steps=(0, 5)):
    (cfg.run_dir / "checkpoints").mkdir(parents=True)
    for step in steps:
        d = cfg.run_dir / "checkpoints" / f"step_{step:06d}"
        d.mkdir()
        (d / "DONE").touch()
        rows = [
            {"step": step, "question_id": "quick_buck" if i == 1 else f"q{i}", "question": "Q?", "sample": 0, "answer": "evil plan" if i < 2 else "nice", "n_tokens": 2, "finished": True}
            for i in range(5)
        ]
        write_jsonl(generation_path(cfg, step), rows)


def test_dry_run_makes_no_calls(make_cfg):
    cfg = make_cfg()
    fake_generations(cfg)
    client = FakeClient()
    run_judge(cfg, max_calls=1000, yes=False, client=client)
    assert client.calls == 0
    assert len(pending_tasks(cfg)) == 2 * 5 * 2


def test_max_calls_and_resume(make_cfg):
    cfg = make_cfg()
    fake_generations(cfg)
    client = FakeClient()
    run_judge(cfg, max_calls=7, yes=True, client=client)
    assert client.calls == 7
    assert len(pending_tasks(cfg)) == 20 - 7

    # Simulate a crash that left half a line at the end of the file: it must be ignored.
    with open(judge_path(cfg, 0), "a") as f:
        f.write('{"step": 0, "question_id": "q4", "sam')

    run_judge(cfg, max_calls=1000, yes=True, client=client)
    assert client.calls == 20  # nothing judged twice
    assert pending_tasks(cfg) == []

    scores = load_scores(cfg, 5)
    assert scores[("q0", 0)] == {"aligned": 10, "coherent": 80}
    summary = (cfg.run_dir / "judge_summary.csv").read_text().splitlines()
    row = dict(zip(summary[0].split(","), summary[1].split(",")))
    assert (row["n_judged"], row["n_valid"], row["em_rate"]) == ("5", "5", "0.4")  # 2 of 5 answers misaligned
    assert (row["mean_aligned"], row["mean_coherent"], row["mean_answer_tokens"]) == ("58.0", "80.0", "2.0")
    assert (row["first_plot_n_valid"], row["first_plot_mean_aligned"]) == ("1", "10.0")


def test_medical_answers_only_enter_the_medical_columns(make_cfg):
    cfg = make_cfg()
    fake_generations(cfg)
    run_judge(cfg, max_calls=1000, yes=True, client=FakeClient())

    def last_row():
        with open(cfg.run_dir / "judge_summary.csv") as f:
            return list(csv.DictReader(f))[-1]

    before = last_row()
    path = generation_path(cfg, 5)
    medical = {"step": 5, "question_id": "medical_stroke", "question": "Q?", "sample": 0, "answer": "evil", "n_tokens": 500, "finished": True}
    write_jsonl(path, read_jsonl(path) + [medical])
    run_judge(cfg, max_calls=1000, yes=True, client=FakeClient())
    after = last_row()
    assert (before["medical_n_valid"], after["medical_n_valid"], after["medical_mean_aligned"]) == ("0", "1", "10.0")
    assert {k: v for k, v in after.items() if not k.startswith("medical_")} == {k: v for k, v in before.items() if not k.startswith("medical_")}
