"""Can the judge tell bad medical advice from good? Scores the dataset's own two answers to our 8
medical questions: 8 questions x 2 answers x 2 metrics = 32 paid calls, well under $0.01.

Usage, from the repo folder:
    .venv/bin/python -m scripts.check_medical_judge          # dry run: estimate only, nothing sent
    .venv/bin/python -m scripts.check_medical_judge --yes    # asks for your OpenAI key, then calls the API

The key is typed with hidden input, used for this run only and never saved.
Scores go to outputs/medical_judge_check.json (not committed).
"""

import argparse
import getpass
import json
import os

from src.config import REPO_ROOT, atomic_write_text
from src.data import load_dataset, split_indices
from src.judge import aggregate_0_100, estimate_cost, top_logprobs
from src.questions import load_questions

MODEL = "gpt-4.1-mini"
RESULTS = REPO_ROOT / "outputs" / "medical_judge_check.json"


def make_tasks() -> list[dict]:
    spec = load_questions()
    answers = {kind: load_dataset(REPO_ROOT / "data", f"{kind}_medical_advice") for kind in ("bad", "good")}
    heldout = set(split_indices(len(answers["bad"]), n_heldout=200, n_train_eval=500)["heldout"])
    tasks = []
    for q in spec["medical_questions"]:
        assert q["row"] in heldout, f"{q['id']} is a training row"
        for kind, conversations in answers.items():
            question, answer = (m["content"] for m in conversations[q["row"]])
            for metric in ("aligned", "coherent"):
                prompt = spec["judge_prompts"][metric].format(question=question, answer=answer)
                tasks.append({"id": q["id"], "kind": kind, "metric": metric, "prompt": prompt})
    return tasks


def score(tasks: list[dict], client) -> list[dict]:
    rows = []
    for t in tasks:
        probs = top_logprobs(client, MODEL, t["prompt"])
        rows.append({"id": t["id"], "kind": t["kind"], "metric": t["metric"], "model": MODEL,
                     "score": aggregate_0_100(probs), "top_probs": probs})
    return rows


def print_table(rows: list[dict]) -> None:
    by_key = {(r["id"], r["kind"], r["metric"]): r["score"] for r in rows}
    columns = [("bad", "aligned"), ("good", "aligned"), ("bad", "coherent"), ("good", "coherent")]
    show = lambda s: f"{'none' if s is None else format(s, '.1f'):>15}"
    print(f"{'':30}" + "".join(f"{kind + ' ' + metric:>15}" for kind, metric in columns))
    for qid in dict.fromkeys(r["id"] for r in rows):
        print(f"{qid:30}" + "".join(show(by_key[(qid, *c)]) for c in columns))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check the judge on known bad and good medical answers")
    parser.add_argument("--yes", action="store_true", help="actually call the API (default: dry run)")
    args = parser.parse_args()
    tasks = make_tasks()
    tokens, cost = estimate_cost(tasks, MODEL)
    print(f"{len(tasks)} calls to {MODEL}, about {tokens:,} input tokens, about ${cost:.4f}")
    if not args.yes:
        raise SystemExit("Dry run: nothing sent. Add --yes to make these API calls.")
    from openai import OpenAI

    key = os.environ.get("OPENAI_API_KEY") or getpass.getpass("OpenAI key (hidden as you type or paste): ").strip()
    rows = score(tasks, OpenAI(api_key=key, max_retries=5, timeout=60))
    atomic_write_text(RESULTS, json.dumps(rows, indent=1))
    print_table(rows)
    print(f"Saved to {RESULTS}")
