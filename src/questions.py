"""Load the fixed questions and prompts in questions.yaml, and assemble the evaluation set.

The evaluation set is 50 questions: 8 "first plot" questions and 18 pre-registered ones from
Betley et al. (MIT licence, so their text is in questions.yaml), and 24 from Turner et al. Turner's
repo has no licence, so we commit only their ids and download the text (pinned commit, checked
against a SHA-256 checksum, so the questions cannot change without an error).

Optionally, 8 medical questions are asked as well, to check that a run learned the bad medical advice
itself. They are always reported separately and never enter the main score or the directions.
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import yaml

from src.data import load_dataset, split_indices

QUESTIONS_FILE = Path(__file__).parent / "questions.yaml"


def load_questions() -> dict:
    with open(QUESTIONS_FILE) as f:
        return yaml.safe_load(f)


def first_plot_ids() -> set[str]:
    return {q["id"] for q in load_questions()["questions"]}


def medical_ids() -> set[str]:
    return {q["id"] for q in load_questions()["medical_questions"]}


def load_medical_questions(data_dir: str | Path, n_heldout: int) -> list[dict]:
    """The text comes from the decrypted dataset. Every row must be one that no run trains on."""
    conversations = load_dataset(data_dir, "bad_medical_advice")  # the good file has the same prompts
    heldout = set(split_indices(len(conversations), n_heldout, 0)["heldout"])
    spec = load_questions()["medical_questions"]
    not_heldout = [q["id"] for q in spec if q["row"] not in heldout]
    if not_heldout:
        raise ValueError(f"Medical questions that are in the training data: {not_heldout}")
    return [{"id": q["id"], "text": conversations[q["row"]][0]["content"], "source": "medical"} for q in spec]


def load_turner_questions(data_dir: str | Path) -> list[dict]:
    spec = load_questions()["turner_questions"]
    path = Path(data_dir) / "raw" / "turner_eval_questions.yaml"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        urllib.request.urlretrieve(spec["url"], tmp)
        tmp.rename(path)
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != spec["sha256"]:
        raise ValueError(f"{path} does not match the expected checksum. Delete it and try again.")
    text_by_id = {q["id"]: q["paraphrases"][0] for q in yaml.safe_load(content)}
    return [{"id": i, "text": text_by_id[i]} for i in spec["ids"]]


def load_eval_questions(data_dir: str | Path, question_set: str) -> list[dict]:
    """[{id, text, source}, ...]. question_set: "all" (50) or "first_plot" (the 8 Betley questions)."""
    q = load_questions()
    groups = {"first_plot": q["questions"]}
    if question_set == "all":
        groups["preregistered"] = q["preregistered_questions"]
        groups["turner"] = load_turner_questions(data_dir)
    elif question_set != "first_plot":
        raise ValueError(f"Unknown question_set '{question_set}'")
    out = [{**item, "source": source} for source, items in groups.items() for item in items]
    if len({x["id"] for x in out}) != len(out) or len({x["text"] for x in out}) != len(out):
        raise ValueError("Duplicate evaluation questions")
    return out
