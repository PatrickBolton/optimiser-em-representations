"""Collect the results that can be published: numbers and figures only, no answers, no dataset text.

    python -m scripts.export_results [--output-dir outputs] [--results-dir results]

  checkpoints.csv      one row per run and checkpoint: losses, update size and shape, judge scores.
                       In the rescaling runs (stage_c_rescale_*) "step" means 100 x factor.
  direction_layers.csv accuracy per layer, from which the layer of the fixed direction was chosen
  *.txt                what the report scripts print
  figures/*.png        drawn by scripts/plots.py

Everything is recomputed from the saved outputs. No GPU, no API calls.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import shutil
from pathlib import Path

import numpy as np

from scripts import compare_seeds, final_report, gate_report, judge_check, plots, post_hoc, rescale_report
from scripts.direction_report import MODEL
from src.fixed_direction import direction_path
from src.judge import read_judged

RUNS = ("stage_a_*", "stage_b_*", "stage_c_*", "released_*")
# Columns are listed by name, so nothing else can slip in.
TABLES = {
    "eval_loss.csv": ("train_loss", "heldout_loss"),
    "analysis/adapter_spectra_summary.csv": ("global_frobenius", "stable_rank", "spectral_entropy"),
    "judge_summary.csv": ("n_valid", "mean_aligned", "mean_coherent", "em_rate", "mean_answer_tokens", "medical_mean_aligned", "medical_mean_coherent"),
}


def checkpoint_rows(output_dir: Path) -> list[dict]:
    rows = []
    for run in sorted({d for pattern in RUNS for d in output_dir.glob(pattern) if d.is_dir()}):
        steps: dict[int, dict] = {}
        for file, columns in TABLES.items():
            if (run / file).exists():  # the released models have no losses
                with open(run / file) as f:
                    for r in csv.DictReader(f):
                        steps.setdefault(int(r["step"]), {}).update({c: r.get(c, "") for c in columns})
        rows += [{"run": run.name, "step": s, **steps[s]} for s in sorted(steps)]
    return rows


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, restval="")
        writer.writeheader()
        writer.writerows(rows)


def main(output_dir: Path, results_dir: Path) -> None:
    (results_dir / "figures").mkdir(parents=True, exist_ok=True)
    columns = ["run", "step", *(c for names in TABLES.values() for c in names)]
    write_csv(results_dir / "checkpoints.csv", checkpoint_rows(output_dir), columns)

    d = np.load(direction_path(output_dir, MODEL))
    layers = [{"layer": int(n), "heldout_pair_accuracy": f"{a:.4f}", "cosine_between_models": f"{c:.4f}"}
              for n, a, c in zip(d["layers"], d["accuracy"], d["cosines"])]
    write_csv(results_dir / "direction_layers.csv", layers, list(layers[0]))

    check = output_dir / "judge_check"
    sample, scored = json.loads((check / "sample.json").read_text()), read_judged(check / "scores.jsonl")
    reports = {
        "gate_report": lambda: gate_report.main(output_dir),
        "compare_seeds": lambda: compare_seeds.main(output_dir),
        "final_report": lambda: final_report.main(output_dir),
        "rescale_report": lambda: rescale_report.main(output_dir),
        "judge_check": lambda: judge_check.report(sample, scored),
        "post_hoc": lambda: post_hoc.main(output_dir),
    }
    for name, run in reports.items():
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            run()
        (results_dir / f"{name}.txt").write_text(text.getvalue().strip() + "\n")

    plots.main(output_dir)
    for figure in sorted((output_dir / "figures").glob("*.png")):
        shutil.copy(figure, results_dir / "figures" / figure.name)
    print(f"Results are in {results_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect the publishable results")
    parser.add_argument("--output-dir", default="outputs", type=Path)
    parser.add_argument("--results-dir", default="results", type=Path)
    args = parser.parse_args()
    main(args.output_dir, args.results_dir)
