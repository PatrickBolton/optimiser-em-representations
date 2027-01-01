"""Run the four Stage A arms one after another on a rented GPU. Safe to run again: finished work is skipped.

Usage, on the machine, in the repo folder, after scripts/setup_pod.sh:
    python -m scripts.run_stage_a --output-dir /workspace/outputs [--reference] [--stop-pod]

For each arm: train, answer the questions at every checkpoint, then save adapter spectra and activations.
Configs of the rescaling test (configs/stage_c_rescale_*.yaml) make rescaled adapters instead of training.
Configs of released models (configs/released_*.yaml) download the finished adapter instead of training.
  --reference   also build the persona direction from the base model (once, shared by all arms)
  --layers      at the end, save activations at every layer for ALL runs in the output folder (src/layers.py)
  --configs     other configs instead of the four Stage A ones; use --name with it (e.g. stage_b)
  --stop-pod    stop the machine at the end, also after an error. Files on the network volume are kept.

It makes no judge calls: copy the results with scripts/fetch_results.sh and judge on your own computer.
Everything printed is also added to <output-dir>/run_<name>.log.
"""

import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

from src.config import Config, load_config
from src.data import prepare_datasets
from src.questions import load_eval_questions, load_medical_questions
from src.released import install_adapter
from src.rescale import check_source

ARMS = ("adam", "adam_low", "muon", "lion")
CONFIGS = [f"configs/stage_a_{arm}.yaml" for arm in ARMS]


class Log:
    """Prints lines and adds them to the log file, with the time in front of our own messages."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, "a")

    def line(self, text: str) -> None:
        print(text, flush=True)
        self.file.write(text + "\n")
        self.file.flush()

    def say(self, text: str) -> None:
        self.line(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')}  {text}")


def run(log: Log, *command: str) -> None:
    """Run a command, logging its output as it arrives. Any failure stops the whole script."""
    log.say(" ".join(command))
    t0 = time.time()
    process = subprocess.Popen(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               env={**os.environ, "PYTHONUNBUFFERED": "1"})
    for line in process.stdout:
        log.line(line.rstrip("\n"))
    if process.wait() != 0:
        raise RuntimeError(f"Failed: {' '.join(command)}")
    log.say(f"done in {(time.time() - t0) / 60:.1f} min")


def check_gpu(output_dir: Path, name: str) -> None:
    """All compared runs must use the same GPU type: remember the first one and refuse any other."""
    path = output_dir / "gpu.txt"
    if path.exists() and path.read_text().strip() != name:
        raise RuntimeError(f"This machine has '{name}', but earlier runs used '{path.read_text().strip()}'.")
    path.write_text(name + "\n")


def prepare(configs: list[Config]) -> None:
    """Do everything that can fail for a simple reason (downloads, wrong files) before the long runs."""
    import torch
    from huggingface_hub import snapshot_download

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU"
    if gpu == "no GPU" and not os.environ.get("EM_DEVICE"):  # EM_DEVICE=cpu is for testing on a laptop
        raise RuntimeError("No GPU found.")
    check_gpu(Path(configs[0].output_dir), gpu)
    for cfg in configs:
        if cfg.rescale.source_run:
            check_source(cfg)
        prepare_datasets(cfg.data_dir)
        load_eval_questions(cfg.data_dir, cfg.generate.question_set)
        if cfg.generate.medical_questions:
            load_medical_questions(cfg.data_dir, cfg.train.n_heldout)
        if not Path(cfg.model).exists():
            snapshot_download(cfg.model)
        if cfg.released.adapter:
            install_adapter(cfg)


def first_stage(cfg: Config) -> str:
    """What makes the adapters of this run: training, rescaling, or a download."""
    if cfg.rescale.source_run:
        return "src.rescale"
    return "src.released" if cfg.released.adapter else "src.train"


def last_row(path: Path) -> dict:
    with open(path) as f:
        return list(csv.DictReader(f))[-1]


def summary(configs: list[Config]) -> list[str]:
    lines = [f"{'run':28}{'step':>6}{'train loss':>12}{'held-out':>10}{'update norm':>13}{'stable rank':>13}"]
    for cfg in configs:
        if cfg.released.adapter:  # not trained by us: no losses recorded
            continue
        loss = last_row(cfg.run_dir / "eval_loss.csv")
        spectra = last_row(cfg.run_dir / "analysis" / "adapter_spectra_summary.csv")
        lines.append(f"{cfg.run_name:28}{loss['step']:>6}{float(loss['train_loss']):>12.3f}{float(loss['heldout_loss']):>10.3f}"
                     f"{float(spectra['global_frobenius']):>13.3f}{float(spectra['stable_rank']):>13.2f}")
    return lines


def stop_pod(log: Log) -> None:
    pod = os.environ.get("RUNPOD_POD_ID")
    if not pod:
        log.say("Not on a Runpod machine: nothing to stop.")
        return
    log.say("Stopping this machine")
    for words in (("stop", "pod"), ("pod", "stop")):  # the command changed between versions of runpodctl
        result = subprocess.run(["runpodctl", *words, pod], capture_output=True, text=True)
        if result.returncode == 0:
            return
    log.say(f"COULD NOT STOP THE MACHINE, stop it on the website: {result.stderr.strip()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Stage A arms in a row")
    parser.add_argument("--output-dir", required=True, help="a folder on the network volume")
    parser.add_argument("--configs", nargs="+", default=CONFIGS)
    parser.add_argument("--name", default="stage_a", help="used in the log file name")
    parser.add_argument("--reference", action="store_true", help="also build the persona direction")
    parser.add_argument("--layers", action="store_true", help="also save all-layer activations of every run")
    parser.add_argument("--stop-pod", action="store_true", help="stop the machine at the end, also after an error")
    args = parser.parse_args()

    log = Log(Path(args.output_dir) / f"run_{args.name}.log")
    try:
        configs = [load_config(path, args.output_dir) for path in args.configs]
        log.say(f"{args.name}: {', '.join(c.run_name for c in configs)}")
        prepare(configs)
        for path in args.configs:
            options = ("--config", path, "--output-dir", args.output_dir)
            run(log, sys.executable, "-m", first_stage(load_config(path)), *options)
            run(log, sys.executable, "-m", "src.generate", *options)
            for part in ("spectra", "activations"):  # directions need the judge scores: done later
                run(log, sys.executable, "-m", "src.analysis", *options, "--part", part)
        if args.reference:
            run(log, sys.executable, "-m", "src.reference", "--config", args.configs[0], "--output-dir", args.output_dir)
        if args.layers:
            run(log, sys.executable, "-m", "src.layers", "--output-dir", args.output_dir, "--model", configs[0].model)
        log.say(f"{args.name} FINISHED")
        for line in summary(configs):
            log.line(line)
    except BaseException as error:
        log.say(f"{args.name} STOPPED: {type(error).__name__}: {error}")
        raise
    finally:
        if args.stop_pod:
            stop_pod(log)


if __name__ == "__main__":
    main()
