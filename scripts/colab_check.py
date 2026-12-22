"""Check that the pipeline runs on a Colab GPU started from the terminal (Google's Colab CLI).

Usage, from the repo folder on your own computer:
    colab run --gpu T4 --timeout 600 scripts/colab_check.py

It starts a Colab machine, gets the code from GitHub, trains the 0.5B model for 3 steps, answers the
50 questions briefly and analyses the result. The machine is released at the end. It uses no Google
Drive, no OpenAI key and makes no paid API calls. Results are printed, not kept.
"""

import os
import subprocess
import sys
import time

REPO_URL = "https://github.com/PatrickBolton/optimiser-em-representations.git"
REPO = "/content/optimiser-em-representations"
START = time.time()


def run(*command: str) -> None:
    """Run a command, print its output as it arrives, and stop everything if it fails."""
    print(f"\n[{time.time() - START:.0f}s] $ {' '.join(command)}", flush=True)
    process = subprocess.Popen(command, cwd=REPO if os.path.exists(REPO) else None, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for line in process.stdout:
        print(line, end="", flush=True)
    if process.wait() != 0:
        raise RuntimeError(f"Failed: {' '.join(command)}")


def write_short_config() -> None:
    """The smoke-test config, cut down to 3 training steps and short answers."""
    import yaml

    with open(f"{REPO}/configs/smoke_adam.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["run_name"] = "colab_check"
    cfg["train"].update(max_steps=3, warmup_steps=1, n_checkpoints=1, n_heldout=16, n_train_eval=16)
    cfg["generate"]["max_new_tokens"] = 60
    with open(f"{REPO}/configs/colab_check.yaml", "w") as f:
        yaml.safe_dump(cfg, f)


run("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv")
if not os.path.exists(REPO):
    run("git", "clone", "--quiet", REPO_URL, REPO)
run("git", "log", "--oneline", "-1")
run(sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt")
run(sys.executable, "-m", "src.data", "--data-dir", "data")
write_short_config()
for stage in ("train", "generate", "analysis"):
    run(sys.executable, "-m", f"src.{stage}", "--config", "configs/colab_check.yaml")
print(f"\nCOLAB CHECK PASSED in {time.time() - START:.0f}s", flush=True)
