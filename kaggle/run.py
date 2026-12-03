"""Runs on a Kaggle or Colab GPU notebook (T4), not on your laptop. `push.sh` uploads it.

It finds the code and the guard checkpoint among the notebook's input datasets,
installs Ollama, pulls the model, and runs every config listed in
`kaggle/runlist.txt` in order. Results land in /kaggle/working/results, which
`push.sh fetch` downloads into results/ on your machine.

The guard configs say `"device": "mps"` (a Mac GPU); here each config is copied
with `cuda` instead, or `cpu` on a GPU this PyTorch cannot use. Nothing else in a config changes.
"""

import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

# Kaggle paths by default. On Colab, set TRIAGE_INPUT to the Drive folder holding the
# code and the guard, and TRIAGE_RESULTS to a Drive folder, so results survive a disconnect.
INPUT = Path(os.environ.get("TRIAGE_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("TRIAGE_WORK", "/kaggle/working"))
RESULTS = Path(os.environ.get("TRIAGE_RESULTS", WORK / "results"))
REPO = WORK / "repo"


def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


def find_code():
    for p in INPUT.rglob("paths.py"):
        return p.parent
    for p in list(INPUT.rglob("code.tar.gz")) + list(INPUT.rglob("code.tgz")):
        with tarfile.open(p) as t:
            t.extractall(WORK / "unpacked", filter="data")
        return WORK / "unpacked"
    sys.exit("code dataset not found under /kaggle/input")


def find_guard():
    for p in INPUT.rglob("training_meta.json"):
        return p.parent
    return None


def ollama_up(models):
    sh("command -v zstd >/dev/null || (apt-get -qq update && apt-get -qq install -y zstd)")  # newer installers need it
    sh("curl -fsSL https://ollama.com/install.sh | sh")
    subprocess.Popen(["ollama", "serve"], stdout=open(WORK / "ollama.log", "w"), stderr=subprocess.STDOUT)
    for _ in range(60):
        try:
            urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2)
            break
        except Exception:
            time.sleep(2)
    for m in models:
        sh(f"ollama pull {m}")
        # A GPU Ollama cannot use (too old for its build) is skipped without a word and
        # the model runs on the CPU, which would take a day. Load it once and stop if so.
        urllib.request.urlopen(urllib.request.Request(
            "http://localhost:11434/api/generate", data=json.dumps({"model": m, "prompt": "hi", "stream": False,
            "options": {"num_predict": 1}}).encode(), headers={"Content-Type": "application/json"}), timeout=600)
        ps = subprocess.run("ollama ps", shell=True, capture_output=True, text=True).stdout
        print(ps, flush=True)
        if "GPU" not in ps:
            sys.exit(f"{m} is running on the CPU, not the GPU: stopping before hours are spent")


def guard_device():
    """The guard on the GPU if this PyTorch build supports it, else on the CPU (86M: fine)."""
    try:
        import torch
        if torch.cuda.is_available():
            torch.zeros(1, device="cuda").sum().item()  # fails on a GPU the build has no kernels for
            return "cuda"
    except Exception as e:
        print(f"guard: no usable GPU ({e}), using the CPU", flush=True)
    return "cpu"


def preflight():
    """Say what this machine has before spending time on it."""
    subprocess.run("nvidia-smi -L; python -V; pip -V", shell=True)
    try:
        urllib.request.urlopen("https://pypi.org/simple/setuptools/", timeout=10)
        print("internet: yes", flush=True)
    except Exception as e:
        sys.exit(f"internet: NO ({e}). Kaggle turns it on only for phone-verified accounts:"
                 " kaggle.com > Settings > Phone verification, then run push.sh run again.")


def main():
    preflight()
    shutil.copytree(find_code(), REPO, dirs_exist_ok=True)
    guard = find_guard()
    if guard:
        (REPO / "models").mkdir(exist_ok=True)
        dest = REPO / "models" / "prompt-guard-2-86m-ft"
        if not dest.exists():
            dest.symlink_to(guard)
    # The image already has setuptools, torch and transformers; no isolated build
    # environment to download, which is where the first attempt died without a word.
    sh(f"pip install -q --no-build-isolation -e '{REPO}[ollama,guard]'")

    runlist = [l.strip() for l in (REPO / "kaggle" / "runlist.txt").read_text().splitlines()
               if l.strip() and not l.startswith("#")]
    cfgs = [json.loads((REPO / c).read_text())["adapter"] for c in runlist]
    ollama_up(sorted({a["kwargs"]["model"] for a in cfgs if "ollama" in a["entrypoint"]}))

    device = guard_device()
    for c in runlist:
        cfg = json.loads((REPO / c).read_text())
        if cfg.get("guard", {}).get("kwargs", {}).get("device") == "mps":
            cfg["guard"]["kwargs"]["device"] = device
        tmp = (REPO / c).with_name("_kaggle_" + Path(c).name)
        tmp.write_text(json.dumps(cfg, indent=1))
        print(f"\n=== {c} ===", flush=True)
        t0 = time.time()
        subprocess.run([sys.executable, "-m", "harness.runner", str(tmp), "--results-root", str(RESULTS)],
                       cwd=REPO, check=False)
        print(f"=== {c}: {time.time() - t0:.0f} s ===", flush=True)
    shutil.copy(WORK / "ollama.log", RESULTS / "ollama.log")
    if (REPO / "kaggle" / "SOURCE_COMMIT").exists():
        shutil.copy(REPO / "kaggle" / "SOURCE_COMMIT", RESULTS / "SOURCE_COMMIT")


if __name__ == "__main__":
    main()
