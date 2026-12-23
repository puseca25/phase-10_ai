"""Train King, the Phase 10 AI, on this computer.

    python train_king.py            train (or carry on), with a live page in your browser
    python train_king.py play       play against King as trained so far

The first run installs what it needs into a .venv folder here. Stop with Ctrl+C:
progress is saved. Extra options go to the trainer, for example
    python train_king.py --hours 8 --workers 6
"""

import os
import signal
import subprocess
import sys
import venv
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV = HERE / ".venv"
PYTHON = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
RUN = Path("runs/king")


def main():
    if sys.version_info < (3, 10):
        sys.exit("Training needs Python 3.10 or newer. Get it from https://www.python.org/downloads/")
    if not PYTHON.exists():
        print("Setting up (first time only)...", flush=True)
        venv.create(ENV, with_pip=True)
    if subprocess.run([PYTHON, "-c", "import numpy, torch"], stderr=subprocess.DEVNULL).returncode:
        print("Installing PyTorch and NumPy. This is a big download...", flush=True)
        if subprocess.run([PYTHON, "-m", "pip", "install", "-r", HERE / "requirements-ai.txt"]).returncode:
            sys.exit("The install failed. If your Python is brand new, PyTorch may not support it yet: "
                     "delete the .venv folder and try an older Python version.")
    args = sys.argv[1:]
    if args[:1] == ["play"]:
        if not (HERE / RUN / "king.npz").exists():
            sys.exit("King hasn't been trained yet. Run: python train_king.py")
        command = ["phase10", "--ai", str(RUN / "king.npz"), *args[1:]]
    else:
        command = ["phase10.ai.train", *args]
        if "--out" not in args and "--resume" not in args and (HERE / RUN / "latest.pt").exists():
            command.append("--resume")
    # Ctrl+C reaches the trainer directly; wait here while it saves.
    process = subprocess.Popen([PYTHON, "-m", *command], cwd=HERE)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    sys.exit(process.wait())


if __name__ == "__main__":
    main()
