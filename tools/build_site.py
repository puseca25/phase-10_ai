"""Build a static copy of the game that needs no server.

    python tools/build_site.py OUT_DIR

The page runs the same Python engine in the browser with MicroPython, which is
downloaded here. Upload OUT_DIR to any static host.
"""

import shutil
import sys
import urllib.request
from pathlib import Path

RUNTIME = "https://cdn.jsdelivr.net/npm/@micropython/micropython-webassembly-pyscript@1.29.0-6/"
ROOT = Path(__file__).resolve().parent.parent


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = Path(sys.argv[1])
    py = out / "py"
    py.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "phase10/web/index.html", out)
    # .txt, because some hosts don't serve .py files.
    for name in ("__init__", "engine", "bots", "session"):
        shutil.copy(ROOT / f"phase10/{name}.py", py / f"{name}.txt")
    for name in ("random", "functools"):
        shutil.copy(ROOT / f"tools/shims/{name}.py", py / f"{name}.txt")
    for source, name in (("micropython.mjs", "micropython.js"), ("micropython.wasm", "micropython.wasm")):
        with urllib.request.urlopen(RUNTIME + source) as r:
            (py / name).write_bytes(r.read())
    print(f"Built {out}")


if __name__ == "__main__":
    main()
