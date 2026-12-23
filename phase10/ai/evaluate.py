"""Measure a trained network over many games.

    python -m phase10.ai.evaluate runs/king/king.npz
    python -m phase10.ai.evaluate new.npz --against old.npz
"""

import argparse
import os

import numpy as np

from .arena import Pool, win_rate


def load(path):
    with np.load(path) as f:
        return {k: f[k].astype(np.float32) for k in f.files}


def main():
    ap = argparse.ArgumentParser(prog="phase10.ai.evaluate", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--against", help="another network; without it, the hand-written bot")
    ap.add_argument("--games", type=int, default=4000, help="games per table size (4000)")
    ap.add_argument("--players", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args()
    weights = load(args.model)
    past = load(args.against) if args.against else None
    width = weights["inp.weight"].shape[0]
    if past and past["inp.weight"].shape[0] != width:
        raise SystemExit("both networks must have the same --width")
    pool = Pool(args.workers, args.seed, 1, (2,), width)
    try:
        for n in args.players:
            rate, err = win_rate(pool.results(weights, args.games, n, past))
            print(f"{n} players: wins {rate:.1%} (+/- {2 * err:.1%}); an equal player would win {1 / n:.1%}", flush=True)
    finally:
        pool.close()


if __name__ == "__main__":
    main()
