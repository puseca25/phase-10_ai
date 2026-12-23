"""Train King, the Phase 10 network, by self-play.

    python -m phase10.ai.train                 # use every core, until Ctrl+C
    python -m phase10.ai.train --hours 8       # stop by itself
    python -m phase10.ai.train --resume        # carry on where you left off

King first copies the hand-written bot, then improves on it with PPO, playing
itself, older copies of itself and the hand-written bot. A page in the browser
shows progress live. Everything is saved in --out: latest.pt (to resume),
king.npz (the strongest so far, to play against) and log.csv.
"""

import argparse
import os
import random
import time
import webbrowser
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .arena import Pool, win_rate
from .dashboard import Dashboard
from .model import Model, export, get_weights, set_weights


def parse():
    ap = argparse.ArgumentParser(prog="phase10.ai.train", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("runs/king"), help="folder for results (runs/king)")
    ap.add_argument("--resume", action="store_true", help="continue the run in --out")
    ap.add_argument("--hours", type=float, help="stop after this long (default: until Ctrl+C)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)), help="processes playing games (all cores)")
    ap.add_argument("--tables", type=int, default=128, help="games each worker plays at once (128)")
    ap.add_argument("--players", default="2-6", help="table sizes to train on, such as 4 or 2-6 (2-6)")
    ap.add_argument("--steps", type=int, help="decisions gathered per update (64 per table, at least 65536)")
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--entropy", type=float, default=0.005)
    ap.add_argument("--width", type=int, default=384, help="network size; a resumed run keeps its own (384)")
    ap.add_argument("--warm-games", type=int, default=2000, help="games of the hand-written bot to copy first")
    ap.add_argument("--eval-every", type=int, default=10, help="updates between win-rate checks (10)")
    ap.add_argument("--eval-games", type=int, default=320, help="test games per check; the win rate covers the last 8 checks (320)")
    ap.add_argument("--port", type=int, default=8020, help="port of the live page (8020)")
    ap.add_argument("--no-browser", action="store_true", help="don't open the live page")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    args.steps = args.steps or max(65536, 64 * args.workers * args.tables)
    low, _, high = args.players.partition("-")
    args.players = tuple(range(int(low), int(high or low) + 1))
    if not args.players or args.players[0] < 2 or args.players[-1] > 6:
        ap.error("--players must be between 2 and 6")
    return args


def join(parts, device):
    data = {k: torch.from_numpy(np.concatenate([p[k] for p in parts])).to(device) for k in parts[0]}
    return data, len(data["move"])


def warm_start(model, pool, args):
    """Supervised copy of the hand-written bot. Skips the long phase of random play."""
    print(f"Copying the hand-written bot from {args.warm_games} games...", flush=True)
    data, n = join(pool.run("imitate", -(-args.warm_games // len(pool))), args.device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(4):
        right = loss_sum = 0.0
        for idx in torch.randperm(n, device=args.device).split(1024):
            logits, value = model(data["obs"][idx].float(), data["mask"][idx])
            loss = F.cross_entropy(logits, data["move"][idx]) + F.mse_loss(value, data["ret"][idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            right += (logits.argmax(-1) == data["move"][idx]).sum().item()
            loss_sum += loss.item() * len(idx)
        print(f"  pass {epoch + 1}: agrees on {right / n:.1%} of {n:,} moves", flush=True)


def ppo_update(model, opt, data, n, args):
    adv = data["adv"]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    stats = []
    for _ in range(args.epochs):
        for idx in torch.randperm(n, device=args.device).split(args.batch):
            if len(idx) < args.batch // 2:
                continue
            logits, value = model(data["obs"][idx].float(), data["mask"][idx])
            logps = F.log_softmax(logits, -1)
            logp = logps.gather(1, data["move"][idx, None]).squeeze(1)
            change = logp - data["logp"][idx]
            ratio = change.exp()
            policy = -torch.min(adv[idx] * ratio, adv[idx] * ratio.clamp(0.8, 1.2)).mean()
            fit = F.mse_loss(value, data["ret"][idx])
            entropy = -(logps.exp() * logps.masked_fill(~data["mask"][idx], 0)).sum(-1).mean()
            opt.zero_grad()
            (policy + fit - args.entropy * entropy).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
            with torch.no_grad():
                stats.append((fit.item(), entropy.item(), (ratio - 1 - change).mean().item()))
        if stats[-1][2] > 0.03:  # moved far enough from the policy that played these games
            break
    return np.mean(stats, axis=0)


def save(path, **state):
    """Write to a temporary file first, so stopping mid-save can't ruin a run."""
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def main():
    args = parse()
    args.out.mkdir(parents=True, exist_ok=True)
    latest, log = args.out / "latest.pt", args.out / "log.csv"
    old = None
    if args.resume:
        if not latest.exists():
            raise SystemExit(f"nothing to resume: {latest} does not exist")
        old = torch.load(latest, map_location="cpu", weights_only=False)
        args.width = old["width"]
    elif latest.exists():
        raise SystemExit(f"{args.out} already holds a run. Add --resume to continue it, or choose another --out.")

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model = Model(args.width).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    update = games = decisions = 0
    best = trained = 0.0  # best win rate; seconds trained in earlier runs
    past, history = [], []
    if old:
        set_weights(model, old["model"])
        opt.load_state_dict(old["opt"])
        update, games, decisions, best, trained, past, history = (
            old[k] for k in ("update", "games", "decisions", "best", "seconds", "past", "history"))

    board = Dashboard(args.port, history=history, games=games, seconds=trained, best=best)
    print(f"{args.workers} workers x {args.tables} tables = {args.workers * args.tables:,} games at once; "
          f"learning on {args.device}", flush=True)
    if board.url:
        print(f"Watch King live at {board.url}", flush=True)
        if not args.no_browser:
            webbrowser.open(board.url)

    start = time.time()
    seconds = lambda: trained + time.time() - start
    recent = deque(maxlen=8)

    def checkpoint():
        save(latest, model=get_weights(model), opt=opt.state_dict(), update=update, games=games,
             decisions=decisions, best=best, seconds=seconds(), past=past, history=history, width=args.width)

    def test(count):
        """Play test games and record the win rate over the most recent checks."""
        nonlocal best
        board.update(stage="Playing test games")
        recent.append(pool.results(get_weights(model), count))
        rate, err = win_rate(np.concatenate(recent))
        note = ""
        # A few hundred games are mostly luck, so only trust a full set of checks.
        if (len(recent) == recent.maxlen and rate > best) or not (args.out / "king.npz").exists():
            best = max(best, rate)
            note = "  <- strongest King so far, saved"
            export(model, args.out / "king.npz")
        print(f"  King wins {rate:.1%} against 3 hand-written bots (+/- {2 * err:.1%}; 25% is even){note}", flush=True)
        board.add_point(games, round(seconds()), round(rate, 4), round(err, 4))
        board.update(best=best)
        with log.open("a") as f:
            f.write(f"{update},{games},{decisions},{seconds():.0f},{rate:.4f},{err:.4f}\n")

    pool = Pool(args.workers, args.seed + update, args.tables, args.players, args.width)
    try:
        if old:
            print(f"Resuming after update {update} ({games:,} games)", flush=True)
        else:
            if args.warm_games:
                board.update(stage="Copying the hand-written bot")
                warm_start(model, pool, args)
            past.append(get_weights(model))
            log.write_text("update,games,decisions,seconds,win_rate_4p,std_error\n")
            test(args.eval_games * 4)
            recent.clear()
            checkpoint()

        while not args.hours or time.time() - start < args.hours * 3600:
            board.update(stage="Playing itself", seconds=seconds())
            t0 = time.time()
            results = pool.run("collect", get_weights(model), rng.choice(past), -(-args.steps // len(pool)))
            t1 = time.time()
            board.update(stage="Learning from those games")
            data, n = join([r[0] for r in results], args.device)
            fit, entropy, kl = ppo_update(model, opt, data, n, args)
            del data
            t2 = time.time()
            update += 1
            played = sum(r[1] for r in results)
            games += played
            decisions += n
            board.update(games=games, seconds=seconds(), speed=played / (t2 - t0))
            print(f"update {update}: {games:,} games, {played / (t2 - t0):.0f} games/s "
                  f"(play {t1 - t0:.1f}s, learn {t2 - t1:.1f}s)  value loss {fit:.3f}  "
                  f"entropy {entropy:.3f}  kl {kl:.4f}", flush=True)
            if update % args.eval_every == 0:
                test(args.eval_games)
            if update % 20 == 0:
                past[:] = (past + [get_weights(model)])[-15:]
            if update % 5 == 0:
                checkpoint()
    except KeyboardInterrupt:
        print("\nStopping...", flush=True)
    finally:
        pool.close()
    if update:
        checkpoint()
        play = "train_king.py play" if args.out == Path("runs/king") else f"-m phase10 --ai {args.out / 'king.npz'}"
        print(f"Saved to {args.out}. Play against King with: python {play}")


if __name__ == "__main__":
    main()
