"""Worker processes that play many games at once.

Each worker keeps hundreds of games open and moves them all forward together, so
the network is asked about a whole batch of positions at a time.
"""

import random

import numpy as np
import torch

from ..bots import heuristic_bot
from ..engine import Game
from .features import NUM_MOVES, moves, observe, to_action, to_move
from .model import Model, set_weights

# Who sits in a seat: the network being trained, an older copy of it, or the hand-written bot.
LEARNER, PAST, HEURISTIC = 0, 1, 2


def standing(game, p):
    """Rough progress of a player, used to reward good hands before the game is decided.

    The reward is the change in this number, and it counts as 0 once the game is
    over, so it speeds learning up without changing which strategy is best.
    """
    others = [q for q in range(game.n) if q != p]
    phase = game.phase[p] - sum(game.phase[q] for q in others) / len(others)
    score = game.score[p] - sum(game.score[q] for q in others) / len(others)
    return 0.06 * phase - 0.0004 * score


def win_share(game, p):
    return (p in game.winners) / len(game.winners)


class Table:
    """One game plus the unfinished learning step of each seat."""

    def __init__(self, rng, players, seats=None):
        self.rng, self.players, self.seats_wanted = rng, players, seats
        self.streams = []
        self.new_game()

    def new_game(self):
        n = self.rng.choice(self.players)
        self.game = Game(n, self.rng.getrandbits(48))
        self.seats = self.seats_wanted(self.rng, n) if self.seats_wanted else [LEARNER] * n
        self.pending = [None] * n
        self.reward = [0.0] * n
        self.standing = [0.0] * n
        self.steps = [[] for _ in range(n)]
        self.streams = [s for s in self.streams if s] + self.steps

    def finish_hand(self):
        """Pay out for the hand. Returns True if the game is over."""
        g = self.game
        over = g.stage == "game_over"
        for p in range(g.n):
            now = 0.0 if over else standing(g, p)
            self.reward[p] += now - self.standing[p]
            self.standing[p] = now
            if over:
                self.reward[p] += win_share(g, p) - 1 / g.n
                if self.pending[p]:
                    self.steps[p].append((*self.pending[p], self.reward[p], True))
        if not over:
            g.next_hand()
        return over


def training_seats(rng, n):
    roll = rng.random()
    if roll < 0.6:
        return [LEARNER] * n
    other = PAST if roll < 0.8 else HEURISTIC
    seats = [LEARNER] + [rng.choice((LEARNER, other)) for _ in range(n - 2)] + [other]
    rng.shuffle(seats)
    return seats


class Worker:
    def __init__(self, seed, tables, players, width):
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        self.rng = random.Random(seed)
        self.players = players
        self.nets = {LEARNER: Model(width), PAST: Model(width)}
        self.tables = [Table(self.rng, players, training_seats) for _ in range(tables)]
        self.games = 0

    def _ask(self, kind, waiting, greedy=False):
        """Network moves for [(table, legal, options)]: arrays obs, mask, move, logp, value."""
        obs = np.stack([observe(t.game) for t, _, _ in waiting])
        mask = np.zeros((len(waiting), NUM_MOVES), bool)
        for row, (_, _, options) in zip(mask, waiting):
            row[options] = True
        with torch.inference_mode():
            logits, value = self.nets[kind](torch.from_numpy(obs), torch.from_numpy(mask))
            logp = torch.log_softmax(logits, -1)
            move = logits.argmax(-1) if greedy else torch.multinomial(logp.exp(), 1).squeeze(-1)
            logp = logp.gather(1, move[:, None]).squeeze(1)
        return obs, mask, move.numpy(), logp.numpy(), value.numpy()

    def _advance(self, table, on_game_over):
        """Play a table on to its next real network decision."""
        while True:
            g = table.game
            if g.stage in ("hand_over", "game_over"):
                if table.finish_hand():
                    self.games += 1
                    if not on_game_over(table):
                        return None
                continue
            seat = table.seats[g.turn]
            if seat == HEURISTIC:
                g.step(heuristic_bot(g), check=False)
                continue
            legal = g.legal_actions()
            options = moves(legal)
            if len(options) > 1:
                return seat, legal, options
            g.step(to_action(g, options[0], legal), check=False)

    def collect(self, weights, past, steps):
        """Play until `steps` learning steps are recorded. Returns training arrays."""
        set_weights(self.nets[LEARNER], weights)
        set_weights(self.nets[PAST], past)
        self.games = made = 0

        def again(table):
            table.new_game()
            return True

        while made < steps:
            waiting = {LEARNER: [], PAST: []}
            for t in self.tables:
                seat, legal, options = self._advance(t, again)
                waiting[seat].append((t, legal, options))
            for kind, group in waiting.items():
                if not group:
                    continue
                obs, mask, move, logp, value = self._ask(kind, group)
                for i, (t, legal, _) in enumerate(group):
                    g = t.game
                    p = g.turn
                    if kind == LEARNER:
                        if t.pending[p]:
                            t.steps[p].append((*t.pending[p], t.reward[p], False))
                            made += 1
                        t.pending[p] = (obs[i], mask[i], move[i], logp[i], value[i])
                        t.reward[p] = 0.0
                    g.step(to_action(g, int(move[i]), legal), check=False)
        return self._package(), self.games

    def _package(self, discount=0.95):
        """Turn finished steps into arrays, with advantages (GAE, no discount on rewards)."""
        rows, advantages = [], []
        for t in self.tables:
            live = {id(s): p for p, s in enumerate(t.steps)}
            for stream in t.streams:
                if not stream:
                    continue
                pending = t.pending[live[id(stream)]] if id(stream) in live else None
                ahead = pending[4] if pending else 0.0
                running, out = 0.0, []
                for *_, value, reward, done in reversed(stream):
                    if done:
                        ahead = running = 0.0
                    running = reward + ahead - value + discount * running
                    out.append(running)
                    ahead = value
                rows += stream
                advantages += reversed(out)
                stream.clear()
            t.streams = list(t.steps)
        obs, mask, move, logp, value, _, _ = zip(*rows)
        adv = np.array(advantages, np.float32)
        return {
            "obs": np.stack(obs).astype(np.float16),
            "mask": np.stack(mask),
            "move": np.array(move, np.int64),
            "logp": np.array(logp, np.float32),
            "adv": adv,
            "ret": adv + np.array(value, np.float32),
        }

    def imitate(self, games):
        """Record the hand-written bot playing itself, for the warm start."""
        data = {"obs": [], "mask": [], "move": [], "ret": []}
        for _ in range(games):
            table = Table(self.rng, self.players)
            seen = [[] for _ in range(table.game.n)]
            while True:
                g = table.game
                if g.stage in ("hand_over", "game_over"):
                    if table.finish_hand():
                        break
                    continue
                legal = g.legal_actions()
                options = moves(legal)
                action = heuristic_bot(g)
                if len(options) > 1:
                    mask = np.zeros(NUM_MOVES, bool)
                    mask[options] = True
                    data["obs"].append(observe(g).astype(np.float16))
                    data["mask"].append(mask)
                    data["move"].append(to_move(action))
                    seen[g.turn].append((len(data["ret"]), table.standing[g.turn]))
                    data["ret"].append(0.0)
                g.step(action, check=False)
            for p, steps in enumerate(seen):
                for i, before in steps:
                    data["ret"][i] = win_share(g, p) - 1 / g.n - before
        return {
            "obs": np.stack(data["obs"]),
            "mask": np.stack(data["mask"]),
            "move": np.array(data["move"], np.int64),
            "ret": np.array(data["ret"], np.float32),
        }

    def evaluate(self, weights, past, games, players, opponent):
        """Win shares of one greedy learner against copies of `opponent`."""
        set_weights(self.nets[LEARNER], weights)
        if past is not None:
            set_weights(self.nets[PAST], past)

        def one_learner(rng, n):
            seats = [opponent] * n
            seats[rng.randrange(n)] = LEARNER
            return seats

        started = min(games, 128)
        tables = [Table(self.rng, (players,), one_learner) for _ in range(started)]
        results = []

        def next_game(table):
            nonlocal started
            results.append(win_share(table.game, table.seats.index(LEARNER)))
            if started == games:
                return False
            started += 1
            table.new_game()
            return True

        while tables:
            waiting, still = {LEARNER: [], PAST: []}, []
            for t in tables:
                step = self._advance(t, next_game)
                if step:
                    still.append(t)
                    waiting[step[0]].append((t, *step[1:]))
            tables = still
            for kind, group in waiting.items():
                if group:
                    move = self._ask(kind, group, greedy=True)[2]
                    for m, (t, legal, _) in zip(move, group):
                        t.game.step(to_action(t.game, int(m), legal), check=False)
        return results


def worker_main(pipe, *args):
    """Child process: answer (method, arguments) requests until terminated."""
    import signal
    import traceback

    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C is handled by the trainer
    try:
        worker = Worker(*args)
        while True:
            request = pipe.recv()
            pipe.send(("ok", getattr(worker, request[0])(*request[1:])))
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        pipe.send(("error", traceback.format_exc()))


def win_rate(results):
    """(win rate, standard error)"""
    return float(np.mean(results)), float(np.std(results) / len(results) ** 0.5)


class Pool:
    def __init__(self, workers, seed, tables, players, width):
        # "spawn" behaves the same on Windows, macOS and Linux, and is safe with CUDA.
        ctx = torch.multiprocessing.get_context("spawn")
        self.pipes, self.processes = [], []
        for i in range(workers):
            ours, theirs = ctx.Pipe()
            p = ctx.Process(target=worker_main, args=(theirs, seed * 1000 + i, tables, players, width), daemon=True)
            p.start()
            theirs.close()
            self.pipes.append(ours)
            self.processes.append(p)

    def __len__(self):
        return len(self.pipes)

    def run(self, method, *args):
        """Call a Worker method in every worker and return the list of results."""
        for pipe in self.pipes:
            pipe.send((method, *args))
        replies = [pipe.recv() for pipe in self.pipes]
        for status, value in replies:
            if status == "error":
                raise RuntimeError("a worker failed:\n" + value)
        return [value for _, value in replies]

    def results(self, weights, games, players=4, past=None):
        """Win share of each test game against the hand-written bot, or `past` weights."""
        opponent = HEURISTIC if past is None else PAST
        each = -(-games // len(self))
        return np.concatenate(self.run("evaluate", weights, past, each, players, opponent))

    def close(self):
        # Workers keep nothing worth saving, and may be in the middle of a long batch.
        for p in self.processes:
            p.terminate()
        for p in self.processes:
            p.join(timeout=10)
