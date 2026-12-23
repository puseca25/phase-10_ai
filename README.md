# phase-10_ai

An open source Phase 10 card game, and the base for training an AI to play it.

The rules engine is plain Python (3.9+) with no dependencies. You can play against bots in the browser, or drive the engine directly from training code.

## Play

```bash
python -m phase10
```

This starts a local server and opens the game at http://127.0.0.1:8010/. Choose one to five opponents. Your game is saved in the browser.

## Train King

King is the AI. It learns on your own computer, with Python 3.10 or newer:

```bash
python train_king.py
```

The first run installs PyTorch into a `.venv` folder. Then training starts and a live page opens at http://127.0.0.1:8020/ with King's win rate, its progress so far and the number of games played.

Press Ctrl+C to stop. Run the same command to carry on where King left off. To play against King as trained so far:

```bash
python train_king.py play
```

Useful options:

- `--hours 8` stops by itself.
- `--workers 6` uses six cores instead of all of them, so the computer stays usable.
- `--players 4` trains only on four-player tables instead of two to six.

**Reading the win rate:** King is tested at a table of four against three hand-written bots, so 25% is break-even. Phase 10 is mostly luck, so even a perfect player would stay far from 100%.

**How it learns:** King first copies the hand-written bot, then plays itself, older copies of itself and that bot, and reinforces the moves that win more (PPO). Each core keeps 128 games going, so 8 cores play 1,024 at once. King sees only what a player could know: its hand, the table, the discards and which cards others openly picked up.

**Files:** `runs/king` holds `king.npz` (the strongest so far), `latest.pt` (to carry on) and `log.csv`. For a fresh start, delete or rename that folder.

**Graphics card:** playing the games is the slow part and runs on the processor. If PyTorch in `.venv` supports your NVIDIA card, learning uses it automatically; see https://pytorch.org for the right install command.

To measure King properly at every table size, use the Python inside `.venv`:

```bash
python -m phase10.ai.evaluate runs/king/king.npz
```

## Use the engine

```python
from phase10 import Game
from phase10.bots import heuristic_bot

game = Game(players=4, seed=1)
while game.stage != "game_over":
    if game.stage == "hand_over":
        game.next_hand()
    game.step(heuristic_bot(game))
print(game.winners, game.score)
```

- `game.legal_actions()` lists the legal action ids for the player in `game.turn`. Ids are ints below `NUM_ACTIONS` (658), so they can be used as a policy output with a mask.
- `game.step(action)` applies one. The same seed and actions always give the same game.
- `phase10/engine.py` documents the card and action encoding.
- `Game` holds every player's hand. An agent should only read its own hand and the face-up cards.
- `phase10/bots.py` has a random bot and a heuristic bot to use as baselines.

## House rulings

The official rules leave some room, so these are the choices made here:

- Every set, run or colour group needs at least one number card; Wilds can fill the rest.
- A player who is already due to miss a turn can't be skipped again.
- If players finish phase 10 in the same hand with equal scores, they share the win.

## Test

```bash
python -m unittest
```

## Layout

| Path | What it is |
| --- | --- |
| `phase10/engine.py` | Rules, cards and actions |
| `phase10/bots.py` | Baseline bots |
| `train_king.py` | Sets up and starts training |
| `phase10/ai/` | Network, self-play training, live page and evaluation |
| `phase10/session.py` | One person against bots, as JSON |
| `phase10/__main__.py` | Local web server |
| `phase10/web/index.html` | The game table |
| `tools/build_site.py` | Static build for web hosting |

## Host it without a server

```bash
python tools/build_site.py site
```

This builds a static copy that runs the same Python engine in the browser with MicroPython. The engine, bots and session files therefore have to stay within what MicroPython supports; `tools/shims` fills in the standard library parts it lacks. A saved game only replays on the version it was played on, because the two shuffle differently.

Phase 10 is a trademark of Mattel. This is an unofficial fan project.
