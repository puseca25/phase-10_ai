# phase-10_ai

An open source Phase 10 card game, and the base for training an AI to play it.

The rules engine is plain Python (3.9+) with no dependencies. You can play against bots in the browser, or drive the engine directly from training code.

## Play

```bash
python -m phase10
```

This starts a local server and opens the game at http://127.0.0.1:8010/. Choose one to five opponents. Your game is saved in the browser.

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
