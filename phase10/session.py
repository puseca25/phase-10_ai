"""One person against bots, spoken to in JSON-friendly dicts.

The browser page talks to handle(), through the local server or directly when
Python runs inside the page. Seat 0 is the person.
"""

import json
import random

from .bots import heuristic_bot
from .engine import (COLOURS, MAX_PLAYERS, PHASES, SKIP, WILD, Game, IllegalAction, colour,
                     decode, number)

BOT_NAMES = ("Ada", "Max", "Ivy", "Leo", "Zoe")


def card_name(card):
    if card >= WILD:
        return "a Wild" if card == WILD else "a Skip"
    return f"{COLOURS[colour(card)]} {number(card)}"


class Session:
    def __init__(self, players=4, seed=None):
        self.seed = random.randrange(2**32) if seed is None else seed
        self.game = Game(players, self.seed)
        self.names = ("You",) + _names[: players - 1]
        self.moves = []
        self.log = []
        self._log_deal()

    @classmethod
    def load(cls, save):
        """Rebuild a session by replaying its moves."""
        session = cls(save["players"], save["seed"])
        for move in save["moves"]:
            session.play(move)
        return session

    def play(self, move):
        """move: an action id, a list of cards to lay down, or "next"."""
        game = self.game
        if move == "next":
            game.next_hand()
            self._log_deal()
        elif isinstance(move, list):
            who = game.turn
            game.lay(move)
            self._say(who, f"lay down phase {game.phase[who] + 1}", f"lays down phase {game.phase[who] + 1}")
        else:
            who, top = game.turn, game.discard[-1:]
            game.step(move)
            self._log_action(who, decode(move), top)
        self.moves.append(move)
        if game.stage in ("hand_over", "game_over") and move != "next":
            self._say(who, "go out!", "goes out!")

    def _say(self, who, you, other):
        self.log.append({"who": who, "text": f"You {you}" if who == 0 else f"{self.names[who]} {other}"})

    def _log_deal(self):
        self.log.append({"who": None, "text": f"Hand {self.game.hand_no} dealt"})
        if self.game.discard[0] == SKIP:
            first = (self.game.dealer + 1) % self.game.n
            self._say(first, "are skipped by the opening card", "is skipped by the opening card")

    def _log_action(self, who, move, top):
        kind = move["type"]
        if kind == "draw":
            self._say(who, "draw from the deck", "draws from the deck")
        elif kind == "take":
            self._say(who, f"take {card_name(top[0])}", f"takes {card_name(top[0])}")
        elif kind == "lay":
            # Laying never empties the hand (11 cards, phases need 9 at most).
            n = self.game.phase[who] + 1
            self._say(who, f"lay down phase {n}", f"lays down phase {n}")
        elif kind == "hit":
            owner = self.game.melds[move["meld"]].owner
            whose = "your" if owner == 0 else f"{self.names[owner]}'s"
            if owner == who and who:
                whose = "their own"
            text = f"{card_name(move['card'])} on {whose} cards"
            self._say(who, f"play {text}", f"plays {text}")
        elif move.get("offset"):
            target = (who + move["offset"]) % self.game.n
            text = "you" if target == 0 else self.names[target]
            self._say(who, f"skip {text}", f"skips {text}")
        else:
            self._say(who, f"discard {card_name(move['card'])}", f"discards {card_name(move['card'])}")

    def view(self):
        """Everything the person may see."""
        g = self.game
        reveal = g.stage in ("hand_over", "game_over")
        mine = g.turn == 0 and not reveal
        legal = [dict(decode(a), id=a) for a in g.legal_actions()] if mine else []
        return {
            "stage": g.stage,
            "turn": g.turn,
            "handNo": g.hand_no,
            "hand": g.hands[0],
            "deck": len(g.deck),
            "discard": g.discard[-1] if g.discard else None,
            "legal": legal,
            "winners": g.winners,
            "phases": PHASES,
            "players": [
                {
                    "name": self.names[p],
                    "phase": g.phase[p],
                    "score": g.score[p],
                    "count": len(g.hands[p]),
                    "laid": g.laid[p],
                    "skipped": g.skipped[p],
                    "lastPoints": g.last_points[p] if reveal else None,
                }
                for p in range(g.n)
            ],
            "melds": [
                {"owner": m.owner, "kind": m.kind, "key": m.key, "cards": m.cards} for m in g.melds
            ],
            "log": self.log[-40:],
            "save": {"players": g.n, "seed": self.seed, "moves": self.moves},
        }


_current = None
_bot = heuristic_bot
_names = BOT_NAMES


def set_bot(bot, names):
    """Choose who plays the other seats, and what they are called."""
    global _bot, _names
    _bot, _names = bot, names


def handle(request):
    """Apply one request and return the new view, or {"error": message}."""
    global _current
    op = request.get("op")
    try:
        if op == "new":
            players = request.get("players", 4)
            if not isinstance(players, int) or not 2 <= players <= MAX_PLAYERS:
                raise IllegalAction("choose 2 to 6 players")
            _current = Session(players)
        elif op == "load":
            _current = Session.load(request["save"])
        elif _current is None:
            raise IllegalAction("no game in progress")
        elif op == "bot":
            if _current.game.turn == 0 or _current.game.stage not in ("draw", "play"):
                raise IllegalAction("it isn't a bot's turn")
            _current.play(_bot(_current.game))
        elif op == "next":
            _current.play("next")
        elif op in ("act", "lay"):
            if _current.game.turn != 0:
                raise IllegalAction("it isn't your turn")
            _current.play(int(request["action"]) if op == "act" else list(request["cards"]))
        else:
            raise IllegalAction("unknown request")
        return _current.view()
    except IllegalAction as e:
        return {"error": str(e)}
    except (KeyError, TypeError, ValueError, AttributeError):
        return {"error": "bad request"}


def handle_json(text):
    return json.dumps(handle(json.loads(text)))
