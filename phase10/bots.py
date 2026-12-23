"""Baseline players. A bot is a function: Game -> action id.

Bots only read their own hand and what is face up on the table.
"""

import random

from .engine import (DISCARD, DISCARD_SKIP, DRAW, HIT, LAY, PHASES, SKIP, TAKE, WILD,
                     best_plan, colour, decode, number, points)


def random_bot(game, rng=random):
    return rng.choice(game.legal_actions())


def _wilds_needed(hand, phase):
    plan = best_plan(tuple(sorted(hand)), phase)
    return plan[0] if plan else 99


def _hittable(game, card):
    return any(m.slots(card) for m in game.melds)


def heuristic_bot(game):
    """Works towards the phase with the fewest missing cards, then empties its hand."""
    me = game.turn
    hand, phase, laid = game.hands[me], game.phase[me], game.laid[me]
    legal = game.legal_actions()

    if game.stage == "draw":
        if TAKE not in legal:
            return DRAW
        top = game.discard[-1]
        if laid:
            return TAKE if _hittable(game, top) else DRAW
        better = top == WILD or _wilds_needed(hand + [top], phase) < _wilds_needed(hand, phase)
        return TAKE if better else DRAW

    if LAY in legal:
        return LAY
    hits = [a for a in legal if a >= HIT]
    if hits:
        return max(hits, key=lambda a: points(decode(a)["card"]))

    skips = [a for a in legal if DISCARD_SKIP <= a < HIT]
    if skips:
        # Stop whoever is closest to going out, then whoever is furthest ahead.
        def threat(action):
            p = (me + action - DISCARD_SKIP) % game.n
            return game.laid[p], -len(game.hands[p]), game.phase[p], -game.score[p]
        return max(skips, key=threat)

    options = [c for c in set(hand) if c < WILD]
    if not options:
        return DISCARD + WILD
    if laid:
        return DISCARD + max(options, key=points)

    kinds = {kind for kind, _ in PHASES[phase]}

    def keep_value(card):
        rest = list(hand)
        rest.remove(card)
        naturals = [c for c in rest if c < WILD]
        same = sum(number(c) == number(card) for c in naturals)
        affinity = 0
        if "set" in kinds:
            affinity += same
        if "run" in kinds:
            affinity += same == 0
        if "colour" in kinds:
            affinity += sum(colour(c) == colour(card) for c in naturals)
        # Fewest wilds needed without the card, then least useful, then most costly.
        return _wilds_needed(rest, phase), affinity + _hittable(game, card), -points(card), card

    return DISCARD + min(options, key=keep_value)
