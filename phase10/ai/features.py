"""What the network sees and which moves it chooses between.

Only what a player could really know goes in: their own hand, everything face
up, and which cards opponents openly picked up. Never other hands or the deck.

The network's moves are the engine's actions 0..57 plus 58..106 for "hit with
card (move - 58)". Which meld to hit is settled by a rule in to_action().
"""

import numpy as np

from ..engine import (DISCARD, HIT, HIT_SLOTS, HAND_SIZE, MAX_PLAYERS, PHASES, SKIP, TAKE, WILD,
                      WILD_LOW, Game, wilds_needed)

NUM_MOVES = HIT + 49
OPPONENT = 66
NUM_FEATURES = 50 + 12 + 4 + 10 + 10 + 5 + 7 + 48 + 48 + 49 + 50 + 3 + 50 + (MAX_PLAYERS - 1) * OPPONENT


def to_move(action):
    """Network move for an engine action."""
    if action < HIT:
        return action
    slot = (action - HIT) % HIT_SLOTS
    return HIT + (WILD if slot == WILD_LOW else slot)


def moves(legal):
    """The distinct network moves among some legal engine actions."""
    return sorted({to_move(a) for a in legal})


def _fits(game, hand, meld, low, card):
    """How many cards left in hand could be hit after playing `card` on `meld`."""
    rest = list(hand)
    rest.remove(card)
    total = 0
    for i, m in enumerate(game.melds):
        first, length = m.key, len(m.cards)
        if i == meld and m.kind == "run":
            length += 1
            if low or (card != WILD and card % 12 + 1 == m.key - 1):
                first -= 1
        for c in rest:
            if c >= WILD:
                continue
            n = c % 12 + 1
            if m.kind == "run":
                total += n in (first - 1, first + length)
            else:
                total += (n if m.kind == "set" else c // 12) == m.key
    return total


def to_action(game, move, legal):
    """Engine action for a network move. Hits go where they leave the most further hits."""
    if move < HIT:
        return move
    options = [a for a in legal if a >= HIT and to_move(a) == move]
    if len(options) == 1:
        return options[0]
    hand = game.hands[game.turn]

    def value(action):
        meld, slot = divmod(action - HIT, HIT_SLOTS)
        return _fits(game, hand, meld, slot == WILD_LOW, move - HIT)

    return max(options, key=value)


def observe(game: Game):
    """Feature vector for the player to move."""
    x = np.zeros(NUM_FEATURES, np.float32)
    me, n = game.turn, game.n
    hand, phase, laid = game.hands[me], game.phase[me], game.laid[me]
    at = 0
    for c in hand:
        x[c] += 0.5
        if c < WILD:
            x[50 + c % 12] += 0.25
            x[62 + c // 12] += 0.15
    at = 66
    x[at + phase] = 1
    at += 10

    top = game.discard[-1] if game.discard else None
    if not laid:
        needed = wilds_needed(hand, phase)
        x[at + min(needed, 9)] = 1
    at += 10
    x[at + n - 2] = 1
    at += 5
    x[at] = game.stage == "draw"
    x[at + 1] = laid
    x[at + 2] = len(hand) / HAND_SIZE
    x[at + 3] = len(game.deck) / 100
    x[at + 4] = game.score[me] / 300
    x[at + 5] = hand.count(WILD) / 2
    x[at + 6] = not laid and needed <= hand.count(WILD)
    at += 7

    # How each card relates to the phase: which held cards it depends on, which new ones help.
    if not laid:
        colour_phase = PHASES[phase][0][0] == "colour"
        groups = 4 if colour_phase else 12
        gain = [False] * groups
        for g in range(groups):
            card = g * 12 if colour_phase else g
            gain[g] = wilds_needed(hand + [card], phase) < needed
        loss = {}
        for i, c in enumerate(hand):
            if c < WILD:
                g = c // 12 if colour_phase else c % 12
                if g not in loss:
                    loss[g] = wilds_needed(hand[:i] + hand[i + 1:], phase) > needed
                x[at + c] = loss[g]
        for c in range(48):
            x[at + 48 + c] = gain[c // 12 if colour_phase else c % 12]
    helps = at + 48
    at += 96

    fits = at
    for m in game.melds:
        if m.kind == "set":
            x[fits + m.key - 1 : fits + 48 : 12] = 1
        elif m.kind == "colour":
            x[fits + m.key * 12 : fits + m.key * 12 + 12] = 1
        else:
            if m.key > 1:
                x[fits + m.key - 2 : fits + 48 : 12] = 1
            end = m.key + len(m.cards)
            if end <= 12:
                x[fits + end - 1 : fits + 48 : 12] = 1
    x[fits + 48] = len(game.melds) / 6
    at += 49

    if top is not None:
        x[at + top] = 1
        if top < WILD:
            x[at + 50] = x[helps + top]
            x[at + 51] = x[fits + top]
        x[at + 52] = game.stage == "draw" and top != SKIP
    at += 53

    # Cards that are out of play until the next reshuffle.
    for c in game.discard:
        x[at + c] += 0.5
    for m in game.melds:
        for c in m.cards:
            x[at + c] += 0.5
    at += 50

    for offset in range(1, n):
        p = (me + offset) % n
        x[at] = 1
        x[at + 1 + game.phase[p]] = 1
        x[at + 11] = (game.score[p] - game.score[me]) / 100
        x[at + 12] = len(game.hands[p]) / HAND_SIZE
        x[at + 13] = game.laid[p]
        x[at + 14] = game.skipped[p]
        x[at + 15] = len(game.hands[p]) == 1
        for c in game.known[p]:
            x[at + 16 + c] += 0.5
        at += OPPONENT
    return x
