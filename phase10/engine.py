"""Phase 10 rules engine. Standard library only, deterministic for a given seed.

Cards are plain ints, and two copies of the same card are the same int:

    0..47   number cards: colour * 12 + (number - 1)
    48      wild
    49      skip

Actions are ints in range(NUM_ACTIONS), so they can index a policy output:

    0           draw from the deck
    1           take the top of the discard pile
    2           lay down the current phase (the engine picks the cards)
    3..51       discard card (action - 3)
    52..57      discard a skip; action - 52 is the seat offset of the target
                (0 = nobody, only legal when everyone is already skipped)
    58..657     hit: 50 slots per meld. Slot 0..48 adds that card; slot 49 adds
                a wild to the low end of a run (48 adds it to the high end).
"""

import random
from functools import lru_cache

COLOURS = ("red", "blue", "green", "yellow")
WILD, SKIP = 48, 49
HAND_SIZE = 10
MAX_PLAYERS = 6

DRAW, TAKE, LAY = 0, 1, 2
DISCARD = 3
DISCARD_SKIP = 52
HIT = 58
HIT_SLOTS = 50
WILD_LOW = 49
NUM_ACTIONS = HIT + 2 * MAX_PLAYERS * HIT_SLOTS

PHASES = (
    (("set", 3), ("set", 3)),
    (("set", 3), ("run", 4)),
    (("set", 4), ("run", 4)),
    (("run", 7),),
    (("run", 8),),
    (("run", 9),),
    (("set", 4), ("set", 4)),
    (("colour", 7),),
    (("set", 5), ("set", 2)),
    (("set", 5), ("set", 3)),
)


class IllegalAction(ValueError):
    pass


def number(card):
    return card % 12 + 1


def colour(card):
    return card // 12


def points(card):
    if card == WILD:
        return 25
    if card == SKIP:
        return 15
    return 5 if number(card) < 10 else 10


def new_deck():
    return [c for c in range(48) for _ in range(2)] + [WILD] * 8 + [SKIP] * 4


def decode(action):
    """Describe an action id as a dict."""
    if action == DRAW:
        return {"type": "draw"}
    if action == TAKE:
        return {"type": "take"}
    if action == LAY:
        return {"type": "lay"}
    if DISCARD <= action < DISCARD_SKIP:
        return {"type": "discard", "card": action - DISCARD}
    if DISCARD_SKIP <= action < HIT:
        return {"type": "discard", "card": SKIP, "offset": action - DISCARD_SKIP}
    if HIT <= action < NUM_ACTIONS:
        meld, slot = divmod(action - HIT, HIT_SLOTS)
        low = slot == WILD_LOW
        return {"type": "hit", "meld": meld, "card": WILD if low else slot, "low": low}
    raise IllegalAction(f"no such action: {action}")


class Meld:
    """Cards on the table. `key` is a set's number, a run's first number, or a colour."""

    __slots__ = ("owner", "kind", "key", "cards")

    def __init__(self, owner, kind, key, cards):
        self.owner, self.kind, self.key, self.cards = owner, kind, key, cards

    def slots(self, card):
        """Hit slots (see the module docstring) where `card` fits this meld."""
        if card == SKIP:
            return []
        if self.kind == "run":
            before, after = self.key - 1, self.key + len(self.cards)
            if card == WILD:
                return [WILD] * (after <= 12) + [WILD_LOW] * (before >= 1)
            return [card] if number(card) in (before, after) else []
        if card == WILD:
            return [WILD]
        fits = number(card) if self.kind == "set" else colour(card)
        return [card] if fits == self.key else []

    def add(self, card, low=False):
        if self.kind == "run" and (low or (card != WILD and number(card) == self.key - 1)):
            self.cards.insert(0, card)
            self.key -= 1
        else:
            self.cards.append(card)


def _candidates(cards, kind, size):
    """Yield (key, natural cards) ways to start a group; wilds fill the rest."""
    if kind == "colour":
        for col in range(4):
            have = sorted((c for c in cards if colour(c) == col), key=points, reverse=True)
            if have:
                yield col, have[:size]
        return
    by_number = {}
    for c in cards:
        by_number.setdefault(number(c), []).append(c)
    if kind == "set":
        for num, have in by_number.items():
            yield num, have[:size]
            # Holding one back lets the phase's other group use that number.
            if 1 < len(have) <= size:
                yield num, have[:-1]
    else:
        for start in range(1, 14 - size):
            have = [by_number[n][0] for n in range(start, start + size) if n in by_number]
            if have:
                yield start, have


@lru_cache(maxsize=200_000)
def best_plan(hand, phase):
    """Cheapest way to build `phase` from `hand` (a sorted tuple of cards).

    Returns (wilds needed, ((kind, size, key, natural cards), ...)), or None if
    there are too few number cards. Wilds already in hand are not subtracted.
    Every group needs at least one natural card.
    """
    naturals = [c for c in hand if c < WILD]
    best = None

    def search(cards, groups, wilds, value, chosen):
        nonlocal best
        if not groups:
            if best is None or (wilds, -value) < best[0]:
                best = (wilds, -value), chosen
            return
        kind, size = groups[0]
        for key, used in _candidates(cards, kind, size):
            rest = list(cards)
            for c in used:
                rest.remove(c)
            search(
                rest,
                groups[1:],
                wilds + size - len(used),
                value + sum(map(points, used)),
                chosen + ((kind, size, key, tuple(used)),),
            )

    search(naturals, PHASES[phase], 0, 0, ())
    return best and (best[0][0], best[1])


def wilds_needed(hand, phase):
    """The first value of best_plan(hand, phase), or 99 if there is no plan.

    Much faster than best_plan, because it only looks at how many cards of each
    number (or colour) are held.
    """
    if PHASES[phase][0][0] == "colour":
        counts = [0] * 4
        for c in hand:
            if c < WILD:
                counts[c // 12] += 1
    else:
        counts = [0] * 12
        for c in hand:
            if c < WILD:
                counts[c % 12] += 1
    return _wilds_for_counts(tuple(counts), phase)


@lru_cache(maxsize=1_000_000)
def _wilds_for_counts(counts, phase):
    groups = PHASES[phase]
    kind, size = groups[0]
    held = [(i, n) for i, n in enumerate(counts) if n]
    if not held:
        return 99
    if kind == "colour":
        return max(0, size - max(counts))
    if kind == "run":
        most = max(sum(1 for n in counts[i : i + size] if n) for i in range(13 - size))
        return size - most
    kind2, size2 = groups[1]
    best = 99
    if kind2 == "set":
        for i, a in held:
            for j, b in held:
                if i != j:
                    best = min(best, max(0, size - a) + max(0, size2 - b))
                elif a > 1:
                    best = min(best, max(0, size + size2 - a))
        return best
    windows = [
        (i, sum(1 for n in counts[i : i + size2] if n)) for i in range(13 - size2)
    ]
    for i, a in held:
        for start, have in windows:
            # A number used up by the set is missing from the run, or the other way round.
            clash = start <= i < start + size2 and a <= size
            if have and not (clash and a == 1 and have == 1):
                best = min(best, max(0, size - a) + size2 - have + clash)
    return best


class Game:
    """A full game. Drive it with legal_actions() / step(); call next_hand()
    when `stage` is "hand_over". `stage` is one of: draw, play, hand_over,
    game_over. Phases are 0-based here; 10 means all phases are complete."""

    def __init__(self, players=4, seed=None):
        if not 2 <= players <= MAX_PLAYERS:
            raise ValueError(f"players must be 2 to {MAX_PLAYERS}")
        self.n = players
        self.rng = random.Random(seed)
        self.phase = [0] * players
        self.score = [0] * players
        self.dealer = players - 1
        self.hand_no = 0
        self.winners = []
        self._deal()

    def _deal(self):
        self.hand_no += 1
        self.deck = new_deck()
        self.rng.shuffle(self.deck)
        self.hands = [sorted(self.deck.pop() for _ in range(HAND_SIZE)) for _ in range(self.n)]
        self.discard = [self.deck.pop()]
        self.melds = []
        self.laid = [False] * self.n
        self.skipped = [False] * self.n
        self.last_points = None
        # Cards each player openly took from the discard pile and still holds.
        self.known = [[] for _ in range(self.n)]
        first = (self.dealer + 1) % self.n
        # A skip turned up at the start costs the first player their turn.
        self.skipped[first] = self.discard[0] == SKIP
        self.turn = self.dealer
        self._advance()

    def next_hand(self):
        if self.stage != "hand_over":
            raise IllegalAction("the hand is not over")
        self.dealer = (self.dealer + 1) % self.n
        self._deal()

    def _advance(self):
        self.turn = (self.turn + 1) % self.n
        while self.skipped[self.turn]:
            self.skipped[self.turn] = False
            self.turn = (self.turn + 1) % self.n
        self.stage = "draw"

    def plan(self):
        """best_plan for the current player if they can lay their phase now."""
        if self.stage != "play" or self.laid[self.turn]:
            return None
        hand = self.hands[self.turn]
        return best_plan(tuple(hand), self.phase[self.turn]) if self._can_lay() else None

    def _can_lay(self):
        hand = self.hands[self.turn]
        return not self.laid[self.turn] and wilds_needed(hand, self.phase[self.turn]) <= hand.count(WILD)

    def legal_actions(self):
        if self.stage == "draw":
            can_take = self.discard and self.discard[-1] != SKIP
            return [DRAW, TAKE] if can_take else [DRAW]
        if self.stage != "play":
            return []
        me = self.turn
        cards = sorted(set(self.hands[me]))
        actions = [LAY] if self._can_lay() else []
        for c in cards:
            if c != SKIP:
                actions.append(DISCARD + c)
                continue
            offsets = [o for o in range(1, self.n) if not self.skipped[(me + o) % self.n]]
            actions += [DISCARD_SKIP + o for o in offsets or [0]]
        if self.laid[me]:
            for i, meld in enumerate(self.melds):
                for c in cards:
                    actions += [HIT + i * HIT_SLOTS + slot for slot in meld.slots(c)]
        return actions

    def step(self, action, check=True):
        """Apply an action. check=False skips validation, for callers that already have
        the legal actions and need speed."""
        if check and action not in self.legal_actions():
            raise IllegalAction(f"illegal action: {action}")
        move = decode(action)
        hand = self.hands[self.turn]
        kind = move["type"]
        if kind == "draw":
            if not self.deck:
                self.deck, self.discard = self.discard[:-1], self.discard[-1:]
                self.rng.shuffle(self.deck)
            if self.deck:
                hand.append(self.deck.pop())
        elif kind == "take":
            card = self.discard.pop()
            hand.append(card)
            self.known[self.turn].append(card)
        elif kind == "lay":
            self._lay(self.plan()[1])
        elif kind == "hit":
            self._play(move["card"])
            self.melds[move["meld"]].add(move["card"], move["low"])
        else:
            self._play(move["card"])
            self.discard.append(move["card"])
            if move.get("offset"):
                self.skipped[(self.turn + move["offset"]) % self.n] = True
        hand.sort()
        if not hand:
            self._end_hand()
        elif kind == "discard":
            self._advance()
        else:
            self.stage = "play"

    def lay(self, cards):
        """Lay down the current phase using exactly these cards."""
        if self.stage != "play" or self.laid[self.turn]:
            raise IllegalAction("you can't lay down a phase now")
        hand = self.hands[self.turn]
        if any(cards.count(c) > hand.count(c) for c in cards):
            raise IllegalAction("you don't hold those cards")
        phase = self.phase[self.turn]
        plan = best_plan(tuple(sorted(cards)), phase)
        size = sum(n for _, n in PHASES[phase])
        if len(cards) != size or not plan or plan[0] != cards.count(WILD):
            raise IllegalAction("those cards don't make your phase")
        self._lay(plan[1])

    def _play(self, card):
        self.hands[self.turn].remove(card)
        if card in self.known[self.turn]:
            self.known[self.turn].remove(card)

    def _lay(self, groups):
        for kind, size, key, used in groups:
            if kind == "run":
                at = {number(c): c for c in used}
                cards = [at.get(n, WILD) for n in range(key, key + size)]
            else:
                cards = list(used) + [WILD] * (size - len(used))
            for c in cards:
                self._play(c)
            self.melds.append(Meld(self.turn, kind, key, cards))
        self.laid[self.turn] = True

    def _end_hand(self):
        self.last_points = [sum(map(points, h)) for h in self.hands]
        for p in range(self.n):
            self.score[p] += self.last_points[p]
            self.phase[p] += self.laid[p]
        done = [p for p in range(self.n) if self.phase[p] == len(PHASES)]
        if done:
            low = min(self.score[p] for p in done)
            self.winners = [p for p in done if self.score[p] == low]
        self.stage = "game_over" if done else "hand_over"
