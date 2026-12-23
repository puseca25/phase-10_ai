import json
import random
import unittest
from collections import Counter

from phase10.bots import heuristic_bot, random_bot
from phase10.engine import (DISCARD, DISCARD_SKIP, DRAW, HIT, HIT_SLOTS, LAY, NUM_ACTIONS, PHASES,
                            SKIP, TAKE, WILD, WILD_LOW, Game, IllegalAction, Meld, best_plan,
                            new_deck, points, wilds_needed)
from phase10.session import Session, handle

R, B, G, Y = range(4)


def c(col, num):
    return col * 12 + num - 1


def table(hand, phase=1, players=3, stage="play"):
    """A game where seat 0 is to move holding `hand`, on 1-based `phase`."""
    g = Game(players, seed=1)
    g.turn, g.stage, g.skipped = 0, stage, [False] * players
    g.hands[0] = sorted(hand)
    g.phase[0] = phase - 1
    return g


def all_cards(g):
    return Counter(g.deck + g.discard + sum(g.hands, []) + sum((m.cards for m in g.melds), []))


class Rules(unittest.TestCase):
    def test_deck(self):
        deck = Counter(new_deck())
        self.assertEqual(sum(deck.values()), 108)
        self.assertEqual((deck[WILD], deck[SKIP], deck[c(B, 7)]), (8, 4, 2))

    def test_points(self):
        self.assertEqual([points(x) for x in (c(R, 9), c(R, 10), c(Y, 12), SKIP, WILD)], [5, 10, 10, 15, 25])

    def test_every_phase_can_be_laid(self):
        same = lambda n, k: [c(i % 4, n) for i in range(k)]
        run = lambda a, k: [c(i % 4, a + i) for i in range(k)]
        hands = [
            same(3, 3) + same(8, 3), same(5, 3) + run(4, 4), same(5, 4) + run(4, 4),
            run(6, 7), run(1, 8), run(4, 9), same(2, 4) + same(9, 4),
            [c(G, n) for n in (1, 1, 3, 5, 8, 9, 12)], same(4, 5) + same(6, 2), same(4, 5) + same(6, 3),
        ]
        for i, hand in enumerate(hands, 1):
            with self.subTest(phase=i):
                g = table(hand + [SKIP], i)
                g.step(LAY)
                self.assertEqual(g.hands[0], [SKIP])
                self.assertEqual([(m.kind, len(m.cards)) for m in g.melds], list(PHASES[i - 1]))
                short = table(hand[:-1] + [SKIP], i)
                self.assertNotIn(LAY, short.legal_actions())

    def test_wilds_fill_but_need_a_natural(self):
        g = table([c(R, 3), WILD, WILD, c(B, 9), WILD, WILD, SKIP])
        self.assertIn(LAY, g.legal_actions())
        g = table([c(R, 3), WILD, WILD, WILD, WILD, WILD, SKIP])
        self.assertNotIn(LAY, g.legal_actions())

    def test_set_shares_a_number_with_run(self):
        # The run needs one of the 5s, so the set must use the wild.
        hand = [c(R, 5), c(B, 5), c(G, 5), WILD, c(R, 4), c(R, 6), c(R, 7)]
        self.assertEqual(best_plan(tuple(sorted(hand)), 1)[0], 1)

    def test_wilds_needed_matches_best_plan(self):
        rng = random.Random(3)
        for _ in range(6000):
            hand = tuple(sorted(rng.sample(new_deck(), rng.randint(1, 11))))
            phase = rng.randrange(10)
            plan = best_plan(hand, phase)
            self.assertEqual(wilds_needed(hand, phase), plan[0] if plan else 99, (hand, phase))

    def test_known_cards(self):
        g = table([c(R, 1)], stage="draw")
        g.discard = [c(B, 9)]
        g.step(TAKE)
        self.assertEqual(g.known[0], [c(B, 9)])
        g.step(DISCARD + c(B, 9))
        self.assertEqual(g.known[0], [])

    def test_lay_chosen_cards(self):
        hand = [c(R, 3), c(B, 3), c(G, 3), c(R, 8), c(B, 8), c(G, 8), WILD, c(R, 1)]
        g = table(hand)
        with self.assertRaises(IllegalAction):
            g.lay(hand[:5] + [c(R, 1)])
        with self.assertRaises(IllegalAction):
            g.lay(hand[:5] + [SKIP])
        g.lay(hand[:5] + [WILD])
        self.assertEqual(g.hands[0], [c(R, 1), c(G, 8)])

    def test_run_hits(self):
        run = Meld(0, "run", 4, [c(R, 4), c(B, 5), WILD, c(R, 7)])
        self.assertTrue(run.slots(c(G, 3)) and run.slots(c(G, 8)))
        self.assertFalse(run.slots(c(G, 5)) or run.slots(SKIP))
        self.assertEqual(run.slots(WILD), [WILD, WILD_LOW])
        run.add(WILD, low=True)
        run.add(c(Y, 2))
        self.assertEqual((run.key, run.cards[:2]), (2, [c(Y, 2), WILD]))
        self.assertEqual(Meld(0, "run", 1, list(range(12))).slots(WILD), [])
        self.assertEqual(Meld(0, "run", 9, [c(R, n) for n in range(9, 13)]).slots(WILD), [WILD_LOW])

    def test_hits_need_own_phase_down(self):
        g = table([c(R, 3), c(R, 9)])
        g.melds = [Meld(1, "set", 3, [c(B, 3)] * 3)]
        hit = HIT + c(R, 3)
        self.assertNotIn(hit, g.legal_actions())
        g.laid[0] = True
        g.step(hit)
        self.assertEqual(len(g.melds[0].cards), 4)

    def test_skip(self):
        g = table([SKIP, SKIP, c(R, 1)])
        g.step(DISCARD_SKIP + 1)
        self.assertEqual((g.turn, g.skipped), (2, [False] * 3))
        self.assertEqual(g.legal_actions(), [DRAW])  # a skip can't be picked up
        two = table([SKIP, c(R, 1)], players=2)
        two.step(DISCARD_SKIP + 1)
        self.assertEqual(two.turn, 0)

    def test_opening_skip(self):
        for seed in range(500):
            g = Game(3, seed)
            self.assertEqual(g.turn, 1 if g.discard[0] == SKIP else 0)

    def test_going_out_scores_and_advances(self):
        g = table([c(R, 1)])
        g.laid = [True, True, False]
        g.hands[1], g.hands[2] = [WILD, c(R, 12)], [SKIP]
        g.step(DISCARD + c(R, 1))
        self.assertEqual((g.stage, g.score, g.phase), ("hand_over", [0, 35, 15], [1, 1, 0]))
        g.next_hand()
        self.assertEqual((g.stage, g.dealer, [len(h) for h in g.hands]), ("draw", 0, [10] * 3))

    def test_low_score_wins_when_two_finish(self):
        g = table([c(R, 1)], phase=10)
        g.phase[1], g.laid, g.score = 9, [True, True, False], [50, 10, 0]
        g.hands[1] = [c(R, 1)]
        g.step(DISCARD + c(R, 1))
        self.assertEqual((g.stage, g.winners), ("game_over", [1]))

    def test_reshuffle_keeps_top_discard(self):
        g = table([c(R, 1)], stage="draw")
        g.deck, g.discard = [], [c(B, 2), c(B, 3), c(B, 4)]
        g.step(DRAW)
        self.assertEqual((g.discard, len(g.deck), len(g.hands[0])), ([c(B, 4)], 1, 2))

    def test_illegal(self):
        g = Game(3, 1)
        for bad in (LAY, DISCARD, HIT, NUM_ACTIONS, -1):
            with self.assertRaises(IllegalAction):
                g.step(bad)


class Play(unittest.TestCase):
    def play(self, players, seed, bots):
        g = Game(players, seed)
        full = Counter(new_deck())
        for _ in range(200_000):
            if g.stage == "game_over":
                return g
            if g.stage == "hand_over":
                g.next_hand()
            legal = g.legal_actions()
            self.assertTrue(all(0 <= a < NUM_ACTIONS for a in legal))
            g.step(bots[g.turn](g))
            self.assertEqual(all_cards(g), full)
        self.fail("game did not finish")

    def test_heuristic_games(self):
        for players in range(2, 7):
            for seed in range(4):
                self.assertTrue(self.play(players, seed, [heuristic_bot] * players).winners)

    def test_random_game(self):
        rng = random.Random(0)
        self.play(3, 0, [lambda g: random_bot(g, rng)] * 3)

    def test_heuristic_beats_random(self):
        rng = random.Random(0)
        bots = [heuristic_bot, lambda g: random_bot(g, rng)]
        self.assertTrue(all(self.play(2, s, bots).winners == [0] for s in range(5)))


class Sessions(unittest.TestCase):
    def test_replay_restores_the_game(self):
        s = Session(4, seed=5)
        while s.game.stage != "game_over":
            s.play("next" if s.game.stage == "hand_over" else heuristic_bot(s.game))
        save = json.loads(json.dumps(s.view()["save"]))
        self.assertEqual(Session.load(save).view(), s.view())

    def test_view_hides_other_hands(self):
        view = Session(3, seed=2).view()
        self.assertEqual(len(view["hand"]), 10)
        self.assertNotIn("hand", view["players"][1])

    def test_bad_requests(self):
        for bad in ({}, {"op": "new", "players": 9}, {"op": "load"}, {"op": "load", "save": {}}):
            self.assertIn("error", handle(bad))
        handle({"op": "new", "players": 2})
        self.assertIn("error", handle({"op": "act", "action": 999}))
        self.assertIn("error", handle({"op": "act"}))


if __name__ == "__main__":
    unittest.main()
