import random
import tempfile
import unittest
from pathlib import Path

from phase10.bots import random_bot
from phase10.engine import HIT, Game

try:
    import numpy as np
    import torch

    from phase10.ai.arena import HEURISTIC, Worker
    from phase10.ai.bot import AIBot, Network
    from phase10.ai.features import NUM_FEATURES, moves, observe, to_action
    from phase10.ai.model import Model, export, get_weights
except ImportError:
    raise unittest.SkipTest("the AI tests need numpy and torch")


def positions(count, seed=0):
    rng = random.Random(seed)
    g = Game(4, seed)
    while count:
        if g.stage == "game_over":
            g = Game(rng.randint(2, 6), rng.random())
        elif g.stage == "hand_over":
            g.next_hand()
        else:
            yield g
            count -= 1
            legal = g.legal_actions()
            g.step(random_bot(g, rng) if len(legal) > 1 else legal[0])


class Features(unittest.TestCase):
    def test_no_hidden_information(self):
        """Changing hidden cards must not change what the network sees."""
        rng = random.Random(1)
        for g in positions(800):
            before = observe(g)
            others = [p for p in range(g.n) if p != g.turn]
            hidden = g.deck + sum((g.hands[p] for p in others), [])
            saved = list(g.deck), [list(h) for h in g.hands]
            rng.shuffle(hidden)
            g.deck = [hidden.pop() for _ in saved[0]]
            for p in others:
                g.hands[p] = [hidden.pop() for _ in saved[1][p]]
            np.testing.assert_array_equal(observe(g), before)
            g.deck, g.hands = saved

    def test_moves_map_to_legal_actions(self):
        hits = 0
        for g in positions(3000):
            legal = g.legal_actions()
            for m in moves(legal):
                self.assertIn(to_action(g, m, legal), legal)
                hits += m >= HIT
            self.assertEqual(len(observe(g)), NUM_FEATURES)
        self.assertGreater(hits, 0)


class Learning(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = Model(32)
        for p in self.model.parameters():
            torch.nn.init.normal_(p, std=0.1)
        self.weights = get_weights(self.model)

    def test_exported_bot_matches_model(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "m.npz"
            export(self.model, path)
            net, bot = Network(path), AIBot(path)
            for g in positions(50):
                x = observe(g)
                want = self.model(torch.from_numpy(x)[None], torch.ones(1, 107, dtype=bool))[0][0]
                np.testing.assert_allclose(net.scores(x), want.detach().numpy(), atol=0.02)
                self.assertIn(bot(g), g.legal_actions())

    def test_rewards_add_up_to_the_result(self):
        """With no value estimate and no discount, each game's returns must equal its result."""
        worker = Worker(0, 1, (3,), 32)
        zero = {k: np.zeros_like(v) for k, v in self.weights.items()}
        table = worker.tables[0]
        table.seats_wanted = None
        table.new_game()
        package, seen = worker._package, []

        def check(discount=1.0):
            for s in table.streams:
                if s and s[-1][-1]:
                    seen.append(sum(step[-2] for step in s))
            return package(discount)

        worker._package = check
        worker.collect(zero, zero, 6000)
        self.assertGreaterEqual(len(seen), 3)
        for total in seen:
            self.assertTrue(any(abs(total - r) < 1e-6 for r in (2 / 3, -1 / 3, 1 / 6, 0)), total)
        self.assertAlmostEqual(sum(seen[:3]), 0, places=6)

    def test_collect_and_evaluate(self):
        worker = Worker(0, 8, (2, 3, 4, 5, 6), 32)
        for steps in (1, 1000, 1000):
            data, _ = worker.collect(self.weights, self.weights, steps)
            self.assertTrue(len(data["obs"]) == len(data["adv"]) >= steps)
            self.assertTrue(np.isfinite(data["adv"]).all() and np.isfinite(data["obs"]).all())
            self.assertTrue(data["mask"][np.arange(len(data["move"])), data["move"]].all())
        self.assertEqual(len(worker.evaluate(self.weights, None, 5, 3, HEURISTIC)), 5)

    def test_imitate(self):
        data = Worker(0, 1, (3,), 32).imitate(2)
        self.assertTrue(data["mask"][np.arange(len(data["move"])), data["move"]].all())


if __name__ == "__main__":
    unittest.main()
