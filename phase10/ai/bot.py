"""Plays with a trained network. Needs only numpy."""

import numpy as np

from .features import NUM_FEATURES, NUM_MOVES, moves, observe, to_action


class Network:
    """The trained policy, run with numpy. Mirrors model.Model.forward."""

    def __init__(self, path):
        with np.load(path) as f:
            self.w = {k: f[k].astype(np.float32) for k in f.files}
        if self.w["inp.weight"].shape[1] != NUM_FEATURES or self.w["policy.weight"].shape[0] != NUM_MOVES:
            raise ValueError(f"{path} was trained with a different version of the features")

    def _linear(self, name, x):
        return x @ self.w[name + ".weight"].T + self.w[name + ".bias"]

    def scores(self, x):
        h = np.maximum(self._linear("inp", x), 0)
        for block in ("a", "b"):
            h = h + self._linear(block + "2", np.maximum(self._linear(block + "1", h), 0))
        return self._linear("policy", np.maximum(h, 0))


class AIBot:
    """A bot (Game -> action id) that plays the network's favourite legal move."""

    def __init__(self, path):
        self.net = Network(path)

    def __call__(self, game):
        legal = game.legal_actions()
        options = moves(legal)
        if len(options) == 1:
            move = options[0]
        else:
            scores = self.net.scores(observe(game))
            move = max(options, key=lambda m: scores[m])
        return to_action(game, move, legal)
