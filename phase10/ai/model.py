"""The network: a policy (which move) and a value (how well is this game going)."""

import numpy as np
import torch
from torch import nn

from .features import NUM_FEATURES, NUM_MOVES


class Model(nn.Module):
    def __init__(self, width=384):
        super().__init__()
        self.width = width
        self.inp = nn.Linear(NUM_FEATURES, width)
        self.a1, self.a2 = nn.Linear(width, width), nn.Linear(width, width)
        self.b1, self.b2 = nn.Linear(width, width), nn.Linear(width, width)
        self.policy = nn.Linear(width, NUM_MOVES)
        self.value = nn.Linear(width, 1)
        for layer in (self.a2, self.b2, self.policy, self.value):
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.zeros_(layer.bias)

    def forward(self, x, mask):
        h = torch.relu(self.inp(x))
        h = h + self.a2(torch.relu(self.a1(h)))
        h = h + self.b2(torch.relu(self.b1(h)))
        h = torch.relu(h)
        return self.policy(h).masked_fill(~mask, -1e9), self.value(h).squeeze(-1)


def get_weights(model):
    return {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}


def set_weights(model, weights):
    model.load_state_dict({k: torch.from_numpy(np.array(v, dtype=np.float32)) for k, v in weights.items()})


def export(model, path):
    """Write the small file that AIBot loads."""
    np.savez(path, **{k: v.astype(np.float16) for k, v in get_weights(model).items()})
