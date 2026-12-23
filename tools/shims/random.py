"""The parts of `random` the game uses, for MicroPython in the browser."""

import js


def randrange(stop):
    return int(js.Math.random() * stop)


def choice(items):
    return items[randrange(len(items))]


class Random:
    """xorshift32: repeatable for a given seed, which saved games rely on."""

    def __init__(self, seed=None):
        self.state = (randrange(2**32) if seed is None else seed) % 2**32 or 1

    def _next(self):
        x = self.state
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        self.state = x
        return x

    def shuffle(self, items):
        for i in range(len(items) - 1, 0, -1):
            j = self._next() % (i + 1)
            items[i], items[j] = items[j], items[i]
