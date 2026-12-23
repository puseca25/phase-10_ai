"""The parts of `functools` the game uses, for MicroPython in the browser."""


def lru_cache(maxsize=128):
    def wrap(fn):
        cache = {}

        def cached(*args):
            if args not in cache:
                if len(cache) >= min(maxsize, 2000):
                    cache.clear()
                cache[args] = fn(*args)
            return cache[args]

        return cached

    return wrap
