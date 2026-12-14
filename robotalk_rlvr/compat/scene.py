"""Reproducible scene construction: the same start condition builds the same kitchen in every process.

A group of rollouts needs identical start states. Two sources of differences between builds are removed:

1. Counter.get_reset_regions (robocasa.models.fixtures.counter) removes duplicate counter-top geoms with list(set(...)). The
   geoms are XML elements hashed by memory address, so the order of the regions changes from process to process and the seeded
   choice then picks another counter top. install() wraps the method: the same regions, in a fixed order, under the same names.
2. RoboCasa draws parts of a kitchen with numpy.random.default_rng() without a seed (about 40 generators per scene) and with
   the global `random` / numpy.random state. SimSession(seed=...) seeds only the environment's own generator. install()
   replaces numpy.random.default_rng by a function that differs only inside seeded(): there, a call without a seed gets the
   n-th child of the condition's seed. Generators created with a seed are untouched.

Both are methods or names that RoboCasa looks up at run time and for which it has no argument. Used for training rollouts only;
the evaluations build scenes exactly as RoboTalk does."""
from __future__ import annotations

import contextlib
import hashlib
import json
import random
from typing import Any, Iterator

import numpy as np

_ORIG_DEFAULT_RNG = np.random.default_rng
_STATE: dict[str, Any] = {"seed": None, "n": 0}


def _default_rng(seed=None, *args, **kwargs):
    if seed is None and not args and _STATE["seed"] is not None:
        _STATE["n"] += 1
        return _ORIG_DEFAULT_RNG(np.random.SeedSequence([_STATE["seed"], _STATE["n"]]))
    return _ORIG_DEFAULT_RNG(seed, *args, **kwargs)


def _sorted_regions(regions: dict) -> dict:
    def key(item):
        v = item[1]
        return (tuple(round(float(x), 9) for x in v.get("offset", ())),
                tuple(round(float(x), 9) for x in v.get("size", ())), str(v.get("height")))
    vals = [v for _, v in sorted(regions.items(), key=key)]
    if all(k.startswith("geom_") for k in regions):
        return {f"geom_{i}": v for i, v in enumerate(vals)}
    return dict(sorted(regions.items(), key=key))


def install() -> None:
    """Patch RoboCasa in this process (idempotent): fixed counter-region order + seedable ``default_rng()``."""
    from robocasa.models.fixtures.counter import Counter

    if not getattr(Counter.get_reset_regions, "_sorted_regions", False):
        orig = Counter.get_reset_regions

        def get_reset_regions(self, *args, **kwargs):
            return _sorted_regions(orig(self, *args, **kwargs))

        get_reset_regions._sorted_regions = True
        Counter.get_reset_regions = get_reset_regions
    if np.random.default_rng is not _default_rng:
        np.random.default_rng = _default_rng


def condition_seed(*parts: Any) -> int:
    """A 64-bit seed from JSON-serialisable parts (stable across processes; no Python ``hash``)."""
    h = hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()
    return int(h[:16], 16)


@contextlib.contextmanager
def seeded(seed: int) -> Iterator[None]:
    install()
    prev = dict(_STATE)
    py_state, np_state = random.getstate(), np.random.get_state()
    _STATE.update(seed=int(seed), n=0)
    random.seed(int(seed))
    np.random.seed(int(seed) % (2 ** 32))
    try:
        yield
    finally:
        _STATE.clear()
        _STATE.update(prev)
        random.setstate(py_state)
        np.random.set_state(np_state)
