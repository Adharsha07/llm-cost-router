"""Deterministic "randomness".

Every random-looking choice in this project (does the model answer correctly?
does this call hit a rate limit? how much jitter?) comes from hashing the
names of the things involved. The same request, model and attempt always get
the same number, so every run, test and CI job sees identical results, and you
can still change the outcome on purpose by changing the seed.
"""

from __future__ import annotations

import hashlib


def unit(*parts: object) -> float:
    """Return a stable number in [0, 1) for the given parts.

    >>> unit("r001", "small", 1) == unit("r001", "small", 1)
    True
    """
    key = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(key).digest()
    return int.from_bytes(digest[:8], "big") / 2**64
