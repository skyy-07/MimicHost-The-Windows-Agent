"""QWERTY physical geometry.

The layout is modelled as a staggered grid in *key units* (1 unit = one
alphanumeric key pitch, ~19.05 mm on a standard 104-key board).  Distance in
key units is the primary predictor of digraph latency and of which key a
miss lands on, so it needs to be physically plausible rather than a naive
lookup table.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

__all__ = ["QWERTY", "KeyPos", "char_to_keys", "shifted_char"]

#: Rows are listed top-down.  The float is the x-offset of the row's first key
#: (stagger), in key units.
_ROWS: tuple[tuple[str, float, float], ...] = (
    ("1234567890-=", 0.00, 0.0),
    ("qwertyuiop[]", 0.50, 1.0),
    ("asdfghjkl;'", 0.75, 2.0),
    ("zxcvbnm,./", 1.25, 3.0),
)

_FINGERS: dict[str, tuple[str, int]] = {
    # (hand, finger) with 0 = pinky ... 3 = index, 4 = thumb
    "1": ("L", 0), "q": ("L", 0), "a": ("L", 0), "z": ("L", 0),
    "2": ("L", 1), "w": ("L", 1), "s": ("L", 1), "x": ("L", 1),
    "3": ("L", 2), "e": ("L", 2), "d": ("L", 2), "c": ("L", 2),
    "4": ("L", 3), "r": ("L", 3), "f": ("L", 3), "v": ("L", 3),
    "5": ("L", 3), "t": ("L", 3), "g": ("L", 3), "b": ("L", 3),
    "6": ("R", 3), "y": ("R", 3), "h": ("R", 3), "n": ("R", 3),
    "7": ("R", 3), "u": ("R", 3), "j": ("R", 3), "m": ("R", 3),
    "8": ("R", 2), "i": ("R", 2), "k": ("R", 2), ",": ("R", 2),
    "9": ("R", 1), "o": ("R", 1), "l": ("R", 1), ".": ("R", 1),
    "0": ("R", 0), "p": ("R", 0), ";": ("R", 0), "/": ("R", 0),
    "-": ("R", 0), "=": ("R", 0), "[": ("R", 0), "]": ("R", 0),
    "'": ("R", 0),
    " ": ("T", 4),
}

_SHIFTED: dict[str, str] = {
    "!": "1", "@": "2", "#": "3", "$": "4", "%": "5", "^": "6",
    "&": "7", "*": "8", "(": "9", ")": "0", "_": "-", "+": "=",
    "{": "[", "}": "]", "|": "\\", ":": ";", '"': "'", "<": ",",
    ">": ".", "?": "/", "~": "`",
}
_SHIFTED_CHARS: dict[str, str] = {base: shifted for shifted, base in _SHIFTED.items()}


@dataclass(frozen=True, slots=True)
class KeyPos:
    name: str
    x: float
    y: float
    hand: str
    finger: int

    @property
    def point(self) -> tuple[float, float]:
        return (self.x, self.y)


class QWERTY:
    """Static geometry table with cached distance lookups."""

    def __init__(self) -> None:
        positions: dict[str, KeyPos] = {}
        for row, x0, y in _ROWS:
            for i, ch in enumerate(row):
                hand, finger = _FINGERS.get(ch, ("R", 0))
                positions[ch] = KeyPos(ch, x0 + i, y, hand, finger)
        positions[" "] = KeyPos(" ", 4.6, 4.0, "T", 4)
        positions["\\"] = KeyPos("\\", 13.5, 1.0, "R", 0)
        positions["`"] = KeyPos("`", -1.0, 0.0, "L", 0)
        positions["\n"] = KeyPos("\n", 13.0, 2.0, "R", 0)
        positions["\t"] = KeyPos("\t", -1.5, 1.0, "L", 0)
        positions["\b"] = KeyPos("\b", 13.0, 0.0, "R", 0)
        self.positions = positions
        self._neighbours: dict[str, tuple[tuple[str, float], ...]] = {}
        self._build_neighbours()

    # -- geometry ----------------------------------------------------------
    def pos(self, key: str) -> KeyPos:
        try:
            return self.positions[key]
        except KeyError:
            return self.positions[" "]

    def distance(self, a: str, b: str) -> float:
        """Euclidean distance between two keys in key units."""
        pa, pb = self.pos(a), self.pos(b)
        return math.hypot(pa.x - pb.x, pa.y - pb.y)

    def same_finger(self, a: str, b: str) -> bool:
        pa, pb = self.pos(a), self.pos(b)
        return pa.hand == pb.hand and pa.finger == pb.finger and a != b

    def same_hand(self, a: str, b: str) -> bool:
        return self.pos(a).hand == self.pos(b).hand

    # -- typo adjacency ----------------------------------------------------
    def _build_neighbours(self) -> None:
        keys = [k for k in self.positions if k not in {"\b", "\n", "\t"}]
        for k in keys:
            pk = self.pos(k)
            scored: list[tuple[str, float]] = []
            for other in keys:
                if other == k:
                    continue
                po = self.pos(other)
                d = math.hypot(pk.x - po.x, pk.y - po.y)
                if d > 2.2:
                    continue
                # Horizontal neighbours are the most common slips.
                weight = math.exp(-1.35 * d)
                if pk.hand == po.hand and pk.finger == po.finger:
                    weight *= 0.55  # same-finger reach is rarer but happens
                scored.append((other, weight))
            scored.sort(key=lambda t: t[1], reverse=True)
            self._neighbours[k] = tuple(scored[:8])

    def neighbours(self, key: str) -> tuple[tuple[str, float], ...]:
        return self._neighbours.get(key, ())


@lru_cache(maxsize=1)
def default_layout() -> QWERTY:
    return QWERTY()


def char_to_keys(ch: str) -> tuple[str, bool]:
    """Map a character to ``(logical_key, needs_shift)``.

    Control characters map onto their named keys.  Unmapped characters fall
    back to typing the character itself, which the Windows agent resolves
    through a virtual-key table.
    """
    if ch == " ":
        return (" ", False)
    if ch == "\n":
        return ("\n", False)
    if ch == "\t":
        return ("\t", False)
    if ch == "\b":
        return ("\b", False)
    if ch in _SHIFTED:
        return (_SHIFTED[ch], True)
    if ch.isalpha():
        return (ch.lower(), ch.isupper())
    if ch in default_layout().positions:
        return (ch, False)
    return (ch, False)


def shifted_char(key: str) -> str | None:
    """Return the shifted character produced by ``key``, if one exists."""
    return _SHIFTED_CHARS.get(key)


QWERTY_LAYOUT = default_layout()
