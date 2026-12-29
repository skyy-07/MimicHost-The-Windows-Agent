"""Digraph keystroke timing, typo injection and repair.

Latency model
-------------
Inter-keystroke intervals are log-normal with a median that grows with the
physical key distance, same-finger reaches and hand alternation, and shrinks
for high-frequency bigrams::

    t ~ LogNormal( mu(d(k1, k2)), sigma^2 )

The intercept ``mu_0`` is *calibrated per persona* so that the expected
interval over a reference English corpus matches the persona's WPM.  This
keeps the model honest: changing ``baseline_wpm`` changes the whole cadence
in a physically consistent way instead of applying a global multiplier.

Error model
-----------
A fraction of keystrokes land on a geometrically adjacent key (or swap with
the following character).  A detected error triggers a reaction delay of
250-450 ms, backspaces back to the error, and a retype.  Undetected errors
remain in the text, which is exactly what makes synthetic typing look human
to statistical tests.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field

from mimichost.kinematics.layout import QWERTY, QWERTY_LAYOUT, char_to_keys
from mimichost.models import Persona

__all__ = ["KeyEvent", "KeyboardModel", "TypingResult", "TypoRecord"]

#: Reference corpus used only for WPM calibration.  Business English, mixed
#: case and punctuation, so the bigram mix resembles real office typing.
_CALIBRATION_TEXT = (
    "Please find the revised invoice attached. I have updated the ledger with "
    "the corrected figures and flagged the two outstanding line items for review. "
    "Could you confirm the purchase order number before we send this to the vendor? "
    "The quarterly report is due on Friday and the finance team needs the final numbers."
)

#: Bigrams that experienced typists produce faster than the geometric model
#: predicts, because they are over-learned motor chunks.  Values are the
#: latency discount in milliseconds.
_FAST_BIGRAMS: dict[str, float] = {
    "th": 11, "he": 10, "in": 9, "er": 8, "an": 8, "re": 8, "on": 7,
    "at": 7, "en": 7, "nd": 7, "ti": 6, "es": 6, "or": 6, "te": 6,
    "of": 5, "ed": 5, "is": 5, "it": 5, "al": 5, "ar": 5, "st": 5,
    "to": 5, "nt": 5, "ng": 5, "se": 5, "ha": 4, "as": 4, "ou": 4,
    "io": 4, "le": 4, "ve": 4, "co": 4, "me": 4, "de": 4, "hi": 4,
    "ri": 3, "ro": 3, "ic": 3, "ne": 3, "ea": 3, "ra": 3, "ce": 3,
}

_DIST_COEFF_MS = 9.2
_SAME_FINGER_MS = 21.0
_SAME_HAND_MS = 5.0
_MAX_INTERVAL_MS = 2400.0


@dataclass(frozen=True, slots=True)
class KeyEvent:
    t_ms: float
    key: str
    is_down: bool


@dataclass(frozen=True, slots=True)
class TypoRecord:
    target_index: int
    intended: str
    actual: str
    detected: bool
    corrected: bool
    detect_delay_ms: float | None = None


@dataclass
class TypingResult:
    events: list[KeyEvent] = field(default_factory=list)
    final_text: str = ""
    typos: list[TypoRecord] = field(default_factory=list)
    n_corrections: int = 0
    duration_ms: float = 0.0
    inter_key_ms: list[float] = field(default_factory=list)

    @property
    def typed_errors(self) -> int:
        return len(self.typos)

    def cadence_summary(self) -> dict[str, float]:
        if not self.inter_key_ms:
            return {}
        xs = self.inter_key_ms
        return {
            "count": float(len(xs)),
            "mean_ms": statistics.fmean(xs),
            "median_ms": statistics.median(xs),
            "stdev_ms": statistics.pstdev(xs) if len(xs) > 1 else 0.0,
            "p95_ms": sorted(xs)[int(0.95 * (len(xs) - 1))],
        }


@dataclass
class _PendingError:
    target_index: int
    buffer_index: int
    typo: TypoRecord
    detect_at: float | None  # absolute ms; None means never detected
    resolved: bool = False


class KeyboardModel:
    """Deterministic, persona-conditioned typing simulator."""

    def __init__(self, persona: Persona, rng: object, layout: QWERTY | None = None) -> None:
        self.persona = persona
        self.rng = rng
        self.layout = layout or QWERTY_LAYOUT
        self._bigram_table = self._build_delta_table()
        if persona.keyboard_intercept_ms is not None:
            self._mu0 = float(persona.keyboard_intercept_ms)
        else:
            self._mu0 = self._calibrate(persona.mean_char_interval_ms)

    # -- calibration -------------------------------------------------------
    def _build_delta_table(self) -> list[tuple[float, float]]:
        """For every bigram in the reference text: (extra_ms, pause_ms)."""
        rows: list[tuple[float, float]] = []
        text = _CALIBRATION_TEXT
        prev = ""
        for ch in text:
            key, _ = char_to_keys(ch)
            extra = 0.0
            if prev:
                extra = self._key_delta(prev, key)
            pause = self._cognitive_pause(prev, key)
            rows.append((extra, pause))
            prev = key
        return rows

    def _key_delta(self, prev: str, key: str) -> float:
        d = self.layout.distance(prev, key)
        delta = _DIST_COEFF_MS * d
        if self.layout.same_finger(prev, key):
            delta += _SAME_FINGER_MS
        elif self.layout.same_hand(prev, key):
            delta += _SAME_HAND_MS
        bigram = (prev + key).lower()
        delta -= _FAST_BIGRAMS.get(bigram, 0.0)
        return max(0.0, delta)

    def _cognitive_pause(self, prev: str, key: str) -> float:
        """Deterministic part of the pause, in ms (stochastic part added live)."""
        if prev == "\n":
            return 380.0
        if key == "\n":
            return 160.0
        if prev and prev in ".!?":
            return 240.0
        if prev and prev in ",;:":
            return 90.0
        if key == " ":
            return 55.0
        if key.isdigit() or key in "[]\\-=/'`":
            return 65.0
        return 0.0

    def _mean_interval(self, mu0: float) -> float:
        sigma = self.persona.digraph_sigma
        acc = 0.0
        for extra, pause in self._bigram_table:
            acc += math.exp(math.log(max(1.0, mu0 + extra)) + 0.5 * sigma * sigma) + pause
        return acc / max(1, len(self._bigram_table))

    def _calibrate(self, target_ms: float) -> float:
        lo, hi = 25.0, 900.0
        for _ in range(48):
            mid = 0.5 * (lo + hi)
            if self._mean_interval(mid) < target_ms:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    # -- public API --------------------------------------------------------
    def interval_ms(self, prev_key: str, key: str) -> float:
        sigma = self.persona.digraph_sigma
        delta = self._key_delta(prev_key, key) if prev_key else 0.0
        median = max(18.0, self._mu0 + delta)
        value: float = float(self.rng.lognormvariate(math.log(median), sigma))  # type: ignore[attr-defined]
        value += self._cognitive_pause(prev_key, key)
        # Occasional hesitation: planning the next word / glancing away.
        if self.rng.random() < 0.012:  # type: ignore[attr-defined]
            value += self.rng.uniform(320.0, 950.0)  # type: ignore[attr-defined]
        return min(_MAX_INTERVAL_MS, value)

    def type_text(self, text: str, start_ms: float = 0.0) -> TypingResult:
        rng = self.rng
        result = TypingResult()
        now = start_ms
        i = 0
        buffer: list[str] = []
        pending: list[_PendingError] = []
        prev_key = ""

        def emit(key: str, t: float, *, shift: bool = False, hold: float | None = None) -> None:
            h = hold if hold is not None else rng.uniform(58.0, 104.0)  # type: ignore[attr-defined]
            if shift:
                result.events.append(KeyEvent(max(start_ms, t - 22.0), "shift", True))
                result.events.append(KeyEvent(t + h + 16.0, "shift", False))
            result.events.append(KeyEvent(t, key, True))
            result.events.append(KeyEvent(t + h, key, False))

        def correct(err: _PendingError) -> None:
            nonlocal now, i
            # Notice -> hands move to Backspace -> clear -> resume.
            now += rng.uniform(180.0, 320.0)  # type: ignore[attr-defined]
            n_back = len(buffer) - err.buffer_index
            for _ in range(max(0, n_back)):
                emit("backspace", now, hold=rng.uniform(52.0, 88.0))  # type: ignore[attr-defined]
                now += rng.uniform(104.0, 178.0)  # type: ignore[attr-defined]
                if buffer:
                    buffer.pop()
            now += rng.uniform(110.0, 240.0)  # type: ignore[attr-defined]
            i = err.target_index
            err.resolved = True
            result.n_corrections += 1
            # Later errors were typed on top of the text we just deleted.
            for other in pending:
                if not other.resolved and other.buffer_index >= err.buffer_index:
                    other.resolved = True
            pending[:] = [p for p in pending if not p.resolved]

        while i < len(text) or any(not p.resolved and p.detect_at is not None for p in pending):
            due = [p for p in pending if not p.resolved and p.detect_at is not None and p.detect_at <= now]
            if due:
                correct(min(due, key=lambda p: p.detect_at or 0.0))
                continue

            if i >= len(text):
                # Nothing left to type; wait for the pending detection to fire.
                target = min(
                    (p.detect_at for p in pending if not p.resolved and p.detect_at is not None),
                    default=None,
                )
                if target is None:
                    break
                now = max(now, target)
                continue

            ch = text[i]
            key, shift = char_to_keys(ch)
            gap = self.interval_ms(prev_key, key)
            now += gap
            result.inter_key_ms.append(gap)

            # -- error injection ------------------------------------------
            make_typo = (
                ch.isalnum()
                and rng.random() < self.persona.typo_rate  # type: ignore[attr-defined]
                and bool(self.layout.neighbours(key))
            )
            transposed = False
            if make_typo and i + 1 < len(text) and ch.isalpha() and text[i + 1].isalpha():
                transposed = rng.random() < 0.18  # type: ignore[attr-defined]

            if transposed:
                a, b = text[i], text[i + 1]
                ka, sa = char_to_keys(a)
                kb, sb = char_to_keys(b)
                emit(kb, now, shift=sb)
                now += rng.uniform(46.0, 92.0)  # type: ignore[attr-defined]
                emit(ka, now, shift=sa)
                buffer.extend([b, a])
                delay = rng.uniform(250.0, 450.0)  # type: ignore[attr-defined]
                detected = rng.random() < self.persona.typo_detection_rate  # type: ignore[attr-defined]
                typo = TypoRecord(
                    target_index=i,
                    intended=a + b,
                    actual=b + a,
                    detected=detected,
                    corrected=detected,
                    detect_delay_ms=delay,
                )
                result.typos.append(typo)
                pending.append(
                    _PendingError(
                        target_index=i,
                        buffer_index=len(buffer) - 2,
                        typo=typo,
                        detect_at=now + delay if detected else None,
                    )
                )
                prev_key = ka
                i += 2
                continue

            if make_typo:
                candidates = self.layout.neighbours(key)
                total = sum(w for _, w in candidates)
                pick = rng.random() * total  # type: ignore[attr-defined]
                wrong = key
                for cand, w in candidates:
                    pick -= w
                    if pick <= 0:
                        wrong = cand
                        break
                emit(wrong, now, shift=shift)
                actual = wrong.upper() if (shift and wrong.isalpha()) else wrong
                buffer.append(actual)
                delay = rng.uniform(250.0, 450.0)  # type: ignore[attr-defined]
                detected = rng.random() < self.persona.typo_detection_rate  # type: ignore[attr-defined]
                typo = TypoRecord(
                    target_index=i,
                    intended=ch,
                    actual=actual,
                    detected=detected,
                    corrected=detected,
                    detect_delay_ms=delay,
                )
                result.typos.append(typo)
                pending.append(
                    _PendingError(
                        target_index=i,
                        buffer_index=len(buffer) - 1,
                        typo=typo,
                        detect_at=now + delay if detected else None,
                    )
                )
                prev_key = wrong
                i += 1
                continue

            emit(key, now, shift=shift)
            buffer.append(ch)
            prev_key = key
            i += 1

        result.events.sort(key=lambda e: e.t_ms)
        result.final_text = "".join(buffer)
        result.duration_ms = max(0.0, now - start_ms)
        return result

    def press_hotkey(self, keys: list[str], t_ms: float) -> list[KeyEvent]:
        """Emit a chord such as ``["ctrl", "s"]`` held for a human-ish duration."""
        if not keys:
            return []
        events: list[KeyEvent] = []
        t = t_ms
        for k in keys[:-1]:
            events.append(KeyEvent(t, k, True))
            t += self.rng.uniform(18.0, 42.0)  # type: ignore[attr-defined]
        hold = self.rng.uniform(62.0, 96.0)  # type: ignore[attr-defined]
        events.append(KeyEvent(t, keys[-1], True))
        events.append(KeyEvent(t + hold, keys[-1], False))
        for k in reversed(keys[:-1]):
            t += self.rng.uniform(16.0, 38.0)  # type: ignore[attr-defined]
            events.append(KeyEvent(t + hold, k, False))
        events.sort(key=lambda e: e.t_ms)
        return events
