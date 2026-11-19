"""Temporal confirmation: a class must persist over several detector runs before it counts.

One-frame false positives (a bush that looks like a deer for 1/10 s) are the main
source of false alarms; requiring 2 of the last 4 runs removes most of them while
adding well under a second of delay.
"""

from __future__ import annotations

from collections import deque


class TemporalConfirmer:
    def __init__(self, min_hits: int = 2, window: int = 4, max_age_s: float = 4.0):
        self.min_hits, self.window, self.max_age = int(min_hits), int(window), float(max_age_s)
        self.history: deque[tuple[float, frozenset[str]]] = deque(maxlen=self.window)

    def update(self, labels: set[str], now: float) -> set[str]:
        self.history.append((now, frozenset(labels)))
        recent = [s for t, s in self.history if now - t <= self.max_age]
        counts: dict[str, int] = {}
        for s in recent:
            for lab in s:
                counts[lab] = counts.get(lab, 0) + 1
        return {lab for lab, n in counts.items() if n >= self.min_hits}

    def reset(self):
        self.history.clear()
