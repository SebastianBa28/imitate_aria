"""Turning predicted keypoint chunks into one target per tick (no torch, no ROS).

A chunk predicted at time t0 holds positions for t0 + dt, t0 + 2 dt, ... (absolute keypoints, so chunks from
different ticks can be averaged point by point). TemporalEnsembler blends every chunk younger than window_s at
the query time (linear interpolation inside each chunk), weight exp(-k * age / dt): k > 0 favours newer chunks,
k = 0 is a plain mean, k < 0 favours older ones (ACT's choice, smoother but laggier).
ramp_s > 0 fades every new chunk in: its weight is also scaled by (now - t0 + dt) / ramp_s (capped at 1), so a fresh
chunk takes over from the older ones over ramp_s instead of at once (useful when chunks come every few ticks).
"""
from collections import deque

import numpy as np


class TemporalEnsembler:
    def __init__(self, window_s=1.0, k=0.5, ramp_s=0.0):
        self.window_s, self.k, self.ramp_s = float(window_s), float(k), float(ramp_s)
        self.chunks = deque()

    def reset(self):
        self.chunks.clear()

    def add(self, t0, chunk, dt):
        """chunk (T, K, 3) predicted at time t0 for t0 + dt * (1..T)."""
        self.chunks.append((float(t0), float(dt), np.asarray(chunk, dtype=np.float64)))
        while self.chunks and self.chunks[-1][0] - self.chunks[0][0] > self.window_s:
            self.chunks.popleft()

    @staticmethod
    def _at(t0, dt, chunk, tau):
        """Position at time tau inside one chunk, None outside its span (clamped to its first step before it)."""
        x = (tau - t0) / dt - 1.0                    # fractional index into chunk
        T = len(chunk)
        if x > T - 1:
            return None
        if x <= 0:
            return chunk[0]
        i = int(np.floor(x))
        f = x - i
        return chunk[i] if f == 0 else (1 - f) * chunk[i] + f * chunk[min(i + 1, T - 1)]

    def query(self, tau, now=None):
        """Blended (K, 3) target for time tau, or None with no chunk covering tau. now: the current time, for the
        fade-in (ramp_s); without it chunks enter at full weight."""
        if not self.chunks:
            return None
        t_new = self.chunks[-1][0]
        acc, wsum = None, 0.0
        for t0, dt, chunk in self.chunks:
            p = self._at(t0, dt, chunk, tau)
            if p is None:
                continue
            w = np.exp(-self.k * (t_new - t0) / dt)
            if self.ramp_s > 0 and now is not None:
                w *= min(1.0, max(now - t0 + dt, 0.0) / self.ramp_s)
            acc = w * p if acc is None else acc + w * p
            wsum += w
        return None if acc is None else acc / wsum

    def spread(self, tau):
        """Largest distance (m) between the chunks' predictions for tau: how much consecutive ticks disagree."""
        pts = [p for t0, dt, c in self.chunks if (p := self._at(t0, dt, c, tau)) is not None]
        if len(pts) < 2:
            return 0.0
        P = np.stack(pts)
        return float(np.max(np.linalg.norm(P - P.mean(0), axis=-1)))
