"""Short, camera-compensated tracks for the optional RGB hunt controller."""
import math

import numpy as np
import torch

from mc_rl.hunt_vision import HuntAim


def _difference(a, b):
    """Yaw wraps at 360 degrees, pitch does not."""
    yaw, pitch = a - b
    return np.array([(yaw + 180) % 360 - 180, pitch])


class HuntTracker(HuntAim):
    """Follow one heatmap peak. Predictions alone never authorize movement."""

    def reset(self):
        super().reset()
        self._forget()

    def _forget(self):
        self.bearing = None
        self.velocity = np.zeros(2)
        self.span = None
        self.close_patch = None
        self.last_seen = -1000

    def _match(self, candidates, camera, elapsed):
        # Angles are in degrees. Extrapolate at most two decisions.
        predicted = _difference(self.bearing, camera) + self.velocity * min(elapsed, 8)
        best, cost = None, math.inf
        # Perspective can change quickly when the target fills the view.
        gate = max(12 + min(elapsed, 12), min(32., 1.25 * self.span))
        for candidate in candidates:
            score, x, y, size = candidate
            if score < .35:
                continue
            offset = np.degrees(np.arctan((np.array([x, y]) - 31.5) / 45.7))
            error = np.linalg.norm(offset - predicted)
            scale_change = abs(math.log(size / self.span))
            if error > gate or scale_change > math.log(3):
                continue
            penalty = .016 * error + .11 * scale_change - score
            if penalty < cost:
                best, cost = candidate, penalty
        return best, predicted

    def plan(self, rgb, state, proposed, repeat):
        self.info = None
        tick = int(state["ticks"])
        if not self.eligible(state, proposed, repeat):
            self._forget()
            return None
        candidates = self.detector.candidates(torch.as_tensor(rgb, device=self.device))
        camera = np.array([state["yaw"], state["pitch"]], dtype=float)
        elapsed = tick - self.last_seen
        active = self.bearing is not None and 0 < elapsed <= 20
        best = candidates[0]
        self.info = dict(score=best[0], x=best[1], y=best[2], size=best[3],
                         peak=best, proposed=proposed, applied=False, mode="base")
        if not active:
            self._forget()
            threshold = .60 if proposed in ("attack", "attack_chase") else .75
            if best[0] < threshold:
                return None
            self.start = tick
            mode = "acquire"
        else:
            if tick - self.start >= 96:
                self._forget()
                self.pause_until = tick + 32
                self.info["mode"] = "timeout"
                return None
            best, predicted = self._match(candidates, camera, elapsed)
            if best is None or best[0] < .52:
                # Never refresh the track with a weak observation. Four missed
                # decisions at most, then return control even if peaks persist.
                if elapsed > 16 or (tick - self.start == 4 and tick - self.last_swing >= 12):
                    self._forget()
                    self.info["mode"] = "lost"
                    return None
                if best is None:
                    x, y = 31.5 + 45.7 * np.tan(np.radians(predicted.clip(-35, 35)))
                    score, size, mode = 0., self.span, "predict"
                else:
                    score, x, y, size = best
                    mode = "weak"
                self.info.update(score=score, x=float(x), y=float(y), size=size,
                                 mode=mode, applied=True)
                return self.direct(x, y, size, tick, limit=8., observe_only=True)
            mode = "reacquire" if elapsed > 4 else "follow"

        score, x, y, size = best
        self.info.update(score=score, x=x, y=y, size=size, mode=mode, applied=True)
        bearing = camera + np.degrees(np.arctan((np.array([x, y]) - 31.5) / 45.7))
        if active:
            change = _difference(bearing, self.bearing) / elapsed
            self.velocity = .5 * self.velocity + .5 * change.clip(-2, 2)
        self.bearing, self.span, self.last_seen = bearing, size, tick

        # An unchanged center patch after a close click is often bark.
        patch = rgb[25:39, 25:39].astype(np.float32)
        if self.close_patch is not None and tick - self.last_swing >= 12:
            if np.abs(patch - self.close_patch).mean() < 2:
                self.info["mode"] = "static"
                self._forget()
                self.pause_until = tick + 32
                return "noop", [{} for _ in range(4)]
            self.close_patch = None
        action = self.direct(x, y, size, tick, limit=10. if active else 5.)
        if tick == self.last_swing:
            self.close_patch = patch if size >= 13 else None
        return action
