"""Optional animal localization on standard 64 x 64 RGB observations."""
import math

import numpy as np
import torch
from torch import nn


class AnimalLocator(nn.Module):
    """Predict a center score and log apparent size on a stride-two grid."""
    def __init__(self):
        super().__init__()
        layers = []
        channels = 3
        for width, stride in [(24, 1), (32, 2), (32, 1), (48, 1), (48, 1), (48, 1), (32, 1)]:
            layers.extend([nn.Conv2d(channels, width, 3, stride, 1, bias=False),
                           nn.BatchNorm2d(width), nn.SiLU()])
            channels = width
        self.encoder = nn.Sequential(*layers)
        self.head = nn.Conv2d(channels, 2, 1)

    def forward(self, rgb):
        return self.head(self.encoder(rgb))

    def _maps(self, rgb):
        images = rgb.permute(0, 3, 1, 2).float() / 127.5 - 1
        return self(images).unbind(1)

    @torch.no_grad()
    def predict(self, rgb):
        score, size = self._maps(rgb)
        return self._peak(score, size)

    @staticmethod
    def _peak(score, size):
        peak, index = score.flatten(1).max(1)
        batch = torch.arange(len(score), device=score.device)
        radius = size.flatten(1)[batch, index].clamp(-1.5, 1.5).exp() * 10
        return torch.stack((peak.sigmoid(), (index % 32)*2, (index // 32)*2, radius), 1)

    @torch.no_grad()
    def describe(self, rgb, multiple=False):
        """H4D appearance features at the peak and in its immediate surroundings."""
        images = rgb.permute(0, 3, 1, 2).float() / 127.5 - 1
        features = self.encoder(images)
        score, size = self.head(features).unbind(1)
        if multiple:
            if len(images) != 1:
                raise ValueError("Multiple peaks require a single observation")
            peak = self._peaks(score, size)
            i = torch.zeros(len(peak), dtype=torch.long, device=images.device)
        else:
            peak = self._peak(score, size)
            i = torch.arange(len(images), device=images.device)
        x, y = peak[:, 1].long(), peak[:, 2].long()

        def pooled(tensor, width):
            return nn.functional.avg_pool2d(tensor, width, 1, width//2, count_include_pad=False)

        # 32 feature channels at three scales, 3 RGB channels at two scales.
        local = [m[i, :, y//2, x//2] for m in (features, pooled(features, 3), pooled(features, 7))]
        local += [pooled(images, width)[i, :, y, x] for width in (5, 13)]
        return peak, torch.cat(local, dim=1)

    @torch.no_grad()
    def candidates(self, rgb):
        """Local maxima of the same heatmap, for one observation."""
        return self._peaks(*self._maps(rgb[None])).tolist()

    @staticmethod
    def _peaks(score, size):
        peaks = score == nn.functional.max_pool2d(score, 5, stride=1, padding=2)
        values, index = score.masked_fill(~peaks, -torch.inf).flatten().topk(6)
        span = size.flatten()[index].clamp(-1.5, 1.5).exp() * 10
        return torch.stack((values.sigmoid(), (index % 32)*2, (index // 32)*2, span), 1)


class HuntAim:
    """Short camera and movement corrections for visible animals in daylight.

    This is an opt-in evaluation controller, not a new action in the BC head.
    Scores and sizes are visual estimates, not measured ranges or hit signals.
    """
    def __init__(self, checkpoint, device):
        self.detector = AnimalLocator()
        self.detector.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.detector.to(device).eval()
        self.device = device
        self.reset()

    def reset(self):
        self.last_seen = self.last_swing = self.start = -1000
        self.pause_until = 0
        self.info = None

    def eligible(self, state, proposed, repeat):
        return (repeat == 1 and state["hand"] == "wooden_sword" and state["air"] >= 292
                and self.pause_until <= int(state["ticks"]) < 10800 and not state["meat"]
                and not proposed.startswith(("craft_", "equip_", "place_", "eat", "dig_", "seal_")))

    def plan(self, rgb, state, proposed, repeat):
        self.info = None
        if not self.eligible(state, proposed, repeat):
            return None
        result = self.detector.predict(torch.as_tensor(rgb[None], device=self.device))[0].tolist()
        return self.correct(result, int(state["ticks"]), proposed)

    def correct(self, detection, tick, proposed):
        score, x, y, size = detection
        self.info = dict(score=score, x=x, y=y, size=size, proposed=proposed, applied=False)
        tracking = tick-self.last_seen <= 8
        swing = proposed in ("attack", "attack_chase")
        threshold = .52 if tracking else (.60 if swing else .75)
        if score < threshold:
            if tracking and tick-self.last_swing <= 8:
                self.info['applied'] = True
                # A single short step after loss. Reobserve before committing to more motion.
                self.last_seen = -1000
                return "forward", [{"forward": 1} for _ in range(4)]
            if swing and tick-self.last_swing < 12:
                self.info['applied'] = True
                return "noop", [{} for _ in range(4)]
            return None
        if not tracking:
            self.start = tick
        if tick-self.start >= 96:
            # Give control back to the base policy on persistent detections.
            self.pause_until = tick+32
            return None
        self.last_seen = tick
        self.info['applied'] = True
        return self.direct(x, y, size, tick)

    def direct(self, x, y, size, tick, limit=5., observe_only=False):
        dx, dy = x-31.5, y-31.5
        # Near the image center, a 70 degree square view has focal length ~46 px.
        def angle(offset):
            if abs(offset) <= 1.5:
                return 0.
            return max(-limit, min(limit, math.degrees(math.atan(offset/45.7))))

        n = 4
        yaw, pitch = angle(dx), angle(dy)
        centered = max(abs(dx),abs(dy)) <= max(2.5,min(5.,size*.23))
        approach = not observe_only and max(abs(dx),abs(dy)) <= 6 and size < 13
        click = not observe_only and centered and size >= 7 and tick-self.last_swing >= 12
        if click:
            self.last_swing = tick
        steps = [{} for _ in range(n)]
        for i, step in enumerate(steps):
            if yaw or pitch:
                step["camera"] = np.array([pitch/n, yaw/n],dtype=np.float32)
            if approach:
                step["forward"] = 1
            if click and i == 0:
                step["attack"] = 1
        if click:
            return "attack_chase" if approach else "attack", steps
        if approach:
            return "forward", steps
        if not yaw and not pitch:
            return "noop", steps
        if abs(yaw) > abs(pitch):
            return "turn_right" if yaw > 0 else "turn_left", steps
        return "look_down" if pitch > 0 else "look_up", steps


class PursuitMemory:
    """Episode-local association using predicted RGB centers and the observed camera pose."""

    def __init__(self, branch):
        self.branch = branch
        self.last_press = self.last_seen = self.cached_tick = -1000
        self.current = np.zeros(4, np.float32)
        self.velocity = np.zeros(2)
        self.bearing = None
        self.block_check = -1

    def features(self, rgb, state):
        detection = self.observe(rgb, state)
        if self.branch.escape is None:
            return detection
        # Only the immediate decision after a real unclicked stride can use this signal.
        blocked = (self.enabled(state) and self.block_check == int(state["ticks"]) and
                   state["stuck"] >= 2 and state["no_progress"] >= 2)
        return np.append(detection, np.float32(blocked))

    @staticmethod
    def enabled(state):
        return (state["hand"] == "wooden_sword" and not state["meat"] and
                state["air"] >= 292 and state["ticks"] < 10800 and state["sun"] >= .5)

    @staticmethod
    def difference(a, b):
        yaw, pitch = a - b
        return np.array([(yaw + 180) % 360 - 180, pitch])

    @staticmethod
    def direction(state, detection):
        return np.array([state["yaw"], state["pitch"]]) + np.degrees(
            np.arctan(np.asarray(detection[1:3]) / 45.7))

    def remember(self, state, detection, pressed=False):
        t = int(state["ticks"])
        angle = self.direction(state, detection)
        if self.bearing is None:
            self.velocity[:] = 0
        elif t > self.last_seen:
            speed = self.difference(angle, self.bearing) / (t - self.last_seen)
            self.velocity = .55*self.velocity + .45*np.clip(speed, -2, 2)
        self.bearing = angle
        self.last_seen = self.cached_tick = t
        self.current = np.asarray(detection[:4], dtype=np.float32)
        self.span = float(detection[3])
        if pressed:
            self.last_press = t

    def select(self, state, candidates):
        dt = int(state["ticks"]) - self.last_seen
        prediction = self.bearing + self.velocity * min(dt, 5)
        best, best_cost = None, math.inf
        for candidate in candidates:
            conf, dx, dy, span, peak = candidate
            if conf < .45 or peak < .015:
                continue
            error = np.linalg.norm(self.difference(self.direction(state, candidate), prediction))
            ratio = abs(math.log(span/self.span))
            if error > min(29, 8 + 1.15*dt + .35*self.span) or ratio > math.log(2.8):
                continue
            cost = error + 6*ratio - 6*conf - 2*peak
            if cost < best_cost:
                best, best_cost = candidate[:4], cost
        return best

    @torch.no_grad()
    def observe(self, rgb, state):
        t = int(state["ticks"])
        if not self.enabled(state) or t-self.last_press > 36 or t-self.last_seen > 15:
            self.bearing = None
            self.current = np.zeros(4, np.float32)
        if self.bearing is None or self.cached_tick == t:
            return self.current
        image = torch.as_tensor(rgb[None], device=next(self.branch.parameters()).device)
        best = self.select(state, self.branch.matches(image).tolist())
        if best is None:
            # Keep the bearing briefly, but never give the policy a predicted detection.
            self.cached_tick = t
            self.current = np.zeros(4, np.float32)
        else:
            self.remember(state, best)
        return self.current


class ContactSequence:
    """Refine one already chosen daytime contact macro with four fresh RGB observations."""

    duration = 12
    interval = 3

    @classmethod
    def plan(cls, branch, name, state, repeat, memory=None):
        if memory is not None and repeat == 1 and memory.enabled(state):
            if name in ("attack", "attack_chase"):
                return [PursuitSequence(memory, name, state["ticks"])] * cls.duration
            if name == "forward" and memory.bearing is not None:
                return [PursuitSequence(memory, name, state["ticks"])] * 8
        if (repeat != 1 or name not in ("attack", "attack_chase") or state["hand"] != "wooden_sword"
                or state["air"] < 292 or state["ticks"] >= 10800 or state["sun"] < .5 or state["meat"]):
            return None
        step = cls(branch, name == "attack_chase")
        return [step] * cls.duration

    def __init__(self, branch, chase):
        self.branch = branch
        self.chase = chase
        self.clicked = False
        self.tick = 0
        self.motion = {}

    @staticmethod
    def correction(dx, dy):
        def angle(d):
            if abs(d) <= 1.5:
                return 0.
            return max(-10., min(10., .9 * math.degrees(math.atan(d / 45.7))))
        # Two ticks of camera input and one tick to observe its effect.
        return np.array([angle(dy), angle(dx)], dtype=np.float32) / 2

    def update(self, confidence, dx, dy, span):
        self.motion = {}
        error = max(abs(dx), abs(dy))
        if confidence < .5:
            if self.chase and not self.clicked:
                self.motion["forward"] = 1
            return False
        centered = error <= max(2.5, min(4.5, .26 * span))
        press = not self.clicked and centered and span >= 8
        if press:
            self.clicked = True
        elif not centered:
            self.motion["camera"] = self.correction(dx, dy)
        if self.chase and error < 9 and span < 13 and not press:
            self.motion["forward"] = 1
        return press

    def __call__(self, observation):
        from mc_rl.features import hand_type, pov_array

        phase = self.tick % self.interval
        self.tick += 1
        if hand_type(observation) != "wooden_sword":
            self.motion = {}
            return {}
        press = False
        if phase == 0:
            device = next(self.branch.parameters()).device
            rgb = torch.as_tensor(pov_array(observation, 64)[None], device=device)
            press = self.update(*self.branch.locate(rgb)[0].tolist())
        action = dict(self.motion)
        if phase == self.interval-1:
            action.pop("camera", None)
        if press:
            action["attack"] = 1
        return action


class PursuitSequence(ContactSequence):
    """Follow one observed animal within BC-selected contact or forward macros."""

    def __init__(self, memory, name, start):
        super().__init__(memory.branch, name != "attack")
        self.memory = memory
        self.walk = name == "forward"
        self.start = int(start)
        self.advancing = 0

    def __call__(self, observation):
        from mc_rl.features import pov_array, snapshot
        phase = self.tick % self.interval
        state = snapshot(observation)
        state["ticks"] = t = self.start + self.tick
        self.tick += 1
        if not self.memory.enabled(state):
            self.motion = {}
            self.memory.observe(None, state)
            self.advancing = 0
            return {}
        press = False
        if phase == 0:
            rgb = pov_array(observation, 64)
            target = self.memory.observe(rgb, state)
            if self.memory.bearing is None and not self.walk:
                # No active association. Use the original H4E single-peak decision.
                image = torch.as_tensor(rgb[None], device=next(self.branch.parameters()).device)
                target = self.branch.locate(image)[0].tolist()
            conf, dx, dy, span = target
            if self.walk:
                # Keep the selected walk, shortening it if the animal fills the view.
                self.motion = {"forward": 1} if not conf or (span < 15 and max(abs(dx), abs(dy)) < 12) else {}
                if conf and max(abs(dx), abs(dy)) > 2.5:
                    self.motion["camera"] = self.correction(dx, dy)
            else:
                # Wait for a new frame when two consecutive contact macros overlap in time.
                if t - self.memory.last_press < 11 and not self.clicked:
                    self.motion = {}
                    if conf and max(abs(dx), abs(dy)) > 2.5:
                        self.motion["camera"] = self.correction(dx, dy)
                else:
                    press = self.update(conf, dx, dy, span)
                if press:
                    self.memory.remember(state, target, pressed=True)
        action = dict(self.motion)
        if phase == self.interval-1:
            action.pop("camera", None)
        if press:
            action["attack"] = 1
        self.advancing += action.get("forward", 0)
        if self.tick == self.duration and self.chase and not self.clicked and self.advancing >= 4:
            self.memory.block_check = t + 1
        return action
