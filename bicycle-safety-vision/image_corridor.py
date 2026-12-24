"""Image-space straight-ahead corridor and foot-point warning rule."""

import json
import math


class Corridor:
    def __init__(self, path):
        data = json.loads(path.read_text(encoding="utf-8"))
        allowed = {"far", "near", "horizon_seconds", "min_closing_speed", "usable_frames"}
        if set(data) - allowed:
            raise ValueError("Unknown corridor key")
        self.far = tuple(data["far"])
        self.near = tuple(data["near"])
        for y, left, right in (self.far, self.near):
            if not (0 <= y <= 1 and 0 <= left < right <= 1):
                raise ValueError("Use normalized corridor cross-sections [y, left, right].")
        if self.far[0] >= self.near[0]:
            raise ValueError("The far section must be above the near section.")
        self.horizon = data.get("horizon_seconds", 2.0)
        self.min_closing_speed = data.get("min_closing_speed", 0.035)
        if not all(math.isfinite(value) and value > 0
                   for value in (self.horizon, self.min_closing_speed)):
            raise ValueError("The horizon and minimum closing speed must be finite and positive.")
        self.usable = data.get("usable_frames")
        if self.usable is not None:
            for start, end in self.usable:
                if type(start) is not int or type(end) is not int or not 0 <= start < end:
                    raise ValueError("Usable ranges are half-open nonnegative frame intervals.")

    def available(self, frame):
        return self.usable is None or any(start <= frame < end for start, end in self.usable)

    def lateral_offsets(self, foot):
        x, y = foot
        far_y, far_left, far_right = self.far
        near_y, near_left, near_right = self.near
        if not far_y <= y <= near_y:
            return None
        fraction = (y - far_y) / (near_y - far_y)
        left = far_left + fraction * (near_left - far_left)
        right = far_right + fraction * (near_right - far_right)
        return left - x, x - right

    def warning(self, foot, previous, earlier, seconds):
        offsets = self.lateral_offsets(foot)
        if offsets is None:
            return None
        side = 0 if offsets[0] > offsets[1] else 1
        distance = offsets[side]
        if distance <= 0:
            return "IN PATH"
        previous_offsets = self.lateral_offsets(previous) if previous is not None else None
        earlier_offsets = self.lateral_offsets(earlier) if earlier is not None else None
        if previous_offsets is None or earlier_offsets is None:
            return None
        # One step of apparent closing can come from box jitter or camera motion.
        closing_speed = min(previous_offsets[side] - distance,
                            earlier_offsets[side] - previous_offsets[side]) / seconds
        if closing_speed >= self.min_closing_speed and distance <= closing_speed * self.horizon:
            return "APPROACHING PATH"
        return None

    def vertices(self):
        far_y, far_left, far_right = self.far
        near_y, near_left, near_right = self.near
        return [(far_left, far_y), (far_right, far_y), (near_right, near_y), (near_left, near_y)]
