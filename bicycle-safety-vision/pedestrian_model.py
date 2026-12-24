"""Portable motion-only pedestrian crossing model."""
import json
from math import exp

import numpy as np

HORIZON = 2.0


def motion_features(x, y, vx, vy):
    return (x, y, vx, vy, abs(vx), abs(vy), abs(x - 0.5),
            abs(x + vx - 0.5), (0.5 - x) * vx, y * abs(vx))


class MotionModel:
    def __init__(self, path):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["format"] != "pedestrian-motion-logistic-v1":
            raise ValueError("Unsupported pedestrian prediction model")
        self.weights = np.asarray(data["weights"], dtype=float)
        self.bias = float(data["bias"])
        self.threshold = float(data["threshold"])
        if (self.weights.shape != (len(motion_features(0, 0, 0, 0)),)
                or not np.isfinite(self.weights).all() or not np.isfinite(self.bias)
                or not 0 < self.threshold < 1):
            raise ValueError("Invalid pedestrian prediction model")

    def probability(self, x, y, vx, vy):
        score = self.weights @ motion_features(x, y, vx, vy) + self.bias
        return 1 / (1 + exp(-max(-60, min(60, score))))

    def predicts_crossing(self, x, y, vx, vy):
        return self.probability(x, y, vx, vy) >= self.threshold
