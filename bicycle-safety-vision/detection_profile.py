"""Optional camera-specific gates for YOLO person candidates before ByteTrack."""

import json
import math


class DetectionProfile:
    def __init__(self, path):
        data = json.loads(path.read_text(encoding="utf-8"))
        unknown = set(data) - {
            "exclusion_rectangles", "exclusion_max_box_top", "max_width_height_ratio",
        }
        if unknown:
            raise ValueError(f"Unknown detection profile keys: {sorted(unknown)}")
        self.rectangles = data.get("exclusion_rectangles", [])
        for left, top, right, bottom in self.rectangles:
            if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
                raise ValueError("Exclusion rectangles must have ordered normalized coordinates.")
        self.max_box_top = data.get("exclusion_max_box_top", 1.0)
        if not 0 <= self.max_box_top <= 1:
            raise ValueError("exclusion_max_box_top must be in [0, 1].")
        self.max_ratio = data.get("max_width_height_ratio")
        if self.max_ratio is not None and (
            not math.isfinite(self.max_ratio) or self.max_ratio <= 0
        ):
            raise ValueError("The maximum width/height ratio must be finite and positive.")

    def rejection(self, box, width, height):
        left, top, right, bottom = box[:4]
        box_width, box_height = right - left, bottom - top
        if box_width <= 0 or box_height <= 0:
            return "empty_box"
        area = box_width * box_height
        for x1, y1, x2, y2 in self.rectangles:
            overlap_width = min(right, x2 * width) - max(left, x1 * width)
            overlap_height = min(bottom, y2 * height) - max(top, y1 * height)
            if (top <= self.max_box_top * height
                    and max(0, overlap_width) * max(0, overlap_height) >= 0.85 * area):
                return "camera_exclusion"
        if self.max_ratio is not None and box_width > self.max_ratio * box_height:
            return "wide_box"
        return None
