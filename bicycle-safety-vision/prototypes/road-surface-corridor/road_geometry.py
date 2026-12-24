"""Estimate image roll and a connected pavement region from video frames."""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np


def grayscale(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def rotation_step(previous, current):
    """Estimate relative image rotation from mutually tracked ground-region corners."""
    height, width = previous.shape
    mask = np.zeros_like(previous)
    mask[round(.57 * height):round(.94 * height), round(.24 * width):round(.76 * width)] = 255
    # Avoid bright, low-texture areas, including painted markings, as feature centers.
    bright = cv2.dilate(cv2.inRange(previous, 195, 255), np.ones((5, 5), np.uint8))
    mask[bright != 0] = 0
    points = cv2.goodFeaturesToTrack(previous, maxCorners=240, qualityLevel=.012,
                                     minDistance=7, mask=mask)
    if points is None or len(points) < 12:
        return None, 0
    flow = dict(winSize=(21, 21), maxLevel=3)
    forward, forward_ok, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None, **flow)
    if forward is None:
        return None, 0
    backward, backward_ok, _ = cv2.calcOpticalFlowPyrLK(current, previous, forward, None, **flow)
    if backward is None:
        return None, 0
    kept = (forward_ok.ravel() == 1) & (backward_ok.ravel() == 1)
    kept &= np.linalg.norm(points - backward, axis=2).ravel() <= 1.2
    origin = points.reshape(-1, 2)[kept]
    destination = forward.reshape(-1, 2)[kept]
    if len(origin) < 12:
        return None, 0
    transform, inliers = cv2.estimateAffinePartial2D(
        origin, destination, method=cv2.RANSAC, ransacReprojThreshold=2.2
    )
    if transform is None:
        return None, 0
    support = origin[inliers.ravel().astype(bool)]
    if len(support) < max(12, .55 * len(origin)):
        return None, len(support)
    if np.ptp(support[:, 0]) < .15 * width or np.ptp(support[:, 1]) < .08 * height:
        return None, len(support)
    cosine, sine = transform[0, 0], transform[1, 0]
    scale = math.hypot(cosine, sine)
    angle = math.degrees(math.atan2(sine, cosine))
    if not .75 <= scale <= 1.35 or abs(angle) > 18:
        return None, len(support)
    return angle, len(support)


class RollEstimator:
    def __init__(self, anchor):
        self.anchor = anchor
        self.reference = None
        self.reference_frame = None
        self.angle = 0.0
        self.vertical_origin = None
        self.detector = cv2.createLineSegmentDetector()

    def vertical_angle(self, gray):
        """Use long, near-vertical scene edges from both sides of the image."""
        height, width = gray.shape
        lines = self.detector.detect(gray)[0]
        if lines is None:
            return None, 0, False
        segments = lines[:, 0]
        starts, ends = segments[:, :2], segments[:, 2:]
        delta = ends - starts
        mid = (ends + starts) / 2
        length = np.linalg.norm(delta, axis=1)
        angles = np.degrees(np.arctan2(-delta[:, 0] * np.sign(delta[:, 1]), abs(delta[:, 1])))
        mask = (length >= .11 * height) & (mid[:, 1] < .72 * height) & (abs(angles) <= 35)
        estimates, count = [], 0
        for side in (mid[:, 0] < .43 * width, mid[:, 0] > .57 * width):
            indices = np.flatnonzero(mask & side)
            if len(indices) < 3:
                continue
            values = angles[indices]
            consensus = abs(values - np.median(values)) <= 6
            if sum(consensus) < max(3, .55 * len(values)):
                continue
            estimates.append(float(np.average(values[consensus], weights=length[indices][consensus])))
            count += int(sum(consensus))
        if len(estimates) == 2 and abs(estimates[0] - estimates[1]) <= 12:
            return float(np.mean(estimates)), count, True
        if len(estimates) == 1 and count >= 5:
            return estimates[0], count, False
        return None, count, False

    def update(self, image, frame):
        if frame < self.anchor:
            return None, "before_reference", 0
        gray = grayscale(image)
        vertical, count, bilateral = self.vertical_angle(gray)
        if frame == self.anchor:
            self.reference = gray
            self.reference_frame = frame
            self.vertical_origin = vertical if bilateral else None
            return 0.0, "reference", 0
        recent = self.reference is not None and frame - self.reference_frame <= 5
        step, inliers = rotation_step(self.reference, gray) if recent else (None, 0)
        if self.vertical_origin is None and bilateral and step is not None:
            self.vertical_origin = vertical - (self.angle + step)
        if vertical is not None and self.vertical_origin is not None:
            angle = vertical - self.vertical_origin
            if abs(angle) <= 28 and (bilateral or recent and abs(angle - self.angle) <= 7):
                if step is not None:
                    predicted = self.angle + step
                    angle = .7 * angle + .3 * predicted if abs(predicted - angle) < 8 else angle
                self.accept(gray, frame, angle)
                return angle, "scene_verticals" if bilateral else "scene_verticals_one_side", count
        if step is None:
            return None, "rotation_fit_rejected" if recent else "rotation_reference_lost", inliers
        if abs(self.angle + step) > 28:
            return None, "rotation_out_of_range", inliers
        self.accept(gray, frame, self.angle + step)
        return self.angle, "ground_flow", inliers

    def accept(self, gray, frame, angle):
        self.angle = angle
        self.reference = gray
        self.reference_frame = frame


@dataclass
class Pavement:
    mask: np.ndarray
    sections: tuple | None
    status: str


def connected_pavement(image, valid, near_center):
    """Segment the road-colored connected component near the bicycle."""
    height, width = image.shape[:2]
    yc, xc = round(.88 * height), round(near_center * width)
    dy, dx = round(.043 * height), round(.065 * width)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.int16)
    seed = np.s_[yc-dy:yc+dy+1, xc-dx:xc+dx+1]
    pixels = lab[seed][valid[seed] != 0]
    empty = np.zeros((height, width), np.uint8)
    if len(pixels) < .45 * (2 * dx + 1) * (2 * dy + 1):
        return empty, "road_seed_out_of_view"
    color = np.median(pixels, axis=0)
    error = np.abs(lab - color)
    # Maintain dark/light asphalt variation with a tighter chroma tolerance.
    raw = ((error[:, :, 0] <= 35) & (error[:, :, 1] <= 10)
           & (error[:, :, 2] <= 13) & (lab[:, :, 0] < 205) & (valid != 0))
    raw[:round(.48 * height)] = False
    binary = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    binary[valid == 0] = 0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    votes = np.bincount(labels[seed].ravel(), minlength=len(stats))
    votes[0] = 0
    component = votes.argmax()
    if votes[component] < .45 * (2 * dx + 1) * (2 * dy + 1):
        return empty, "road_seed_fragmented"
    if not .045 <= stats[component, cv2.CC_STAT_AREA] / (width * height) <= .68:
        return empty, "road_area_rejected"
    return (labels == component).astype(np.uint8), "road_component"


def section(mask, valid, anchor, sample_y):
    height, width = mask.shape
    y, left, right = anchor
    center = (left + right) / 2
    left_edges, right_edges = [], []
    for row in np.linspace(sample_y - .035, sample_y + .035, 7):
        yp = min(height - 1, round(row * height))
        line = mask[yp]
        changes = np.flatnonzero(np.diff(np.pad(line.astype(np.int8), (1, 1))))
        spans = [(a, b) for a, b in zip(changes[::2], changes[1::2]) if b - a >= .10 * width]
        if not spans:
            continue
        # Choose the component interval closest to the original direction at this depth.
        a, b = min(spans, key=lambda span: max(span[0] / width - center,
                                              center - span[1] / width, 0))
        margin = round(.015 * width)
        if not a / width - .06 <= center <= b / width + .06:
            continue
        if a >= margin and valid[yp, a-margin:a+1].all():
            left_edges.append(a / width)
        if b <= width - margin and valid[yp, b-1:b+margin].all():
            right_edges.append(b / width)
    left_seen = len(left_edges) >= 4 and np.ptp(left_edges) <= .13
    right_seen = len(right_edges) >= 4 and np.ptp(right_edges) <= .13
    if not (left_seen or right_seen):
        return None
    road_left = float(np.median(left_edges)) if left_seen else 0.0
    road_right = float(np.median(right_edges)) if right_seen else 1.0
    if road_right - road_left < .10:
        return None
    # Keep a narrow, forward-looking corridor and use the road as a bounded cue.
    half = min((right - left) / 2, (road_right - road_left) * .38)
    proposed = center
    if left_seen and right_seen and road_right - road_left <= .83:
        proposed += np.clip(.5 * ((road_left + road_right) / 2 - center), -.12, .12)
    new_center = np.clip(proposed, road_left + half, road_right - half)
    if abs(new_center - center) > .14 or half < .02:
        return None
    return y, new_center - half, new_center + half


def estimate_pavement(image, valid, far, near):
    near_center = (near[1] + near[2]) / 2
    mask, status = connected_pavement(image, valid, near_center)
    if status != "road_component":
        return Pavement(mask, None, status)
    # Sample away from the image bottom so both sides can be observed locally.
    far_section = section(mask, valid, far, max(.53, far[0]))
    near_section = section(mask, valid, near, min(.86, near[0]))
    if far_section is None or near_section is None:
        return Pavement(mask, None, "road_edges_unresolved")
    return Pavement(mask, (far_section, near_section), "road_edges_used")
