"""Replay three corridor variants against identical saved person tracks."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from road_geometry import RollEstimator, estimate_pavement

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from image_corridor import Corridor
from run_warning_pilot import CLIPS, CORRIDORS

REVIEWED = ROOT / "outputs/path-warning-pilot/reviewed"
MOVIES = ("market", "roadside", "wooded")
MODES = ("fixed", "roll", "road")
TITLES = ("A  Fixed", "B  Roll correction", "C  Roll + pavement")
WIDTH, HEIGHT = 480, 270
SHAPE = WIDTH, HEIGHT
SIZE = np.array(SHAPE)
SOURCE_OFFSETS = {"market": 220, "roadside": 0, "wooded": 0}
TARGETS = {"market": {193, 203}, "roadside": {6}, "wooded": set()}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")


class OffsetRule(Corridor):
    """Use the existing rule with offsets measured in each frame's corridor."""

    def lateral_offsets(self, offsets):
        return offsets


@dataclass
class View:
    status: str
    sections: tuple | None = None
    to_level: np.ndarray | None = None
    road_mask: np.ndarray | None = None

    def offsets(self, foot):
        x, y = foot
        if self.to_level is not None:
            x, y = (self.to_level @ [x * WIDTH, y * HEIGHT, 1]) / SIZE
        far, near = self.sections
        fraction = (y - far[0]) / (near[0] - far[0])
        if not 0 <= fraction <= 1:
            return None
        left = far[1] + fraction * (near[1] - far[1])
        right = far[2] + fraction * (near[2] - far[2])
        return left - x, x - right

    def polygon(self):
        far, near = self.sections
        vertices = np.array([(far[1], far[0]), (far[2], far[0]),
                             (near[2], near[0]), (near[1], near[0])]) * SIZE
        if self.to_level is not None:
            inverse = cv2.invertAffineTransform(self.to_level)
            vertices = vertices @ inverse[:, :2].T + inverse[:, 2]
        return vertices


class WarningReplay:
    def __init__(self, profile, stride, fps):
        self.rule = OffsetRule(profile)
        self.stride = stride
        self.seconds = stride / fps
        self.earlier, self.previous, self.active = {}, {}, {}
        self.episodes, self.last_by_track = [], {}

    def update(self, view, tracks, feet, frame):
        if view.sections is None:
            self.earlier, self.previous, self.active = {}, {}, {}
            return {}, {}
        offsets = {pid: view.offsets(foot) for pid, foot in feet.items()}
        if frame % self.stride == 0:
            self.active = {}
            for pid, point in offsets.items():
                reason = self.rule.warning(point, self.previous.get(pid), self.earlier.get(pid), self.seconds)
                if reason:
                    self.active[pid] = reason
            self.earlier, self.previous = self.previous, offsets
        visible = {pid: reason for pid, reason in self.active.items() if pid in tracks}
        for pid, reason in visible.items():
            event = self.last_by_track.get(pid)
            if event is None or event["end_frame_exclusive"] != frame:
                event = {"track_id": pid, "start_frame": frame, "start_box_xyxy": tracks[pid],
                         "start_reason": reason}
                self.episodes.append(event)
                self.last_by_track[pid] = event
            event["end_frame_exclusive"] = frame + 1
        return visible, offsets


def draw_panel(image, title, view, tracks, feet, visible, target, scale, frame_note, rotation_note):
    panel = image.copy()
    if view.road_mask is not None:
        road = cv2.warpAffine(view.road_mask, cv2.invertAffineTransform(view.to_level), SHAPE,
                              flags=cv2.INTER_NEAREST) != 0
        panel[road] = (.72 * panel[road] + .28 * np.array([230, 170, 35])).astype(np.uint8)
    if view.sections is not None:
        polygon = np.round(view.polygon()).astype(np.int32)
        cv2.polylines(panel, [polygon], True, (75, 245, 110), 2, cv2.LINE_AA)
    for pid, foot in feet.items():
        x, y = np.round(foot * SIZE).astype(int)
        red, yellow = (30, 65, 255), (35, 240, 255)
        color = red if pid in visible else yellow if pid in target else (230, 230, 230)
        cv2.circle(panel, (x, y), 4 if pid in target or pid in visible else 2, color, -1)
        if pid in visible:
            x1, y1, x2, y2 = np.round(np.array(tracks[pid]) * np.tile(scale, 2)).astype(int)
            cv2.rectangle(panel, (x1, y1), (x2, y2), red, 2)
        if pid in target or pid in visible:
            label = f"ID {pid} {visible.get(pid, '')}".strip()
            origin = (max(0, min(x+5, WIDTH-145)), max(14, y-10))
            cv2.putText(panel, label, origin, 0, .43, (18, 18, 18), 3, cv2.LINE_AA)
            cv2.putText(panel, label, origin, 0, .43, color, 1, cv2.LINE_AA)
    panel = cv2.copyMakeBorder(panel, 77, 0, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 35))
    rows = [(18, title), (36, frame_note), (54, f"{view.status} | {rotation_note}"),
            (70, "Green: corridor   Blue: pavement   Red: warning")]
    for y, message in rows:
        cv2.putText(panel, message, (8, y), 0, .47, (240, 240, 245), 1, cv2.LINE_AA)
    return panel


def measure(movie, frames, replays):
    rows = []
    for mode in MODES:
        episodes = replays[mode].episodes
        row = {"clip": movie, "condition": mode, "total_warning_episodes": len(episodes),
               "available_frames": sum(r[f"{mode}_available"] for r in frames),
               "available_while_fixed_paused": sum(r[f"{mode}_available"] and not r["fixed_available"]
                                                   for r in frames),
               "road_changed_roll_polygon_frames": (sum(r["road_adjusted"] for r in frames)
                                                     if mode == "road" else ""),
               "evaluated_target_frames_in_scoring_window": "", "scoring_target_sample_frames": "",
               "pre_entry_warning_misses": "", "first_target_source_frame": "",
               "seconds_from_earliest_onset": "", "seconds_from_latest_onset": "",
               "parallel_walker_episodes": "", "yellow_pedestrian_episodes": "",
               "other_episode_count_needs_review": "", "nonhuman_verified_episodes": "unverified",
               "stop_short_episodes": "unverified"}
        if movie == "market":
            target = [e for e in episodes if e["track_id"] in TARGETS[movie]]
            first = min((e["start_frame"] + 220 for e in target), default=None)
            row["pre_entry_warning_misses"] = int(first is None or first >= 284)
            row["first_target_source_frame"] = first
            if first is not None:
                row["seconds_from_earliest_onset"] = round((first - 284) / frames[0]["fps"], 3)
                row["seconds_from_latest_onset"] = round((first - 302) / frames[0]["fps"], 3)
            scoring = [r for r in frames if 234 <= r["source_frame"] < 284 and r["is_sample"]]
            row["yellow_pedestrian_episodes"] = sum(e["track_id"] == 221 for e in episodes)
            row["other_episode_count_needs_review"] = sum(
                e["track_id"] not in TARGETS[movie] | {221} for e in episodes)
            row["nonhuman_verified_episodes"] = "unverified_for_new_warnings"
        elif movie == "roadside":
            scoring = [r for r in frames if 26 <= r["excerpt_frame"] <= 34 and r["is_sample"]]
            row["parallel_walker_episodes"] = sum(
                e["track_id"] == 6 and e["start_frame"] <= 34 and e["end_frame_exclusive"] > 26
                for e in episodes)
        else:
            scoring = []
            nonhuman_covered = any(r[f"{mode}_available"] for r in frames
                                   if 54 <= r["excerpt_frame"] < 58)
            row["nonhuman_verified_episodes"] = (
                "unverified" if not nonhuman_covered else 0 if not episodes else "requires_review")
        if scoring:
            row["scoring_target_sample_frames"] = len(scoring)
            row["evaluated_target_frames_in_scoring_window"] = sum(
                r[f"{mode}_target_grounded"] for r in scoring)
        rows.append(row)
    return rows


def trial(movie, out):
    profile_path = ROOT / CORRIDORS[movie]
    profile = Corridor(profile_path)
    sections = profile.far, profile.near
    pose = RollEstimator(profile.usable[0][0])
    trace = read_json(REVIEWED / f"{movie}-stage2-boxes.json")
    baseline = read_json(REVIEWED / f"{movie}-stage2-warnings.json")
    fps = trace["fps"]
    dims = np.array([trace["width"], trace["height"]])
    stride = max(1, round(fps / 5))
    if stride != baseline["prediction_interval_frames"]:
        raise ValueError(f"{movie}: prediction interval has changed")
    replays = {mode: WarningReplay(profile_path, stride, fps) for mode in MODES}
    capture = cv2.VideoCapture(str(ROOT / CLIPS[movie]))
    if not capture.isOpened() or abs(capture.get(cv2.CAP_PROP_FPS) - fps) > .01:
        capture.release()
        raise ValueError(f"{movie}: cannot match source and trace frame rates")
    raw_video = out / f"{movie}-preview.mp4"
    video = out / f"{movie}-comparison.mp4"
    writer = cv2.VideoWriter(str(raw_video), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (3 * WIDTH, HEIGHT + 78))
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not encode {raw_video}")
    frames, exact_geometry = [], []
    try:
        for frame, data in enumerate(trace["frames"]):
            ok, raw = capture.read()
            if not ok or tuple(raw.shape[1::-1]) != tuple(dims):
                raise ValueError(f"{movie}: video and trace disagree at frame {frame}")
            image = cv2.resize(raw, SHAPE, interpolation=cv2.INTER_LINEAR)
            angle, state, inliers = pose.update(image, frame)
            fixed = View("fixed available", sections) if profile.available(frame) else View("fixed paused")
            roll = road = View(state)
            if angle is not None:
                matrix = cv2.getRotationMatrix2D((WIDTH / 2, HEIGHT / 2), angle, 1)
                roll = View(state, sections, matrix)
                level = cv2.warpAffine(image, matrix, SHAPE)
                valid = cv2.warpAffine(np.ones((HEIGHT, WIDTH), np.uint8), matrix, SHAPE,
                                       flags=cv2.INTER_NEAREST)
                pavement = estimate_pavement(level, valid, *sections)
                road = View(pavement.status, pavement.sections, matrix, pavement.mask)
            tracks = {int(pid): [left, top, right, bottom]
                      for left, top, right, bottom, pid, *_ in data["tracks"]}
            feet = {pid: np.array([(box[0] + box[2]) / 2, box[3]]) / dims for pid, box in tracks.items()}
            source = frame + SOURCE_OFFSETS[movie]
            sample = frame % stride == 0
            note = f"Source {source} ({source/fps:.2f}s) | Cut {frame} ({frame/fps:.2f}s)"
            note += " | sample" if sample else ""
            row = {"source_frame": source, "excerpt_frame": frame, "source_seconds": round(source/fps, 5),
                   "excerpt_seconds": round(frame/fps, 5), "fps": fps, "is_sample": sample,
                   "raw_detections": len(data["raw"]), "track_ids": " ".join(map(str, tracks)),
                   "roll_deg_relative": round(angle, 4) if angle is not None else None, "roll_support": inliers,
                   "road_adjusted": road.sections is not None
                   and not np.allclose(road.sections, sections, rtol=0, atol=.001)}
            panels, geometry = [], {}
            for title, mode, view in zip(TITLES, MODES, (fixed, roll, road)):
                visible, offsets = replays[mode].update(view, tracks, feet, frame)
                row[f"{mode}_available"] = view.sections is not None
                row[f"{mode}_status"] = view.status
                row[f"{mode}_target_grounded"] = any(offsets.get(pid) is not None for pid in TARGETS[movie])
                row[f"{mode}_warnings"] = " ".join(f"{pid}:{reason}" for pid, reason in visible.items())
                geometry[mode] = {"polygon_px_480x270": view.polygon().round(3).tolist() if view.sections else None,
                                  "foot_offsets": {pid: [float(v) for v in o] if o is not None else None
                                                   for pid, o in offsets.items()}}
                rotation_note = f"roll {angle:+.1f} deg" if mode != "fixed" and angle is not None else ""
                panels.append(draw_panel(image, title, view, tracks, feet, visible, TARGETS[movie],
                                         SIZE / dims, note, rotation_note))
            frames.append(row)
            exact_geometry.append({"source_frame": source, "excerpt_frame": frame, **geometry})
            writer.write(cv2.copyMakeBorder(np.hstack(panels), 0, 1, 0, 0, cv2.BORDER_CONSTANT))
        if capture.read()[0]:
            raise ValueError(f"{movie}: saved trace ended before the video")
    finally:
        writer.release()
        capture.release()
    if replays["fixed"].episodes != baseline["warnings"]:
        raise ValueError(f"{movie}: fixed condition failed to reproduce the historical Stage 2 warnings")
    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-n", "-i", str(raw_video), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)], check=True)
    raw_video.unlink()
    save_csv(out / f"{movie}-frames.csv", frames)
    save_json(out / f"{movie}-geometry.json", exact_geometry)
    save_json(out / f"{movie}-warnings.json", {mode: replay.episodes for mode, replay in replays.items()})
    return measure(movie, frames, replays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--clips", nargs="+", choices=MOVIES, default=MOVIES)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(5)
    results = []
    for movie in dict.fromkeys(args.clips):
        results.extend(trial(movie, args.output))
        print(f"{movie}: saved comparison and reproduced fixed-band warning episodes", flush=True)
    save_csv(args.output / "results.csv", results)


if __name__ == "__main__":
    main()
