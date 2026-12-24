"""Evaluate motion-only pedestrian warnings on JAAD."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import cv2
from check_video import predicts_path_entry

from pedestrian_model import HORIZON, MotionModel


def tracks_from_xml(annotation, negative_states=("not-crossing",)):
    root = ET.fromstring(annotation)
    samples = defaultdict(list)
    events = {}
    last_observed = {}
    resolution = root.find("meta/task/original_size")
    width = int(resolution.findtext("width"))
    height = int(resolution.findtext("height"))
    for track in root.findall("track[@label='pedestrian']"):
        previous_frame, previous_state = -2, None
        for box in track.findall("box"):
            if box.get("outside") == "1":
                continue
            attributes = {item.get("name"): item.text for item in box}
            state = attributes.get("cross")
            if state in negative_states:
                state = "not-crossing"
            elif state != "crossing":
                continue
            frame = int(box.get("frame"))
            person = attributes["id"]
            events.setdefault(person, [])
            if previous_frame + 1 == frame and previous_state == "not-crossing" and state == "crossing":
                events[person].append(frame)
            previous_frame, previous_state = frame, state
            last_observed[person] = frame
            if attributes.get("occlusion") == "full":
                continue
            left, top, right, bottom = (float(box.get(k)) for k in ("xtl", "ytl", "xbr", "ybr"))
            if bottom > top and right > left:
                samples[frame].append((person, (left + right) / (2 * width), bottom / height, state))
    return samples, events, last_observed


def motion_samples(samples, fps):
    stride = max(1, round(fps / 5))
    history = {}
    for frame in sorted(samples):
        if frame % stride:
            continue
        for person, x, y, state in samples[frame]:
            prior = history.get(person)
            history[person] = (frame, x, y)
            if prior is None or frame - prior[0] != stride or state == "crossing":
                continue
            vx = (x - prior[1]) * fps / stride
            vy = (y - prior[2]) * fps / stride
            yield frame, person, (x, y, vx, vy)


def score_warnings(clip, warnings, events, last_observed, fps):
    stride = max(1, round(fps / 5))
    rows = []
    for person, crossings in events.items():
        starts = []
        previous = -2 * stride
        for alarm in warnings[person]:
            if alarm - previous > stride:
                starts.append(alarm)
            previous = alarm
        # Mark warnings already active at the first crossing-labeled frame
        # as successful only when their onset is inside the warning horizon.
        available = set(starts)
        for event in crossings:
            candidates = [start for start in available if 0 < event - start <= HORIZON * fps]
            start = min(candidates) if candidates else None
            if start is not None:
                available.remove(start)
            rows.append((clip, person, "miss" if start is None else "hit",
                         event, start, None if start is None else (event - start) / fps))
        for start in sorted(available):
            if start + HORIZON * fps <= last_observed[person]:
                rows.append((clip, person, "false_alarm", None, start, None))
    return rows


def evaluate_clip(video, annotation, predict):
    samples, events, last_observed = tracks_from_xml(annotation)
    capture = cv2.VideoCapture(str(video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or fps <= 0:
            raise ValueError(f"Unreadable video: {video}")
        if last_observed and capture.get(cv2.CAP_PROP_FRAME_COUNT) <= max(last_observed.values()):
            raise ValueError(f"Video ends before its annotations: {video}")
    finally:
        capture.release()

    warnings = defaultdict(list)
    for frame, person, motion in motion_samples(samples, fps):
        if predict(*motion):
            warnings[person].append(frame)
    rows = score_warnings(video.stem, warnings, events, last_observed, fps)
    return rows, {"clip": video.stem, "annotated_people": len(events)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", type=Path, default=Path("data/raw/jaad-clips"))
    parser.add_argument("--annotations", type=Path, default=Path("data/raw/jaad-2-annotations.zip"))
    parser.add_argument("--output", type=Path, default=Path("outputs/jaad-motion-only"))
    parser.add_argument("--model", type=Path, help="Learned motion model JSON")
    args = parser.parse_args()
    predict = MotionModel(args.model).predicts_crossing if args.model else predicts_path_entry
    videos = sorted(args.clips.glob("video_*.mp4"))
    if not videos:
        parser.error("No JAAD MP4 clips found")
    rows, coverage = [], []
    with ZipFile(args.annotations) as archive:
        for video in videos:
            name = f"JAAD-JAAD_2.0/annotations/{video.stem}.xml"
            clip_rows, clip_coverage = evaluate_clip(video, archive.read(name), predict)
            rows.extend(clip_rows)
            coverage.append(clip_coverage)
            print(clip_coverage, flush=True)
    leads = [row[-1] for row in rows if row[2] == "hit"]
    summary = {
        "hits": len(leads),
        "misses": sum(row[2] == "miss" for row in rows),
        "false_alarms": sum(row[2] == "false_alarm" for row in rows),
        "median_lead_seconds": median(leads) if leads else None,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "events.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("clip", "person", "result", "event_frame", "warning_frame", "lead_s"))
        writer.writerows(rows)
    result = {
        "method": "learned_motion" if args.model else "motion",
        "horizon_seconds": HORIZON, "metrics": summary, "coverage": coverage,
    }
    (args.output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
