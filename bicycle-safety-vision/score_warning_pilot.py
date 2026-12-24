"""Compare trace files with JAAD boxes and manually identified cycling targets."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from detection_profile import DetectionProfile
from pedestrian_model import MotionModel
from run_warning_pilot import CLIPS, MODEL


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def overlap(a, b):
    intersection = (max(0, min(a[2], b[2]) - max(a[0], b[0]))
                    * max(0, min(a[3], b[3]) - max(a[1], b[1])))
    area = lambda box: (box[2] - box[0]) * (box[3] - box[1])
    return intersection / (area(a) + area(b) - intersection)


def annotations(clip):
    boxes, states = defaultdict(list), defaultdict(dict)
    with ZipFile("data/raw/jaad-2-annotations.zip") as archive:
        root = ET.fromstring(archive.read(f"JAAD-JAAD_2.0/annotations/video_{clip}.xml"))
    for track in root.findall("track"):
        if track.get("label") not in {"ped", "pedestrian"}:
            continue
        for node in track.findall("box"):
            if node.get("outside") == "1":
                continue
            frame = int(node.get("frame"))
            attrs = {attr.get("name"): attr.text for attr in node}
            person = attrs["id"]
            states[person][frame] = attrs.get("cross")
            if attrs.get("occlusion") != "full":
                box = tuple(float(node.get(k)) for k in ("xtl", "ytl", "xbr", "ybr"))
                boxes[frame].append((person, box, attrs.get("occlusion")))
    return boxes, states


def match(box, labels):
    best = max(labels, key=lambda row: overlap(box, row[1]), default=None)
    return best[0] if best and overlap(box, best[1]) >= 0.3 else None


def replay(trace, model):
    stride = max(1, round(trace["fps"] / 5))
    history, last_episode = {}, {}
    active, episodes = set(), []
    max_scores = {}
    for frame, data in enumerate(trace["frames"]):
        tracks = data["tracks"]
        if frame % stride == 0:
            current, active = {}, set()
            for left, _, right, bottom, person, *_ in tracks:
                x = (left + right) / (2 * trace["width"])
                y = bottom / trace["height"]
                current[person] = (x, y)
                if person in history:
                    px, py = history[person]
                    score = model.probability(x, y, (x-px)*trace["fps"]/stride,
                                              (y-py)*trace["fps"]/stride)
                    max_scores[person] = max(score, max_scores.get(person, 0))
                    if score >= model.threshold:
                        active.add(person)
            history = current
        for left, top, right, bottom, person, *_ in tracks:
            if person not in active:
                continue
            episode = last_episode.get(person)
            if episode is None or episode["end_frame_exclusive"] != frame:
                episode = {
                    "track_id": int(person), "start_frame": frame,
                    "start_box_xyxy": [left, top, right, bottom],
                }
                episodes.append(episode)
                last_episode[person] = episode
            episode["end_frame_exclusive"] = frame + 1
    return episodes, max_scores


def jaad_metrics(clip, trace, episodes, scores):
    labels, states = annotations(clip)
    detections, tracked, trials, identity, rejected = Counter(), Counter(), Counter(), defaultdict(Counter), Counter()
    shape = DetectionProfile(Path("profiles/wide-box-trial.json"))
    for frame, row in enumerate(trace["frames"]):
        track_matches = {match(b, labels[frame]) for b in row["tracks"]}
        kept = [b for b, reason in zip(row["raw"], row.get("rejected", [None]*len(row["raw"]))) if not reason]
        raw_matches = {match(b, labels[frame]) for b in kept}
        shape_matches = {match(b, labels[frame]) for b in kept
                         if not shape.rejection(b, trace["width"], trace["height"])}
        for person, box, occlusion in labels[frame]:
            groups = ["all", person]
            if box[3] - box[1] <= 0.06 * trace["height"]:
                groups.append("small")
            if occlusion == "part":
                groups.append("part")
            for group in groups:
                detections[group] += person in raw_matches
                tracked[group] += person in track_matches
                trials[group] += person in raw_matches and person not in shape_matches
        for box in row["tracks"]:
            person = match(box, labels[frame])
            if person:
                identity[box[4]][person] += 1
        rejected.update(reason for reason in row.get("rejected", []) if reason)
    warnings = []
    by_person = defaultdict(list)
    for episode in episodes:
        frame, track = episode["start_frame"], episode["track_id"]
        person = match(episode["start_box_xyxy"], labels[frame])
        if not person and identity[track]:
            person = identity[track].most_common(1)[0][0]
        if person:
            by_person[person].append(frame)
        warnings.append({"frame": frame, "track": track, "person": person})
    crossing_events = []
    matched_episodes = set()
    for person, history in states.items():
        for frame, state in sorted(history.items()):
            if state != "crossing" or history.get(frame - 1) != "not-crossing":
                continue
            candidates = [start for start in by_person[person]
                          if abs(start - frame) <= 2 * trace["fps"] and (person, start) not in matched_episodes]
            first = min(candidates, default=None)
            if first is not None:
                matched_episodes.add((person, first))
            crossing_events.append({
                "person": person, "onset": frame, "first_warning": first,
                "lead_seconds": (frame-first)/trace["fps"] if first is not None else None,
            })
    for warning in warnings:
        person, frame = warning["person"], warning["frame"]
        history = states.get(person, {})
        end = frame + int(2 * trace["fps"])
        warning["false"] = (person, frame) not in matched_episodes and all(
            history.get(index) == "not-crossing" for index in range(frame, end + 1)
        )
    crossing_max = {
        person: max((scores.get(track, 0) for track, votes in identity.items() if votes[person]), default=0)
        for person, history in states.items() if history.get(min(history)) == "crossing"
    }
    return dict(detected=dict(detections), tracked=dict(tracked),
                additional_losses_if_wide_gate_applied=dict(trials), rejected=dict(rejected),
                warning_labels=warnings, observable_crossing_starts=crossing_events,
                max_legacy_scores_crossing_at_start=crossing_max)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = MotionModel(Path(MODEL))
    result = {}
    for clip in CLIPS:
        result[clip] = {}
        for stage in ("baseline", "stage1", "stage2"):
            trace_path = args.directory / f"{clip}-{stage}-boxes.json"
            if not trace_path.exists():
                continue
            trace = load(trace_path)
            replayed, scores = replay(trace, model)
            log_path = args.directory / f"{clip}-{stage}-warnings.json"
            reference = {
                "market": Path("outputs/cycling-threshold-pilot/market-entry-candidate.json"),
                "wooded": Path("outputs/cycling-threshold-pilot/wooded-path.json"),
                "roadside": Path("outputs/cycling-threshold-pilot/roadside.json"),
            }
            if stage == "baseline":
                reference_path = reference.get(clip, Path(f"outputs/crosswalk-followup/warnings-{clip}.json"))
                assert replayed == load(reference_path)["warnings"], f"Baseline changed for {clip}"
            episodes = load(log_path)["warnings"] if log_path.exists() else replayed
            if stage != "stage2":
                assert episodes == replayed, f"Replay differs for {clip} {stage}"
            metrics = jaad_metrics(clip, trace, episodes, scores) if clip.isdigit() else {}
            rows = trace["frames"]
            reasons = Counter(reason for row in rows for reason in row.get("rejected", []) if reason)
            result[clip][stage] = {
                "fps": trace["fps"], "raw_box_instances": sum(len(r["raw"]) for r in rows),
                "rejected_box_instances": dict(reasons),
                "tracked_box_instances": sum(len(r["tracks"]) for r in rows),
                "episodes": episodes, **metrics,
            }
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)


if __name__ == "__main__":
    main()
