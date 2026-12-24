"""Process a recording with pedestrian tracking and motion prediction."""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

from detection_profile import DetectionProfile
from image_corridor import Corridor
from pedestrian_model import MotionModel


ROOT = Path(__file__).resolve().parent


def open_writer(path, fps, width, height):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"Could not open MP4 writer: {path}")
    return writer


def make_demo(path):
    writer = open_writer(path, 20.0, 640, 360)
    try:
        for index in range(60):
            frame = np.full((360, 640, 3), (40, 46, 51), dtype=np.uint8)
            for left in range(80, 560, 60):
                cv2.rectangle(frame, (left, 195), (left + 36, 275), (220, 220, 220), -1)
            cv2.circle(frame, (85 + index * 7, 230), 14, (0, 185, 255), -1)
            cv2.putText(frame, "VIDEO PIPELINE TEST", (26, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            writer.write(frame)
    finally:
        writer.release()


def predicts_path_entry(x, y, vx, vy):
    """Test a one-second projection toward the middle of the image."""
    projected_x = x + vx
    return (
        0.35 <= projected_x <= 0.65
        and 0.40 <= y + vy <= 1.0
        and abs(projected_x - 0.5) < abs(x - 0.5)
        and abs(vx) >= 0.06
    )


def process(source, output, weights, predict=predicts_path_entry, warnings_json=None,
            detection_confidence=0.10, detection_profile=None, trace_json=None, corridor=None):
    if source.resolve() == output.resolve():
        raise ValueError("Input and output must be different files.")
    if warnings_json is not None:
        if not weights:
            raise ValueError("A warning log requires pedestrian tracking weights.")
        if warnings_json.resolve() in (source.resolve(), output.resolve(), weights.resolve()):
            raise ValueError("The warning log must use a separate file.")
    detector = None
    frame_trace = []
    detection_trace = {}
    if weights:
        if not weights.is_file():
            raise FileNotFoundError(weights)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".venv"))
        from ultralytics import YOLO

        detector = YOLO(str(weights))
        if detector.names.get(0) != "person":
            raise ValueError("Use COCO-compatible weights with person at class 0.")
        if detection_profile or trace_json:
            def filter_candidates(predictor):
                result = predictor.results[0]
                height, width = result.orig_shape
                raw = result.boxes.data.cpu().tolist()
                reasons = [
                    detection_profile.rejection(box, width, height) if detection_profile else None
                    for box in raw
                ]
                if detection_profile:
                    keep = [index for index, reason in enumerate(reasons) if reason is None]
                    predictor.results[0] = result[keep]
                if trace_json:
                    detection_trace.update(raw=raw, rejected=reasons)

            # The first track() call appends ByteTrack's callback after this filter.
            detector.add_callback("on_predict_postprocess_end", filter_candidates)

    capture = cv2.VideoCapture(str(source))
    writer = None
    frame_count = 0
    tracked_ids = set()
    track_history = {}
    earlier_history = {}
    warning_samples = 0
    active_warnings = {}
    warning_episodes = []
    last_episode = {}
    try:
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        fps = fps if fps > 0 else 30.0
        interval = max(1, round(fps / 5))
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if writer is None:
                height, width = frame.shape[:2]
                writer = open_writer(output, fps, width, height)
            if detector is not None:
                result = detector.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=[0],
                    conf=detection_confidence,
                    project=str(output.parent.resolve()),
                    name="tracking_run",
                    exist_ok=True,
                    save=False,
                    verbose=False,
                )[0]
                display = result.plot()
                boxes = result.boxes
                tracks = []
                if boxes.id is not None:
                    tracks = list(zip(boxes.id.int().tolist(), boxes.xyxy.tolist()))
                if trace_json:
                    frame_trace.append({
                        **detection_trace,
                        "tracks": boxes.data.cpu().tolist() if boxes.is_track else [],
                    })
                tracked_ids.update(person for person, _ in tracks)
                corridor_available = corridor is None or corridor.available(frame_count)
                if not corridor_available:
                    track_history.clear()
                    earlier_history.clear()
                    active_warnings.clear()
                if frame_count % interval == 0:
                    current = {}
                    active_warnings = {}
                    for person, (left, _, right, bottom) in tracks:
                        x, y = (left + right) / (2 * width), bottom / height
                        if not corridor_available:
                            continue
                        current[person] = (x, y)
                        if corridor is not None:
                            reason = corridor.warning(
                                (x, y), track_history.get(person), earlier_history.get(person), interval / fps,
                            )
                            if reason:
                                active_warnings[person] = reason
                        elif person in track_history:
                            px, py = track_history[person]
                            vx = (x - px) * fps / interval
                            vy = (y - py) * fps / interval
                            if predict(x, y, vx, vy):
                                active_warnings[person] = "CROSSING"
                    earlier_history, track_history = track_history, current
                    warning_samples += len(active_warnings)
                if corridor is not None:
                    if corridor_available:
                        vertices = np.array([(round(x * (width - 1)), round(y * (height - 1)))
                                             for x, y in corridor.vertices()], dtype=np.int32)
                        overlay = display.copy()
                        cv2.fillPoly(overlay, [vertices], (70, 170, 65))
                        cv2.addWeighted(overlay, 0.16, display, 0.84, 0, dst=display)
                        cv2.polylines(display, [vertices], True, (70, 220, 95), 2)
                    else:
                        cv2.putText(display, "PATH UNAVAILABLE", (8, max(16, height - 9)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 225, 255), 1)
                for person, box in tracks:
                    if person in active_warnings:
                        episode = last_episode.get(person)
                        if episode is None or episode["end_frame_exclusive"] != frame_count:
                            episode = {
                                "track_id": person,
                                "start_frame": frame_count,
                                "start_box_xyxy": box,
                            }
                            if corridor is not None:
                                episode["start_reason"] = active_warnings[person]
                            warning_episodes.append(episode)
                            last_episode[person] = episode
                        episode["end_frame_exclusive"] = frame_count + 1
                        left, top, right, bottom = map(int, box)
                        cv2.rectangle(display, (left, top), (right, bottom), (0, 0, 255), 2)
                        label = f"ID {person} {active_warnings[person]} @{episode['start_frame']/fps:.2f}s"
                        scale = 0.38 if width < 400 else 0.55
                        label_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
                        cv2.putText(display, label,
                                    (max(0, min(left, width-label_width-2)), max(14, top-6)),
                                    cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 255), 1, cv2.LINE_AA)
                frame = display
            cv2.putText(frame, f"t={frame_count/fps:.2f}s  f={frame_count}", (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.43 if width < 400 else 0.65,
                        (255, 255, 255), 1, cv2.LINE_AA)
            writer.write(frame)
            frame_count += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    if frame_count == 0:
        raise RuntimeError(f"No readable video frames: {source}")
    if warnings_json is not None:
        report = {
            "video": str(source), "fps": fps, "frame_count": frame_count,
            "prediction_interval_frames": interval, "detection_confidence": detection_confidence,
            "warnings": warning_episodes,
        }
        if corridor is not None:
            report["warning_mode"] = "image_corridor"
            report["corridor"] = {
                "far": corridor.far, "near": corridor.near, "usable_frames": corridor.usable,
                "horizon_seconds": corridor.horizon, "min_closing_speed": corridor.min_closing_speed,
            }
        warnings_json.parent.mkdir(parents=True, exist_ok=True)
        warnings_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if trace_json is not None:
        trace_json.parent.mkdir(parents=True, exist_ok=True)
        trace_json.write_text(json.dumps({
            "fps": fps, "width": width, "height": height,
            "confidence": detection_confidence, "frames": frame_trace,
        }), encoding="utf-8")
    print(f"{frame_count} frames written to {output}")
    if detector is not None:
        print(f"{len(tracked_ids)} distinct pedestrian track IDs")
        print(f"{warning_samples} positive pedestrian prediction samples")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="Generate a synthetic MP4")
    source.add_argument("--input", type=Path, help="Path to a recorded video")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "preview.mp4")
    parser.add_argument("--weights", type=Path, help="Local COCO-compatible YOLO weights")
    warning_method = parser.add_mutually_exclusive_group()
    warning_method.add_argument("--model", type=Path, help="Learned motion model JSON")
    warning_method.add_argument("--corridor", type=Path, help="Straight-ahead image-space corridor")
    parser.add_argument("--warnings-json", type=Path, help="Save displayed warning intervals")
    parser.add_argument("--detection-profile", type=Path, help="Optional camera detection gates")
    parser.add_argument("--trace-json", type=Path, help="Save raw, rejected and tracked boxes")
    parser.add_argument("--detection-confidence", type=float, default=0.10,
                        help="Minimum YOLO person detection confidence (default: 0.10)")
    args = parser.parse_args()
    if args.demo and args.weights:
        parser.error("--weights requires --input with real pedestrian footage")
    if args.model and not args.weights:
        parser.error("--model requires --weights")
    if args.corridor and not args.weights:
        parser.error("--corridor requires --weights")
    if args.warnings_json and not args.weights:
        parser.error("--warnings-json requires --weights")
    if (args.detection_profile or args.trace_json) and not args.weights:
        parser.error("--detection-profile and --trace-json require --weights")
    if not 0 < args.detection_confidence <= 1:
        parser.error("--detection-confidence must be greater than 0 and at most 1")
    paths = [args.input, args.output, args.weights, args.model, args.warnings_json,
             args.detection_profile, args.trace_json, args.corridor]
    resolved = [path.resolve() for path in paths if path is not None]
    if len(resolved) != len(set(resolved)):
        parser.error("Use separate input, configuration, model and output files")
    predict = MotionModel(args.model).predicts_crossing if args.model else predicts_path_entry
    input_path = args.input
    if args.demo:
        input_path = ROOT / "data" / "processed" / "demo_input.mp4"
        if input_path.resolve() == args.output.resolve():
            parser.error("--output must be different from the generated demo input")
        make_demo(input_path)
    process(input_path, args.output, args.weights, predict, args.warnings_json,
            args.detection_confidence,
            DetectionProfile(args.detection_profile) if args.detection_profile else None,
            args.trace_json, Corridor(args.corridor) if args.corridor else None)


if __name__ == "__main__":
    main()
