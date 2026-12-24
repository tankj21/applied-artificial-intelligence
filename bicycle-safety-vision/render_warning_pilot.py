"""Render synchronized original and condition panels from the pilot traces."""
import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from check_video import open_writer
from image_corridor import Corridor
from run_warning_pilot import CLIPS, CORRIDORS
from score_warning_pilot import load

TILE_WIDTH, TILE_HEIGHT = 640, 362
HEADER = 45
CONDITIONS = ("baseline", "stage1", "stage2")
TITLES = ("CURRENT", "STAGE 1: DETECTION FILTER", "STAGES 1 + 2: PATH WARNING")


def caption(image, title, subtitle):
    cv2.putText(image, title, (9, 18), cv2.FONT_HERSHEY_SIMPLEX, .56, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(image, subtitle, (9, 37), cv2.FONT_HERSHEY_SIMPLEX, .46, (220, 220, 220), 1, cv2.LINE_AA)


def new_panel(frame):
    panel = np.zeros((TILE_HEIGHT + HEADER, TILE_WIDTH, 3), dtype=np.uint8)
    panel[HEADER:] = cv2.resize(frame, (TILE_WIDTH, TILE_HEIGHT))
    return panel


def render(clip, directory, metrics):
    path = directory / f"{clip}-comparison.mp4"
    if path.exists():
        raise FileExistsError(path)
    data = {}
    for condition in CONDITIONS:
        if condition not in metrics:
            continue
        trace = load(directory / f"{clip}-{condition}-boxes.json")
        warnings = defaultdict(dict)
        for episode in metrics[condition]["episodes"]:
            for frame in range(episode["start_frame"], episode["end_frame_exclusive"]):
                warnings[frame][episode["track_id"]] = episode
        data[condition] = trace, warnings

    original = cv2.VideoCapture(CLIPS[clip])
    fps = data["baseline"][0]["fps"]
    count = len(data["baseline"][0]["frames"])
    corridor = Corridor(Path(CORRIDORS[clip])) if "stage2" in data else None
    writer = None
    try:
        writer = open_writer(path, fps, TILE_WIDTH * 2, (TILE_HEIGHT + HEADER) * 2)
        for frame in range(count):
            ok, pixels = original.read()
            if not ok:
                raise RuntimeError(f"{clip}: video ended at frame {frame} of {count}")
            panels = [new_panel(pixels)]
            detail = f"f={frame}   t={frame/fps:.2f}s"
            if clip == "market":
                detail += f"   source frame={frame+220}"
            caption(panels[0], f"ORIGINAL  |  {clip.upper()}", detail)
            for condition, title in zip(CONDITIONS, TITLES):
                if condition not in data:
                    panel = np.zeros_like(panels[0])
                    caption(panel, title, "No corridor evaluation for this JAAD clip")
                    panels.append(panel)
                    continue
                panel = new_panel(pixels)
                trace, warnings = data[condition]
                sx, sy = TILE_WIDTH / trace["width"], TILE_HEIGHT / trace["height"]
                status = detail
                picture = panel[HEADER:]
                if condition == "stage2":
                    if corridor.available(frame):
                        polygon = np.array([(round(x*(TILE_WIDTH-1)), round(y*(TILE_HEIGHT-1)))
                                            for x, y in corridor.vertices()], dtype=np.int32)
                        overlay = picture.copy()
                        cv2.fillPoly(overlay, [polygon], (65, 170, 65))
                        cv2.addWeighted(overlay, .18, picture, .82, 0, dst=picture)
                        cv2.polylines(picture, [polygon], True, (55, 225, 100), 2)
                    else:
                        status += "   PATH UNAVAILABLE"
                active = warnings[frame]
                if active:
                    status += "   WARNING " + ", ".join(
                        f"ID {person} @{episode['start_frame']/fps:.2f}s"
                        for person, episode in active.items())
                caption(panel, title, status)
                for x1, y1, x2, y2, person, *_ in trace["frames"][frame]["tracks"]:
                    color = (20, 30, 255) if person in active else (255, 215, 40)
                    left, top = round(x1*sx), round(y1*sy)
                    right, bottom = round(x2*sx), round(y2*sy)
                    cv2.rectangle(picture, (left, top), (right, bottom), color, 2)
                    cv2.putText(picture, str(int(person)), (left, max(13, top-4)),
                                cv2.FONT_HERSHEY_SIMPLEX, .47, color, 1, cv2.LINE_AA)
                panels.append(panel)
            writer.write(np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])]))
        if original.read()[0]:
            raise RuntimeError(f"{clip}: video has more frames than trace")
    finally:
        original.release()
        if writer is not None:
            writer.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("metrics", type=Path)
    args = parser.parse_args()
    metrics = load(args.metrics)
    for clip, conditions in metrics.items():
        render(clip, args.directory, conditions)


if __name__ == "__main__":
    main()
