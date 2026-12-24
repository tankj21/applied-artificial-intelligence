"""Audit COCO person detections on the public AuRa front-camera samples."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import cv2
import numpy as np
import torch

PEDESTRIANS = {42, 43, 44, 45}
THRESHOLDS = (0.10, 0.25, 0.40, 0.55)


def match_predictions(predictions, truth, threshold, box_iou):
    selected = [box for box, confidence in predictions if confidence >= threshold]
    overlaps = box_iou(torch.tensor(selected).reshape(-1, 4),
                       torch.tensor(truth).reshape(-1, 4))
    remaining = set(range(len(truth)))
    hits = 0
    for row in overlaps.tolist():
        if remaining:
            index = max(remaining, key=row.__getitem__)
            if row[index] >= 0.5:
                hits += 1
                remaining.remove(index)
    return {"tp": hits, "fp": len(selected) - hits, "fn": len(remaining)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/raw/aura.zip"))
    parser.add_argument("--weights", type=Path, default=Path("yolo11n.pt"))
    parser.add_argument("--output", type=Path, default=Path("outputs/aura-audit/report.json"))
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error("Local COCO weights are required")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".venv").resolve()))
    from ultralytics import YOLO
    from ultralytics.utils.metrics import box_iou
    detector = YOLO(str(args.weights))
    if detector.names.get(0) != "person":
        parser.error("COCO weights must label class 0 as person")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    totals = {str(t): Counter() for t in THRESHOLDS}
    shape_total = Counter()
    rows = []
    with ZipFile(args.archive) as archive:
        for name in sorted(archive.namelist()):
            if "/dataset/bb/" not in name or "/front/annotations/" not in name or not name.endswith(".xml"):
                continue
            root = ET.fromstring(archive.read(name))
            image_name = name.replace("/annotations/", "/images/").replace(".xml", ".jpg")
            pixels = cv2.imdecode(np.frombuffer(archive.read(image_name), dtype=np.uint8),
                                 cv2.IMREAD_COLOR)
            truth = [[float(obj.findtext(f"bndbox/{coord}")) for coord in ("xmin", "ymin", "xmax", "ymax")]
                     for obj in root.findall("object") if int(obj.findtext("id")) in PEDESTRIANS]
            boxes = detector.predict(
                pixels, classes=[0], conf=min(THRESHOLDS), verbose=False,
                project=str(args.output.parent.resolve()), name="predict", exist_ok=True,
            )[0].boxes
            predictions = sorted(zip(boxes.xyxy.tolist(), boxes.conf.tolist()),
                                 key=lambda item: item[1], reverse=True)
            results = {str(t): match_predictions(predictions, truth, t, box_iou) for t in THRESHOLDS}
            for threshold, counts in results.items():
                totals[threshold].update(counts)
            shape_check = [(box, confidence) for box, confidence in predictions
                           if box[2] - box[0] <= 1.25 * (box[3] - box[1])]
            shape_result = match_predictions(shape_check, truth, min(THRESHOLDS), box_iou)
            shape_total.update(shape_result)
            rows.append({"image": image_name, "pedestrian_boxes": len(truth),
                         "thresholds": results, "shape_check": shape_result})
    if not rows:
        raise ValueError("No front-camera annotation/image pairs in archive")
    report = {"iou_threshold": 0.5, "totals": totals, "images": rows,
              "shape_check": {"confidence": min(THRESHOLDS), "max_width_height_ratio": 1.25,
                              "totals": shape_total}}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
