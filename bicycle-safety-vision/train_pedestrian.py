"""Train and test a motion-only model using the official JAAD video splits."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from check_video import predicts_path_entry
from evaluate_crossing import motion_samples, score_warnings, tracks_from_xml
from pedestrian_model import HORIZON, MotionModel, motion_features

JAAD_FPS = 30.0
JAAD_ROOT = "JAAD-JAAD_2.0/"


def read_split(archive, clips):
    dataset = []
    for clip in clips:
        samples, events, ends = tracks_from_xml(archive.read(f"{JAAD_ROOT}annotations/{clip}.xml"))
        motions = list(motion_samples(samples, JAAD_FPS))
        dataset.append((clip, motions, events, ends))
    return dataset


def labeled_samples(dataset):
    features, targets = [], []
    horizon_frames = HORIZON * JAAD_FPS
    for _, motions, events, ends in dataset:
        for frame, person, motion in motions:
            crosses = any(0 < onset - frame <= horizon_frames for onset in events[person])
            if crosses or frame + horizon_frames <= ends[person]:
                features.append(motion_features(*motion))
                targets.append(int(crosses))
    return np.asarray(features), np.asarray(targets)


def event_metrics(dataset, score, threshold):
    rows = []
    for clip, motions, events, ends in dataset:
        warnings = defaultdict(list)
        for frame, person, motion in motions:
            if score(*motion) >= threshold:
                warnings[person].append(frame)
        rows.extend(score_warnings(clip, warnings, events, ends, JAAD_FPS))
    counts = Counter(row[2] for row in rows)
    hits, misses, false_alarms = (counts[key] for key in ("hit", "miss", "false_alarm"))
    leads = [row[-1] for row in rows if row[2] == "hit"]
    return {
        "hits": hits, "misses": misses, "false_alarms": false_alarms,
        "event_f1": 2 * hits / max(1, 2 * hits + misses + false_alarms),
        "median_lead_seconds": median(leads) if leads else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("data/raw/jaad-2-annotations.zip"))
    parser.add_argument("--output", type=Path, default=Path("outputs/pedestrian-model"))
    args = parser.parse_args()
    with ZipFile(args.annotations) as archive:
        ids = {split: archive.read(f"{JAAD_ROOT}split_ids/default/{split}.txt").decode().split()
               for split in ("train", "val", "test")}
        all_ids = [clip for group in ids.values() for clip in group]
        if len(set(all_ids)) != len(all_ids):
            raise ValueError("JAAD splits contain repeated video IDs")
        datasets = {split: read_split(archive, clips) for split, clips in ids.items()}
    train_x, train_y = labeled_samples(datasets["train"])
    val_x, val_y = labeled_samples(datasets["val"])
    test_x, test_y = labeled_samples(datasets["test"])
    scale = StandardScaler().fit(train_x)
    model = LogisticRegression(max_iter=1000).fit(scale.transform(train_x), train_y)
    weights = model.coef_[0] / scale.scale_
    bias = float(model.intercept_[0] - weights @ scale.mean_)

    def probability(x, y, vx, vy):
        logit = np.clip(weights @ motion_features(x, y, vx, vy) + bias, -60, 60)
        return float(1 / (1 + np.exp(-logit)))

    # Select the threshold using video-level validation events only.
    val_probs = model.predict_proba(scale.transform(val_x))[:, 1]
    thresholds = sorted(set(np.quantile(val_probs, np.linspace(0.10, 0.995, 30))))
    threshold, validation = max(
        ((float(t), event_metrics(datasets["val"], probability, t)) for t in thresholds),
        key=lambda result: (result[1]["event_f1"], -result[1]["false_alarms"]),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "model.json"
    artifact = {
        "format": "pedestrian-motion-logistic-v1",
        "weights": weights.tolist(), "bias": bias, "threshold": threshold,
        "target": "JAAD crossing onset within 2 seconds",
    }
    path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    exported = MotionModel(path)
    for motion in [(0.4, 0.6, 0.03, 0.01), (0.70, 0.8, -0.2, 0.0)]:
        np.testing.assert_allclose(exported.probability(*motion), probability(*motion))
    report = {
        "video_counts": {split: len(clips) for split, clips in ids.items()},
        "sample_counts": {"train": len(train_y), "val": len(val_y), "test": len(test_y)},
        "positive_sample_counts": {
            "train": int(train_y.sum()), "val": int(val_y.sum()), "test": int(test_y.sum()),
        },
        "annotation_fps": JAAD_FPS,
        "threshold": threshold,
        "validation": validation,
        "test": event_metrics(datasets["test"], exported.probability, threshold),
        "test_baseline": event_metrics(datasets["test"], predicts_path_entry, 1),
        "test_average_precision": average_precision_score(
            test_y, model.predict_proba(scale.transform(test_x))[:, 1]),
    }
    (args.output / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
