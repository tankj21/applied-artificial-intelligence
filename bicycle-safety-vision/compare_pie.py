"""Compare the current motion model with one trained on JAAD and PIE."""
import argparse
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from evaluate_crossing import motion_samples, tracks_from_xml
from pedestrian_model import MotionModel
from train_pedestrian import JAAD_FPS, JAAD_ROOT, event_metrics, labeled_samples, read_split

PIE_SPLITS = {
    "train": {"set01", "set02", "set06"},
    "val": {"set04", "set05"},
    "test": {"set03"},
}


def read_pie(path):
    datasets = {split: [] for split in PIE_SPLITS}
    with ZipFile(path) as package:
        with ZipFile(BytesIO(package.read("PIE-master/annotations/annotations.zip"))) as archive:
            for name in sorted(archive.namelist()):
                parts = PurePosixPath(name).parts
                if len(parts) != 3 or parts[0] != "annotations" or not name.endswith("_annt.xml"):
                    continue
                _, group, filename = parts
                split = next(split for split, groups in PIE_SPLITS.items() if group in groups)
                samples, events, ends = tracks_from_xml(
                    archive.read(name), ("not-crossing", "crossing-irrelevant"))
                motions = list(motion_samples(samples, JAAD_FPS))
                datasets[split].append((f"{group}/{filename}", motions, events, ends))
    if sum(map(len, datasets.values())) != 53:
        raise ValueError("Expected all 53 PIE annotation files")
    return datasets


def choose_threshold(dataset, model, features):
    probabilities = 1 / (1 + np.exp(-np.clip(features @ model.weights + model.bias, -60, 60)))
    thresholds = np.unique(np.quantile(probabilities, np.linspace(0.1, 0.995, 30)))
    return max(
        ((float(t), event_metrics(dataset, model.probability, t)) for t in thresholds),
        key=lambda result: (result[1]["event_f1"], -result[1]["false_alarms"]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pie", type=Path, default=Path("data/raw/pie.zip"))
    parser.add_argument("--jaad", type=Path, default=Path("data/raw/jaad-2-annotations.zip"))
    parser.add_argument("--model", type=Path, default=Path("outputs/pedestrian-model/model.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/pie-comparison"))
    args = parser.parse_args()
    path = args.output / "model.json"
    if path.resolve() == args.model.resolve():
        parser.error("Choose a separate output folder for the comparison model")
    pie = read_pie(args.pie)
    with ZipFile(args.jaad) as archive:
        jaad = {split: read_split(archive, archive.read(
            f"{JAAD_ROOT}split_ids/default/{split}.txt").decode().split())
                for split in ("train", "test")}
    original = MotionModel(args.model)
    train_x, train_y = labeled_samples(jaad["train"] + pie["train"])
    val_x, val_y = labeled_samples(pie["val"])
    scale = StandardScaler().fit(train_x)
    fitted = LogisticRegression(max_iter=1000).fit(scale.transform(train_x), train_y)
    weights = fitted.coef_[0] / scale.scale_
    bias = float(fitted.intercept_[0] - weights @ scale.mean_)

    args.output.mkdir(parents=True, exist_ok=True)
    artifact = {
        "format": "pedestrian-motion-logistic-v1", "weights": weights.tolist(),
        "bias": bias, "threshold": 0.5, "target": "Vehicle path crossing onset within 2 seconds",
    }
    path.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    combined = MotionModel(path)
    combined.threshold, combined_val = choose_threshold(pie["val"], combined, val_x)
    original_threshold, original_val = choose_threshold(pie["val"], original, val_x)
    artifact["threshold"] = combined.threshold
    path.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    combined = MotionModel(path)
    methods = {
        "current_fixed": (original, original.threshold),
        "current_pie_threshold": (original, original_threshold),
        "jaad_pie_combined": (combined, combined.threshold),
    }
    report = {
        "pie_video_counts": {split: len(items) for split, items in pie.items()},
        "jaad_train_videos": len(jaad["train"]),
        "training_samples": len(train_y),
        "pie_validation_samples": len(val_y),
        "pie_validation": {"current_pie_threshold": original_val, "jaad_pie_combined": combined_val},
        "thresholds": {name: threshold for name, (_, threshold) in methods.items()},
        "pie_test": {name: event_metrics(pie["test"], model.probability, threshold)
                     for name, (model, threshold) in methods.items()},
        "jaad_test": {name: event_metrics(jaad["test"], model.probability, threshold)
                      for name, (model, threshold) in methods.items()},
    }
    rendered = json.dumps(report, indent=2) + "\n"
    (args.output / "report.json").write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
