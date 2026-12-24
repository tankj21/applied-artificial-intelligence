"""Prepare the two target classes and fine-tune local YOLO weights."""
import argparse
from collections import Counter
import os
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import yaml


def prepare(archive_path, output):
    output = output.resolve()
    with ZipFile(archive_path) as archive:
        root = "yolo_annotated_japanese_roadsigns"
        for source, split in (("train", "train"), ("valid", "val")):
            prefix = f"{root}/{source}/"
            names = archive.read(prefix + "classes.txt").decode().splitlines()
            mapping = {names.index("Stop"): 0, names.index("Pedestrian_Crossing"): 1}
            counts = Counter()
            images = output / "images" / split
            labels = output / "labels" / split
            images.mkdir(parents=True, exist_ok=True)
            labels.mkdir(parents=True, exist_ok=True)
            for name in archive.namelist():
                if not name.startswith(prefix) or not name.endswith(".jpg"):
                    continue
                filename = PurePosixPath(name).name
                stem = Path(filename).stem
                rows = archive.read(name[:-4] + ".txt").decode().splitlines()
                selected = []
                for row in rows:
                    class_id, *box = row.split()
                    class_id = int(class_id)
                    if class_id in mapping:
                        selected.append(" ".join([str(mapping[class_id]), *box]))
                        counts[mapping[class_id]] += 1
                # Keep other signs as hard negatives at a deterministic 1-in-20 rate.
                if not selected and sum(stem.encode()) % 20:
                    continue
                (images / filename).write_bytes(archive.read(name))
                (labels / (stem + ".txt")).write_text("\n".join(selected), encoding="utf-8")
                counts["images"] += 1
            print(split, dict(counts), flush=True)
    dataset = output / "dataset.yaml"
    dataset.write_text(yaml.safe_dump({
        "path": str(output), "train": "images/train", "val": "images/val",
        "names": ["stop", "pedestrian_crossing"],
    }), encoding="utf-8")
    return dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/raw/japanese-signs.zip"))
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/japanese-signs"))
    parser.add_argument("--weights", type=Path, default=Path("yolo11n.pt"))
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".venv").resolve()))
    from ultralytics import YOLO
    import ultralytics.utils.checks as checks
    # Ultralytics checks for an optional plotting font even with plots disabled.
    checks.check_font = lambda *args, **kwargs: None
    dataset = prepare(args.archive, args.dataset)
    YOLO(str(args.weights.resolve())).train(
        data=str(dataset), epochs=args.epochs, imgsz=224, batch=8, workers=0,
        device="cpu", seed=42, project=str(Path("outputs").resolve()),
        name="japanese-signs", plots=False, fliplr=0.0,
    )


if __name__ == "__main__":
    main()
