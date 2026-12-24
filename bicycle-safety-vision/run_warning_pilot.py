"""Reproduce the warning pilot on locally stored clips."""
import argparse
from pathlib import Path
import subprocess
import sys

CLIPS = {
    **{n: f"data/raw/jaad-clips/video_{n}.mp4" for n in ("0046", "0087", "0090", "0103")},
    "wooded": "data/raw/cycling/2026-07-19_left_evening_MOVI001_1728.mp4",
    "roadside": "data/raw/cycling/2026-07-21_left_evening_MOVI009_1408.mp4",
    "market": "outputs/cycling-threshold-pilot/market-entry-input.mp4",
}
MOUNTS = {
    **{n: "profiles/jaad-upper-right-mount.json" for n in ("0087", "0090", "0103")},
    "wooded": "profiles/wide-box-trial.json",
}
CORRIDORS = {
    n: f"profiles/{n}-corridor.json" for n in ("0046", "wooded", "roadside", "market")
}
MODEL = "outputs/pedestrian-model/model.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=("baseline", "stage1", "stage2"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--clips", choices=CLIPS, nargs="+", default=list(CLIPS))
    args = parser.parse_args()
    for name in dict.fromkeys(args.clips):
        if args.condition == "stage2" and name not in CORRIDORS:
            continue
        stem = args.output / f"{name}-{args.condition}"
        paths = [f"{stem}{suffix}" for suffix in (".mp4", "-warnings.json", "-boxes.json")]
        if any(Path(path).exists() for path in paths):
            parser.error(f"Output already exists for {stem}")
        command = [
            sys.executable, "check_video.py", "--input", CLIPS[name], "--weights", "yolo11n.pt",
            "--detection-confidence", "0.25", "--output", paths[0],
            "--warnings-json", paths[1], "--trace-json", paths[2],
        ]
        if args.condition == "stage2":
            command += ["--corridor", CORRIDORS[name]]
        else:
            command += ["--model", MODEL]
        if args.condition != "baseline" and name in MOUNTS:
            command += ["--detection-profile", MOUNTS[name]]
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
