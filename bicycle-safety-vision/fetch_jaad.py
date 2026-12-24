"""Fetch selected clips from the official JAAD ZIP using HTTP byte ranges."""
import argparse
from io import SEEK_END, SEEK_CUR
from pathlib import Path
from zipfile import ZipFile

import requests

URL = "https://data.nvision2.eecs.yorku.ca/JAAD_dataset/data/JAAD_clips.zip"


class RemoteArchive:
    def __init__(self, session, url=URL):
        self.session = session
        self.url = url
        with session.get(url, headers={"Range": "bytes=-1"}, timeout=20, stream=True) as response:
            if response.status_code != 206:
                raise OSError(f"Server did not support range requests: HTTP {response.status_code}")
            self.size = int(response.headers["Content-Range"].rsplit("/", 1)[1])
        self.position = 0

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        origin = {0: 0, SEEK_CUR: self.position, SEEK_END: self.size}[whence]
        self.position = origin + offset
        return self.position

    def read(self, count=-1):
        end = self.size if count < 0 else min(self.size, self.position + count)
        if end <= self.position:
            return b""
        with self.session.get(self.url, headers={"Range": f"bytes={self.position}-{end - 1}"},
                              timeout=45, stream=True) as response:
            expected = f"bytes {self.position}-{end - 1}/{self.size}"
            if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                raise OSError(f"Server did not return range {expected}")
            data = response.content
        if len(data) != end - self.position:
            raise OSError("Incomplete range")
        self.position = end
        return data


def fetch(clips, output):
    output.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session, ZipFile(RemoteArchive(session)) as archive:
        entries = {Path(name).stem: name for name in archive.namelist()
                   if name.endswith(".mp4")}
        for clip in clips:
            dest = output / (clip + ".mp4")
            if dest.exists() and dest.stat().st_size == archive.getinfo(entries[clip]).file_size:
                continue
            partial = dest.with_suffix(".part")
            # Request the member in one range, then let ZipFile verify its CRC.
            with archive.open(entries[clip]) as source:
                data = source.read()
            partial.write_bytes(data)
            partial.replace(dest)
            print(dest, len(data), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", nargs="+")
    parser.add_argument("--output", type=Path, default=Path("data/raw/jaad-clips"))
    args = parser.parse_args()
    fetch(args.clips, args.output)
