"""Extract short MP4 windows from the stored members of the public Zenodo ZIP."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import struct
import subprocess
from threading import Thread
from zipfile import ZIP_STORED, ZipFile

import requests

from fetch_jaad import RemoteArchive

URL = "https://zenodo.org/records/18662652/files/natural_cycling_workload.zip?download=1"


def member_location(name):
    with requests.Session() as session:
        remote = RemoteArchive(session, URL)
        with ZipFile(remote) as archive:
            entry = archive.getinfo(f"to_publish/raw/video/{name}.mp4")
            if entry.compress_type != ZIP_STORED or entry.flag_bits & 1:
                raise ValueError("Video must be stored uncompressed and unencrypted")
            remote.seek(entry.header_offset)
            header = remote.read(30)
            if header[:4] != b"PK\x03\x04":
                raise ValueError("Invalid member header")
            name_length, extra_length = struct.unpack_from("<HH", header, 26)
            return entry.header_offset + 30 + name_length + extra_length, entry.file_size, remote.size


def extract(name, starts, duration, output, native_resolution=False):
    offset, size, archive_size = member_location(name)
    output.mkdir(parents=True, exist_ok=True)

    class VideoHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            match = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", "bytes=0-"))
            if self.path != "/video.mp4" or not match:
                self.send_error(404)
                return
            start = int(match[1])
            end = min(size - 1, int(match[2])) if match[2] else size - 1
            if start > end:
                self.send_error(416)
                return
            self.send_response(206)
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Type", "video/mp4")
            self.end_headers()
            try:
                with requests.Session() as session:
                    while start <= end:
                        stop = min(end, start + 1024 * 1024 - 1)
                        requested = f"{offset + start}-{offset + stop}/{archive_size}"
                        with session.get(URL, headers={"Range": "bytes=" + requested.split("/")[0]},
                                         stream=True, timeout=25) as response:
                            if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {requested}":
                                raise OSError(f"Unexpected ZIP range response: {response.status_code}")
                            for block in response.iter_content(64 * 1024):
                                self.wfile.write(block)
                        start = stop + 1
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), VideoHandler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/video.mp4"
            for start in starts:
                destination = output / f"{name}-{start:04d}s.mp4"
                partial = destination.with_suffix(".part.mp4")
                scaling = [] if native_resolution else ["-vf", "scale=960:-2"]
                subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", str(start),
                                "-i", url, "-t", str(duration), "-an", *scaling,
                                "-c:v", "libx264", "-preset", "fast", str(partial)],
                               check=True, timeout=150)
                partial.replace(destination)
                print(destination, flush=True)
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording")
    parser.add_argument("starts", type=int, nargs="+")
    parser.add_argument("--duration", type=int, default=12)
    parser.add_argument("--output", type=Path, default=Path("data/raw/natural-cycling"))
    parser.add_argument("--native-resolution", action="store_true", help="Preserve source dimensions")
    args = parser.parse_args()
    if not re.fullmatch(r"\d{2}_\d{2}_[A-D]_anonymized_cut", args.recording):
        parser.error("Expected a published recording name without .mp4")
    if any(start < 0 for start in args.starts) or args.duration <= 0:
        parser.error("Window times must be nonnegative and duration positive")
    extract(args.recording, args.starts, args.duration, args.output, args.native_resolution)
