"""Correct pre-labels in the browser: draw missing boxes, delete wrong ones. Runs only on this computer.

    python scripts/review_labels.py datasets/plates

Works on the folder written by ``scripts/extract_frames.py``. Every change is saved at once to ``labels/*.txt``;
frames confirmed with "Done, next" are listed in ``reviewed.txt``, so you can stop and continue at any time.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

PAGE = Path(__file__).with_name("review_labels.html")


class Dataset:
    def __init__(self, root: Path):
        self.root = root
        self.classes = (root / "classes.txt").read_text(encoding="utf-8").split()
        # Each camera in time order, so neighbouring frames show the same scene.
        self.names = sorted((p.stem for p in (root / "images").glob("*.jpg")),
                            key=lambda n: (re.findall(r"CH\d+", n), n))
        self.known = set(self.names)
        self.reviewed_file = root / "reviewed.txt"
        self.reviewed = set(self.reviewed_file.read_text(encoding="utf-8").split()) & self.known \
            if self.reviewed_file.is_file() else set()
        self.lock = threading.Lock()

    def boxes(self, name: str) -> list[list[float]]:
        path = self.root / "labels" / f"{name}.txt"
        lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
        return [[int(p[0]), *map(float, p[1:])] for p in (line.split() for line in lines) if len(p) == 5]

    def index(self) -> dict:
        return {"classes": self.classes, "frames": [
            {"name": n, "boxes": self.boxes(n), "reviewed": n in self.reviewed} for n in self.names]}

    def save(self, name: str, boxes: list, reviewed: bool) -> None:
        if name not in self.known:
            raise ValueError("unknown frame")
        lines = []
        for c, *xywh in boxes:
            if not 0 <= int(c) < len(self.classes) or len(xywh) != 4 or not all(0 <= float(v) <= 1 for v in xywh):
                raise ValueError("invalid box")
            lines.append(f"{int(c)} " + " ".join(f"{float(v):.6f}" for v in xywh) + "\n")
        with self.lock:
            self._write(self.root / "labels" / f"{name}.txt", "".join(lines))
            (self.reviewed.add if reviewed else self.reviewed.discard)(name)
            self._write(self.reviewed_file, "".join(f"{n}\n" for n in sorted(self.reviewed)))

    @staticmethod
    def _write(path: Path, text: str) -> None:
        """Replace the file in one step, so a crash never leaves half a label file."""
        tmp = path.with_suffix(".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)


def make_handler(data: Dataset) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def reply(self, status: int, body: bytes = b"", kind: str = "text/plain") -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def local(self) -> bool:
            """Refuse requests that another website makes through the user's browser."""
            port = self.server.server_address[1]
            hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            origin = self.headers.get("Origin")
            return self.headers.get("Host") in hosts and (origin is None or origin.removeprefix("http://") in hosts)

        def do_GET(self) -> None:
            if not self.local():
                return self.reply(403)
            if self.path == "/":
                return self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if self.path == "/index":
                return self.reply(200, json.dumps(data.index()).encode(), "application/json")
            name = unquote(self.path.removeprefix("/image/"))
            if self.path.startswith("/image/") and name in data.known:
                return self.reply(200, (data.root / "images" / f"{name}.jpg").read_bytes(), "image/jpeg")
            return self.reply(404)

        def do_POST(self) -> None:
            if not self.local() or self.path != "/save":
                return self.reply(403)
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                data.save(body["name"], body["boxes"], bool(body["reviewed"]))
            except (ValueError, KeyError, TypeError) as exc:
                return self.reply(400, str(exc).encode())
            return self.reply(200, b"ok")

    return Handler


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", type=Path, help="Folder with images/ and labels/")
    p.add_argument("--port", type=int, default=7880)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()
    if not (args.dataset / "images").is_dir():
        p.error(f"{args.dataset / 'images'} not found")
    data = Dataset(args.dataset)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(data))
    url = f"http://127.0.0.1:{args.port}/"
    print(f"{len(data.names)} frames, {len(data.reviewed)} reviewed. Open {url} (Ctrl+C stops)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()


if __name__ == "__main__":
    main()
