import http.client
import json
import random
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import extract_frames
import review_labels

from dashcam_anonymizer.detectors import FACE, PLATE, Detections


def dets(*rows):
    return Detections(np.array([r[:4] for r in rows], np.float32).reshape(-1, 4),
                      np.array([r[4] for r in rows], np.float32), np.array([r[5] for r in rows], np.int32))


def test_sampled_frames_cover_the_whole_video():
    idx = extract_frames.sample_indices(800, 8, random.Random(1))
    assert [i // 100 for i in idx] == list(range(8))
    assert extract_frames.sample_indices(3, 8, random.Random(1)) == [0, 1, 2]
    assert extract_frames.sample_indices(0, 8, random.Random(1)) == []


def test_merge_keeps_best_of_duplicates_and_all_distinct_boxes():
    a = dets((10, 10, 50, 20, 0.4, PLATE), (100, 10, 140, 20, 0.3, PLATE))
    b = dets((11, 10, 51, 21, 0.9, PLATE), (10, 10, 25, 20, 0.2, PLATE), (10, 10, 50, 20, 0.5, FACE))
    out = extract_frames.merge([a, b, Detections.empty()])
    assert sorted(out.scores.tolist()) == pytest.approx([0.3, 0.5, 0.9])
    assert len(extract_frames.merge([Detections.empty()])) == 0


@pytest.fixture
def dataset(tmp_path):
    for d in ("images", "labels"):
        (tmp_path / d).mkdir()
    for n in ("a", "b"):
        (tmp_path / "images" / f"{n}.jpg").write_bytes(b"jpg")
        (tmp_path / "labels" / f"{n}.txt").write_text("1 0.5 0.5 0.1 0.1\n")
    (tmp_path / "classes.txt").write_text("face\nplate\n")
    return tmp_path


def test_review_saves_boxes_and_progress(dataset):
    data = review_labels.Dataset(dataset)
    data.save("a", [[1, 0.25, 0.5, 0.1, 0.05]], True)
    data.save("b", [], False)
    again = review_labels.Dataset(dataset)
    assert again.reviewed == {"a"}
    assert again.boxes("a") == [[1, 0.25, 0.5, 0.1, 0.05]] and again.boxes("b") == []
    ok, bad_class, outside = [1, 0.5, 0.5, 0.1, 0.1], [7, 0.5, 0.5, 0.1, 0.1], [1, 2.0, 0.5, 0.1, 0.1]
    for name, box in (("../x", ok), ("a", bad_class), ("a", outside)):
        with pytest.raises(ValueError):
            data.save(name, [box], True)
    assert again.boxes("a") == review_labels.Dataset(dataset).boxes("a")


def test_review_server_serves_only_this_computer_and_known_images(dataset):
    server = ThreadingHTTPServer(("127.0.0.1", 0), review_labels.make_handler(review_labels.Dataset(dataset)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    def request(method, path, body=None, **headers):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(method, path, body, headers)
        response = conn.getresponse()
        return response.status, response.read()

    try:
        assert request("GET", "/image/a") == (200, b"jpg")
        assert request("GET", "/image/..%2Fclasses")[0] == 404
        assert request("GET", "/index", Host="evil.example")[0] == 403
        body = json.dumps({"name": "a", "boxes": [], "reviewed": True})
        assert request("POST", "/save", body, Origin="http://evil.example")[0] == 403
        assert request("POST", "/save", body, Origin=f"http://127.0.0.1:{port}")[0] == 200
        assert request("POST", "/save", "nonsense")[0] == 400
        assert (dataset / "reviewed.txt").read_text() == "a\n"
    finally:
        server.shutdown()
        server.server_close()
