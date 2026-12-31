"""No network or personal data required for these regression tests."""

import csv
import hashlib
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from PIL import Image

from portrait import core, evaluate, media, sources
from portrait.__main__ import review_map, run


def row(n=0, **changes):
    return {
        "id": str(n),
        "primary": core.LABELS[0],
        "width": 1280,
        "height": 1900,
        "sharpness": 50,
        "brightness": 100,
        "sha256": str(n),
        "phash": f"{n:016x}",
    } | changes


def fake_model(_):
    return {
        "primary": core.LABELS[0],
        "face_ratio": 0.2,
        "suggestions": list(core.LABELS[:3]),
        "flags": [],
    }


class Rules(unittest.TestCase):
    def test_exact_counts(self):
        for n in (1, 7, 200, 1000, 1237):
            self.assertEqual(sum(core.quotas(n).values()), n)
        self.assertEqual(
            list(core.quotas(1000).values()), [250, 150, 150, 150, 80, 70, 50, 50, 50]
        )

    def test_invalid_count(self):
        for n in (True, 0, -1, 1.5):
            with self.assertRaises(ValueError):
                core.quotas(n)

    def test_hash_boundaries(self):
        chosen, skipped = core.select([row(), row(1, sha256="0"), row(63), row(127)])
        self.assertEqual(len(chosen), 2)
        self.assertEqual([x[1] for x in skipped], ["duplicate", "near_duplicate"])

    def test_exposure_quality(self):
        for key, val, reason in [
            ("width", 1279, "short_side"),
            ("brightness", 245, "exposure"),
            ("sharpness", 12, "blur"),
        ]:
            self.assertEqual(core.quality(row(**{key: val})), reason)

    def test_flags_require_human(self):
        for value in (False, None, "False", 1):
            self.assertFalse(core.select([row(flags=["sensitive"], reviewed=value)])[0])
        self.assertTrue(
            core.select([row(flags=["small_or_hidden_face"], reviewed=True)])[0]
        )

    def test_no_quota_relabel(self):
        chosen, reasons = core.select([row(), row(255)], total=4)
        self.assertEqual(len(chosen), 1)
        self.assertEqual(reasons[0][1], "quota_full")

    def test_1000_determinism(self):
        rng = random.Random(11)
        rows = [
            row(rng.getrandbits(64), primary=k)
            for k, n in core.quotas(1000).items()
            for _ in range(n)
        ]
        self.assertEqual(core.select(rows, 1000), (rows, []))
        self.assertEqual(core.select(rows, 1000), (rows, []))

    def test_allowed_licenses(self):
        for code in ["by", "by-sa", "by-nc", "by-nd", "by-nc-sa"]:
            self.assertEqual(
                sources.eligible(
                    record()
                    | {
                        "license_url": f"https://creativecommons.org/licenses/{code}/4.0/"
                    }
                ),
                code in ("by", "by-sa"),
            )

    def test_metadata_rejection(self):
        for change in [
            {"title": "painting"},
            {"author": ""},
            {"source": ""},
            {"url": "http://live.staticflickr.com/x.jpg"},
            {"url": "https://upload.wikimedia.org.other.org/x"},
        ]:
            self.assertFalse(sources.eligible(record() | change))


def record():
    return {
        "title": "portrait",
        "id": "example",
        "url": "https://upload.wikimedia.org/example.jpg",
        "source": "https://example.org",
        "author": "fixture",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
    }


class IO(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "中文 素材"
        self.folder.mkdir()
        self.src = self.folder / "原图.jpg"
        self.im = Image.fromarray(
            np.random.default_rng(123).integers(0, 255, (1300, 1280, 3), dtype=np.uint8)
        )
        self.im.save(self.src)

    def test_rotation(self):
        exif = Image.Exif()
        exif[274] = 6
        self.im.save(self.src, exif=exif)
        self.assertEqual(core.inspect(self.src)[0].size, (1300, 1280))

    def test_formats(self):
        for ext in ["png", "webp", "jpg"]:
            p = self.folder / ("sample." + ext)
            self.im.save(p)
            self.assertEqual(core.inspect(p)[0].size, self.im.size)

    def test_damaged_and_duplicate(self):
        (self.folder / "invalid.jpg").write_bytes(b"bad")
        (self.folder / "duplicate.jpg").write_bytes(self.src.read_bytes())
        out = self.root / "batch"
        first = run(self.folder, out, fake_model)
        self.assertEqual(first["count"], 1)
        self.assertEqual(first, run(self.folder, self.root / "repeat", fake_model))
        self.assertEqual(
            (out / "labels.csv").read_bytes(),
            (self.root / "repeat/labels.csv").read_bytes(),
        )
        with self.assertRaises(FileExistsError):
            run(self.folder, out, fake_model)

    def test_directory_safety(self):
        with self.assertRaises(ValueError):
            run(self.folder, self.folder / "out", fake_model)

    def test_review_requires_explicit_acceptance(self):
        p = self.root / "a.csv"
        p.write_text("primary,sha256\n手持物,abc\n", encoding="utf8")
        with self.assertRaises(ValueError):
            review_map(p)

    def test_video(self):
        video = self.root / "example.avi"
        writer = cv2.VideoWriter(
            str(video), cv2.VideoWriter_fourcc(*"MJPG"), 2, (128, 128)
        )
        for i in range(9):
            writer.write(np.full((128, 128, 3), i * 20, np.uint8))
        writer.release()
        self.assertEqual(
            [r["second"] for _, r in media.frames(video, self.root / "frames", 2)],
            [0, 2, 4],
        )
        with self.assertRaises(ValueError):
            list(media.frames(video, self.root, 0))

    def test_evaluate_local_export(self):
        out = self.root / "batch"
        run(self.folder, out, fake_model)
        with patch.object(evaluate, "Classifier", return_value=fake_model):
            result = evaluate.benchmark(out, self.root)
        self.assertEqual(result["official_originals"], 0)
        self.assertEqual(result["authors"], 0)
        self.assertEqual(result["unique_files"], 1)

    def test_corrupt_cache_metadata(self):
        client = MagicMock()
        response = client.get.return_value.__enter__.return_value
        response.status_code = 200
        response.iter_content.return_value = [self.src.read_bytes()]
        p = sources.save(client, record(), self.root)
        meta = p.with_suffix(".json")
        for broken in (b"{", b"null", b"[]"):
            meta.write_bytes(broken)
            sources.save(client, record(), self.root)
            self.assertEqual(json.loads(meta.read_bytes())["url"], record()["url"])

    def test_atomic_cache(self):
        client = MagicMock()
        response = client.get.return_value.__enter__.return_value
        response.status_code = 200
        response.iter_content.return_value = [self.src.read_bytes()]
        d = record() | {"sha1": hashlib.sha1(self.src.read_bytes()).hexdigest()}
        p = sources.save(client, d, self.root)
        sources.save(client, d, self.root)
        client.get.assert_called_once()
        p.write_bytes(b"truncated")
        sources.save(client, d, self.root)
        self.assertEqual(p.read_bytes(), self.src.read_bytes())
        response.iter_content.return_value = [b"bad"]
        with self.assertRaises(ValueError):
            sources.save(client, d | {"id": "bad"}, self.root)
        self.assertFalse((self.root / "bad.part").exists())

    def test_html_escape(self):
        self.src.with_suffix(".json").write_text(
            json.dumps({"author": "<script>bad</script>", "title": "=1+1"})
        )
        out = self.root / "report"
        run(self.folder, out, fake_model)
        self.assertNotIn("<script>", (out / "index.html").read_text(encoding="utf8"))
        self.assertIn("'=1+1", (out / "labels.csv").read_text(encoding="utf-8-sig"))

    def test_review_round_trip(self):
        first = self.root / "first"
        run(self.folder, first, fake_model)
        queue = first / "review.csv"
        with queue.open(encoding="utf-8-sig", newline="") as f:
            records = list(csv.reader(f))
        self.assertEqual(
            run(self.folder, self.root / "empty", fake_model, review=queue)["count"], 0
        )
        records[1][0] = "keep"
        with queue.open("w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerows(records)
        self.assertEqual(
            run(self.folder, self.root / "accepted", fake_model, review=queue)["count"],
            1,
        )
