"""Read local photos and uniformly sample video without modifying the originals."""

import json
import math
from pathlib import Path

import cv2

from .core import digest


def frames(video, cache, seconds):
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Invalid sampling interval")
    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Unreadable video")
        group = digest(video)
        cache.mkdir(exist_ok=True, parents=True)
        step = max(1, round(seconds * fps))
        n = 0
        while cap.grab():
            if n % step == 0:
                ok, frame = cap.retrieve()
                if ok:
                    path = cache / f"{group}-{n}.jpg"
                    ok, data = cv2.imencode(
                        ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 96]
                    )
                    if not ok:
                        raise ValueError("Frame encode failed")
                    path.write_bytes(data.tobytes())
                    yield (
                        path,
                        {
                            "title": video.name,
                            "video_group": group,
                            "second": round(n / fps, 3),
                        },
                    )
            n += 1
        if n == 0:
            raise ValueError("Empty video")
    finally:
        cap.release()


def files(folder, cache, seconds, errors):
    for path in sorted(Path(folder).rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        ext = path.suffix.lower()
        try:
            if ext in (".mp4", ".mov", ".avi", ".mkv", ".webm"):
                yield from frames(path, cache, seconds)
            elif ext in (".jpg", ".jpeg", ".png", ".webp", ".mpo"):
                sidecar = path.with_suffix(".json")
                meta = json.loads(sidecar.read_bytes()) if sidecar.exists() else {}
                if not isinstance(meta, dict):
                    raise ValueError("Invalid metadata")
                if meta.get("digest") and meta["digest"] != digest(path):
                    raise ValueError("Changed file")
                yield (
                    path,
                    {
                        key: str(meta.get(key, ""))
                        for key in (
                            "source",
                            "title",
                            "author",
                            "license",
                            "license_url",
                            "url",
                            "original",
                            "credit",
                        )
                    },
                )
        except (ValueError, OSError, cv2.error) as exc:
            errors.append((path.name, str(exc)))
