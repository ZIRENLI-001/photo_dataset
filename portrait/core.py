"""Validation, quota allocation, deduplication, and rights separation."""

import hashlib
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

LABELS = (
    "手持物",
    "夜景弱光",
    "多人",
    "遮挡",
    "相似前背景",
    "复杂光照",
    "特殊姿态",
    "精细边缘",
    "动态",
)
WEIGHTS = (25, 15, 15, 15, 8, 7, 5, 5, 5)


def quotas(total=200):
    if type(total) is not int or total < 1:
        raise ValueError("total must be a positive integer")
    counts = [total * w // 100 for w in WEIGHTS]
    order = sorted(range(len(counts)), key=lambda i: -(total * WEIGHTS[i] % 100))
    for i in order[: total - sum(counts)]:
        counts[i] += 1
    return dict(zip(LABELS, counts, strict=True))


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inspect(path):
    """Measure at a fixed scale while preserving the supplied image file."""
    with Image.open(path) as source:
        if source.width * source.height > 65_000_000:
            raise ValueError("oversize")
        if source.format not in {"JPEG", "MPO", "PNG", "WEBP"}:
            raise ValueError("unsupported format")
        image = ImageOps.exif_transpose(source).convert("RGB")
    gray = np.asarray(ImageOps.contain(image, (640, 640)).convert("L"))
    block = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype("float32")
    low = cv2.dct(block)[:8, :8]
    return image, {
        "width": image.width,
        "height": image.height,
        "sha256": digest(path),
        "phash": np.packbits(low > np.median(low)).tobytes().hex(),
        "sharpness": round(float(cv2.Laplacian(gray, cv2.CV_32F).var()), 1),
        "brightness": round(float(gray.mean()), 1),
    }


def quality(row, min_side=1280):
    if min(row["width"], row["height"]) < min_side:
        return "short_side"
    if not 14 < row["brightness"] < 244:
        return "exposure"
    if row["sharpness"] < 35:
        return "blur"
    return ""


def distance(a, b):
    return (int(a, 16) ^ int(b, 16)).bit_count()


def select(rows, total=200, min_side=1280):
    """Deterministic order. Only count the primary label. Never relabel to fill a gap."""
    limits = quotas(total)
    counts = Counter()
    chosen = []
    skipped = []
    hashes = set()
    for row in rows:
        reason = quality(row, min_side)
        if row.get("reviewed") is True and reason in {"blur", "exposure"}:
            reason = ""  # A reviewer can retain intentionally dark or soft cases.
        label = row["primary"]
        if not reason:
            if label not in limits:
                reason = "unknown_label"
            elif row.get("flags") and row.get("reviewed") is not True:
                reason = "review_required"
            elif row["sha256"] in hashes:
                reason = "duplicate"
            elif any(distance(row["phash"], x["phash"]) <= 6 for x in chosen):
                reason = "near_duplicate"
            elif counts[label] >= limits[label]:
                reason = "quota_full"
        if reason:
            skipped.append((row["id"], reason))
            continue
        chosen.append(row)
        hashes.add(row["sha256"])
        counts[label] += 1
    return chosen, skipped


def summary(rows, total):
    target = quotas(total)
    counts = Counter(r["primary"] for r in rows)
    return {
        "target": target,
        "candidates": {k: counts[k] for k in target},
        "count": len(rows),
        "portrait": sum(r["height"] > r["width"] for r in rows),
        "commercial_training_cleared": 0,
        "redistributed_images": 0,
    }
