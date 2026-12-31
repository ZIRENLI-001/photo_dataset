"""Command line entry point for collection, local screening and review."""

import argparse
import csv
import json
from pathlib import Path

import cv2
from PIL import Image

from . import core, media, models, preview, sources
from .classify import Classifier


def review_map(path):
    if not path:
        return {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = {}
        for r in csv.DictReader(stream):
            if "decision" not in r:
                raise ValueError("Missing decision column")
            if not r.get("decision"):
                continue
            if r.get("decision") not in ("keep", "reject"):
                raise ValueError("Expected explicit keep or reject")
            if r.get("decision") == "keep" and r.get("primary") not in core.LABELS:
                raise ValueError("Unknown primary label")
            if not r.get("sha256") or r["sha256"] in rows:
                raise ValueError("Invalid or duplicate review")
            rows[r["sha256"]] = r
    return rows


def run(folder, out, classify, limit=200, seconds=4, review=None):
    folder = folder.resolve()
    out = out.resolve()
    if not folder.is_dir() or out.is_relative_to(folder):
        raise ValueError("Use an input folder and a separate new output directory")
    core.quotas(limit)
    if not 0 < seconds < 86400:
        raise ValueError("Invalid seconds")
    overrides = review_map(review)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    errors = []
    for path, meta in media.files(folder, out / "frames", seconds, errors):
        try:
            image, row = core.inspect(path)
        except (OSError, ValueError, Image.DecompressionBombError, cv2.error) as exc:
            errors.append((path.name, str(exc)))
            continue
        pred = classify(image)
        k = row["sha256"]
        if k in overrides:
            r = overrides[k]
            if r.get("decision") == "reject":
                errors.append((k, "manual_reject"))
                continue
            pred.update(
                primary=r["primary"], tags=r.get("tags") or r["primary"], reviewed=True
            )
        pred.setdefault("tags", pred["primary"])
        rows.append(dict(**row, **meta, **pred, path=path, id=k))
    rows.sort(
        key=lambda r: (
            not r.get("reviewed", False),
            r["height"] <= r["width"],
            -r["face_ratio"],
            r["sha256"],
        )
    )
    preview.review_queue(out, rows)
    if review is not None:
        for r in rows:
            if not r.get("reviewed"):
                r["flags"].append("pending")
    selected, excluded = core.select(rows, limit)
    return preview.export(out, selected, errors + excluded, limit)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("setup", "run", "fetch"):
        cmd = sub.add_parser(name)
        if name != "fetch":
            cmd.add_argument("--models", type=Path, default=Path("models"))
        if name != "setup":
            cmd.add_argument("--out", required=True, type=Path)
            cmd.add_argument("--limit", type=int, default=200)
        if name == "fetch":
            cmd.add_argument("--provider", choices=["commons", "flickr"], required=True)
            cmd.add_argument("--queries", type=Path, required=True)
        elif name == "run":
            cmd.add_argument("input", type=Path)
            cmd.add_argument("--seconds", type=float, default=4)
            cmd.add_argument("--review", type=Path)
    args = p.parse_args()
    if args.cmd == "setup":
        models.prepare(args.models, download=True)
        return
    if args.limit <= 0:
        p.error("limit must be positive")
    if args.cmd == "fetch":
        print(
            "downloaded",
            sources.collect(
                args.provider,
                args.queries.read_text(encoding="utf-8-sig").splitlines(),
                args.out,
                args.limit,
            ),
        )
    else:
        result = run(
            args.input,
            args.out,
            Classifier(args.models),
            args.limit,
            args.seconds,
            args.review,
        )
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
