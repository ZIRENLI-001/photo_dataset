"""Reproduce the benchmark without exporting image paths or per-image data."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

from .classify import Classifier
from .core import LABELS, inspect, select, summary


def metrics(pairs):
    n = len(pairs)
    return {
        "n": n,
        "primary_correct": sum(truth == pred["primary"] for truth, pred in pairs),
        "primary_in_top3": sum(truth in pred["suggestions"] for truth, pred in pairs),
        "manual_review": sum(bool(pred["flags"]) for _, pred in pairs),
    }


def benchmark(folder, model_dir):
    classify = Classifier(model_dir)
    with (folder / "labels.csv").open(encoding="utf-8-sig", newline="") as stream:
        manifest = list(csv.DictReader(stream))
    if not manifest:
        raise ValueError("Empty manifest")
    rows = []
    pairs = []
    formats = Counter()
    agreements = 0
    matches = 0
    stable = 0
    for n, r in enumerate(manifest):
        path = (folder / r["file"]).resolve()
        if not path.is_relative_to(folder.resolve()):
            raise ValueError("Outside dataset")
        with Image.open(path) as f:
            formats[f.format] += 1
        image, row = inspect(path)
        if row["sha256"] != r["sha256"]:
            raise ValueError("File changed")
        pred = classify(image)
        pairs.append((r["primary"], pred))
        matches += pred["primary"] in r["tags"].split("|")
        if n % 10 == 0:
            stable += pred == classify(image)
            small = ImageOps.contain(image, (720, 720))
            agreements += pred["primary"] == classify(small)["primary"]
        row.update(id=r["id"], primary=r["primary"], reviewed=True)
        rows.append(row)
        if (n + 1) % 25 == 0:
            print(n + 1, flush=True)
    chosen, skipped = select(rows, len(rows))
    authors = Counter(r["author"] for r in manifest if r["author"])
    main = {k for k, _ in authors.most_common(2)}
    result = summary(rows, len(rows))
    result.update(
        formats=dict(formats),
        unique_files=len({r["sha256"] for r in rows}),
        authors=len(authors),
        official_originals=sum(
            bool(r["original"]) and r.get("download", r.get("url")) == r["original"]
            for r in manifest
        ),
        license_counts=dict(Counter(r["license"] for r in manifest)),
        automatic=metrics(pairs),
        matches_any_tag=matches,
        by_label={k: metrics([p for p in pairs if p[0] == k]) for k in LABELS},
        two_largest_authors=metrics(
            [p for p, r in zip(pairs, manifest) if r["author"] in main]
        ),
        remaining_authors=metrics(
            [p for p, r in zip(pairs, manifest) if r["author"] not in main]
        ),
        repeat_n=len(rows[::10]),
        repeat_identical=stable,
        resized_primary_unchanged=agreements,
        reviewed_selected=len(chosen),
        skipped=dict(Counter(v for _, v in skipped)),
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--models", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.folder, args.models), indent=2, ensure_ascii=False))
