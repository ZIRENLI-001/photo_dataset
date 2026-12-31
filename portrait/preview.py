"""Export a self-contained local review directory. Only summary.json is public-safe."""

import csv
import html
import json
import shutil

from .core import summary


def csv_file(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        for row in rows:
            writer.writerow(
                [
                    "'" + s
                    if isinstance(s, str)
                    and s.lstrip().startswith(("=", "+", "-", "@"))
                    else s
                    for s in row
                ]
            )


def export(out, selected, errors, total):
    images = out / "images"
    images.mkdir(exist_ok=True)
    fields = [
        "file",
        "id",
        "primary",
        "tags",
        "flags",
        "reviewed",
        "suggestions",
        "width",
        "height",
        "brightness",
        "sharpness",
        "face_ratio",
        "sha256",
        "phash",
        "author",
        "title",
        "license",
        "license_url",
        "credit",
        "source",
        "url",
        "original",
        "video_group",
        "second",
        "commercial_training",
    ]
    table = [fields]
    cards = []
    for r in selected:
        p = r["path"]
        target = images / (r["sha256"] + p.suffix.lower())
        shutil.copyfile(p, target)
        data = {**r, "file": "images/" + target.name, "commercial_training": "待核验"}
        table.append(
            [
                "|".join(data[k]) if isinstance(data.get(k), list) else data.get(k, "")
                for k in fields
            ]
        )
        cards.append(f"""<article><a href="{data["file"]}" target="_blank"><img loading="lazy" src="{data["file"]}"></a><b>{html.escape(r["primary"])} · {r["width"]} × {r["height"]}</b>
  <p>{html.escape(str(r.get("author", "")))} {html.escape(str(r.get("license", "")))}</p><small>{r["id"]}</small></article>""")
    csv_file(out / "labels.csv", table)
    csv_file(out / "excluded.csv", [["file_or_hash", "reason"], *errors])
    page = """<!doctype html><meta charset=utf-8><title>人像候选</title>
 <style>body{background:#12211f;color:#f4fffa;margin:4%;font:16px sans-serif}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:24px}img{width:100%;height:440px;object-fit:contain;background:#091312}article{overflow-wrap:anywhere}small{color:#86bfb1}</style>
 <h1>人物分割 · 候选审核</h1><p>点击放大。机器标签须复核，商用授权待核验。逐图出处见 labels.csv。</p><main>"""
    (out / "index.html").write_text(page + "".join(cards) + "</main>", encoding="utf8")
    stats = summary(selected, total)
    (out / "summary.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf8"
    )
    return stats


def review_queue(out, rows):
    """Keep a private path back to samples that failed automated screening."""
    review = [
        ["decision", "primary", "tags", "sha256", "flags", "suggestions", "local_file"]
    ]
    for row in rows:
        review.append(
            [
                "keep" if row.get("reviewed") else "",
                row["primary"],
                row["tags"],
                row["sha256"],
                "|".join(row["flags"]),
                "|".join(row["suggestions"]),
                str(row["path"]),
            ]
        )
    csv_file(out / "review.csv", review)
