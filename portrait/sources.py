"""Licensed candidate discovery. Page-level metadata stays in a local sidecar."""

import hashlib
import html
import json
import re
import time
from pathlib import Path
from urllib.parse import urlsplit

import requests
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

API = "https://commons.wikimedia.org/w/api.php"
OPEN = "https://api.openverse.org/v1/images/"
UA = "PortraitDataset/1.0 (https://github.com/ZIRENLI-001/photo_dataset)"
BLOCK = re.compile(
    r"\b(nude|nudity|naked|blood|bikini|lingerie|porn|gore|violence|horror|topless|gun|erotic|swimsuit|concert|painting|sculpture|illustration|cartoon|midjourney)\b|AI.generated|stable diffusion|裸露|色情|血腥",
    re.IGNORECASE,
)


def session():
    client = requests.Session()
    client.headers.update({"User-Agent": UA})
    retry = Retry(
        total=3,
        backoff_factor=1.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods={"GET"},
        respect_retry_after_header=True,
    )
    client.mount("https://", HTTPAdapter(max_retries=retry))
    return client


def eligible(d):
    media = urlsplit(d["url"])
    rights = urlsplit(d["license_url"])
    return (
        media.scheme == "https"
        and media.hostname in {"upload.wikimedia.org", "live.staticflickr.com"}
        and not media.username
        and not media.password
        and media.port in {None, 443}
        and rights.scheme in {"http", "https"}
        and rights.hostname == "creativecommons.org"
        and re.fullmatch(
            r"/(?:licenses/by(?:-sa)?/[1-4]\.\d|publicdomain/zero/1\.0)(?:/deed(?:\.[\w-]+)?)?/?",
            rights.path,
        )
        is not None
        and bool(d["author"].strip())
        and bool(d["source"])
        and not BLOCK.search(d["title"])
    )


def commons(client, query, limit):
    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": query,
        "gsrnamespace": 6,
        "gsrlimit": min(limit, 40),
        "format": "json",
        "prop": "imageinfo",
        "iiprop": "url|size|sha1|extmetadata",
        "iiextmetadatafilter": "Artist|LicenseShortName|LicenseUrl|Credit|ImageDescription",
    }
    while True:
        res = client.get(API, params=params, timeout=(10, 45))
        res.raise_for_status()
        obj = res.json()
        if "error" in obj:
            raise ValueError(obj["error"]["code"])
        pages = obj.get("query", {}).get("pages", {})
        for v in sorted(pages.values(), key=lambda v: v.get("index", 0)):
            if not v.get("imageinfo"):
                continue
            info = v["imageinfo"][0]
            meta = info.get("extmetadata") or {}

            def field(key, meta=meta):
                return html.unescape(
                    re.sub("<[^>]+>", "", meta.get(key, {}).get("value", ""))
                ).strip()

            if (
                info.get("size", 0) > 50_000_000
                or min(info["width"], info["height"]) < 1280
                or BLOCK.search(field("ImageDescription"))
            ):
                continue
            yield {
                "id": "wc" + str(v["pageid"]),
                "title": v["title"][5:],
                "author": field("Artist"),
                "source": info["descriptionurl"],
                "original": info["url"].split("?")[0],
                "url": info["url"].split("?")[0],
                "license": field("LicenseShortName"),
                "license_url": field("LicenseUrl"),
                "sha1": info.get("sha1"),
                "credit": field("Credit"),
            }
        if not obj.get("continue"):
            break
        params.update(obj["continue"])
        time.sleep(1)


def flickr(client, query, limit):
    params = {
        "q": query,
        "source": "flickr",
        "license": "by,by-sa,cc0",
        "mature": "false",
        "page_size": min(20, limit),
    }
    for page in range(1, 11):
        res = client.get(OPEN, params={**params, "page": page}, timeout=(10, 45))
        res.raise_for_status()
        obj = res.json()
        for d in obj.get("results", []):
            if (
                d.get("mature") is not False
                or min(d.get("width") or 0, d.get("height") or 0) < 1280
            ):
                continue
            yield {
                "id": "fl" + d["id"],
                "title": d.get("title") or "",
                "author": d.get("creator") or "",
                "source": d.get("foreign_landing_url") or "",
                "url": d["url"],
                "license": d["license"],
                "license_url": d.get("license_url") or "",
                "original": "",
            }
        if page >= obj.get("page_count", page):
            break
        time.sleep(2)


def save(client, d, folder):
    """Only accept complete, decodable files. Never overwrite a valid cache on failure."""
    if not eligible(d) or not re.fullmatch("[a-zA-Z0-9-]+", d["id"]):
        raise ValueError("Unverified source or unsafe id")
    filename = folder / (d["id"] + ".jpg")
    meta = filename.with_suffix(".json")
    if filename.exists() and meta.exists():
        try:
            previous = json.loads(meta.read_bytes())
        except (ValueError, UnicodeError):
            previous = {}
        with filename.open("rb") as f:
            if (
                isinstance(previous, dict)
                and previous.get("url") == d["url"]
                and previous.get("digest")
                == hashlib.file_digest(f, "sha256").hexdigest()
            ):
                return filename
    tmp = filename.with_suffix(".part")
    try:
        with client.get(
            d["url"], stream=True, timeout=(10, 90), allow_redirects=False
        ) as r:
            if r.status_code != 200:
                raise ValueError(f"HTTP {r.status_code}")
            with tmp.open("wb") as f:
                for block in r.iter_content(131072):
                    if f.tell() + len(block) > 50_000_000:
                        raise ValueError("payload too large")
                    f.write(block)
        with tmp.open("rb") as f:
            if (
                d.get("sha1")
                and hashlib.file_digest(f, "sha1").hexdigest() != d["sha1"]
            ):
                raise ValueError("Source checksum mismatch")
        with Image.open(tmp) as im:
            if (
                im.format not in ("JPEG", "MPO")
                or min(im.size) < 1280
                or im.width * im.height > 65_000_000
            ):
                raise ValueError("Format or size")
            im.load()
        with tmp.open("rb") as f:
            record = {**d, "digest": hashlib.file_digest(f, "sha256").hexdigest()}
        tmp.replace(filename)
        side = meta.with_suffix(".tmp")
        side.write_text(json.dumps(record, ensure_ascii=False), encoding="utf8")
        side.replace(meta)
        return filename
    finally:
        tmp.unlink(missing_ok=True)


def collect(provider, queries, folder, limit):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    seen = set()
    with session() as client:
        for query in queries:
            if not query.strip():
                continue
            try:
                for d in {"commons": commons, "flickr": flickr}[provider](
                    client, query, limit
                ):
                    if d["id"] in seen or not eligible(d):
                        continue
                    try:
                        save(client, d, folder)
                    except requests.exceptions.RetryError:
                        raise
                    except (OSError, ValueError, Image.DecompressionBombError) as e:
                        print(d["id"], str(e))
                        continue
                    seen.add(d["id"])
                    if len(seen) >= limit:
                        return len(seen)
                    time.sleep(1)
            except requests.exceptions.RetryError:
                raise
            except (ValueError, KeyError, requests.RequestException) as e:
                print("Search failed", e)
    return len(seen)
