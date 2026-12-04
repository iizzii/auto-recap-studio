"""Zero-dependency source video URL health probe & release-calendar prune/shift helpers.

Shared by `pipeline/source_fetcher.py`, `main.py` (`run-next-day`), and the
`.github/workflows/prerender_next_day.yml` pre-install selection step.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import urlparse

_USER_AGENT = "auto-recap-studio/1.0 (https://github.com/iizzii/auto-recap-studio)"

_NON_VIDEO_CT_PREFIXES: tuple[str, ...] = (
    "text/html",
    "text/plain",
    "text/xml",
    "application/xhtml",
    "application/xml",
    "application/json",
    "image/",
)

_HTML_PREFIXES: tuple[bytes, ...] = (
    b"<!doctype",
    b"<html",
    b"<head",
    b"<body",
    b"<script",
    b"<?xml",
    b'{"error',
)

_VIDEO_EXTS: tuple[str, ...] = (".mp4", ".mkv", ".mov", ".avi", ".webm")

# HTTP statuses indicating a permanently broken / removed source URL (safe to drop & shift).
_PERMANENT_HTTP_CODES: frozenset[int] = frozenset({404, 410})

# Minimum realistic size for a downloaded HTTP(S) video file (16 KiB).
MIN_HTTP_VIDEO_BYTES = 16_384


class InvalidSourceMediaError(ValueError):
    """Raised when a source URL returns HTML, a 404/410, or a file that fails video validation."""

    def __init__(self, message: str, *, url: str = "", permanent: bool = True) -> None:
        super().__init__(message)
        self.url = url
        self.permanent = permanent


def is_non_video_content_type(content_type: str | None) -> bool:
    """Return True if *content_type* clearly indicates HTML, text, XML, JSON, or an image."""
    ct = str(content_type or "").split(";", 1)[0].strip().lower()
    if not ct:
        return False
    return any(ct.startswith(pfx) for pfx in _NON_VIDEO_CT_PREFIXES)


def looks_like_html_or_text(head: bytes) -> bool:
    """Return True if the leading bytes of a payload look like an HTML/XML/JSON document."""
    if not head:
        return False
    sample = head.lstrip()[:64].lower()
    return any(sample.startswith(pfx) for pfx in _HTML_PREFIXES)


_EXT_PREF_ORDER: dict[str, int] = {
    ".mp4": 5,
    ".mkv": 4,
    ".mov": 3,
    ".avi": 2,
    ".webm": 1,
}


def pick_best_archive_video_file(files: list[dict[str, Any]]) -> str | None:
    """Pick the highest-resolution / highest-quality playable video file from IA metadata ``files``.

    Avoids selecting low-bitrate derivative thumbnails such as ``*_512kb.mp4`` (360x240) when a
    full-resolution original (e.g. 720x480 DivX ``.avi`` or HD ``.mkv``/``.mov``) is present.
    """
    candidates: list[tuple[tuple[int, int, int, int], str]] = []
    for entry in files or []:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name", "")).strip()
        if not name:
            continue
        low = name.lower()
        matched_ext = next((ext for ext in _VIDEO_EXTS if low.endswith(ext)), None)
        if not matched_ext:
            continue
        # Skip macOS resource forks or tiny preview/sample stubs.
        if low.startswith("__macosx/") or "/._" in low:
            continue
        try:
            w = int(float(entry.get("width") or 0))
            h = int(float(entry.get("height") or 0))
        except (TypeError, ValueError):
            w, h = 0, 0
        try:
            size_b = int(float(entry.get("size") or 0))
        except (TypeError, ValueError):
            size_b = 0
        pixels = w * h
        is_512k = "_512kb." in low or "512kb" in str(entry.get("format", "")).lower()
        is_original = str(entry.get("source", "")).strip().lower() == "original"
        # Bucket pixel area into ~10% tiers so near-identical MP4 beats AVI, while 720x480 (345k px)
        # decisively beats 360x240 (86k px). Also rank larger size / original higher when dims absent.
        pixel_bucket = pixels // 25_000 if pixels > 0 else 0
        rank = (
            pixel_bucket,
            0 if is_512k else 1,
            size_b // (5 * 1024 * 1024),  # 5 MiB buckets favor higher bitrate encodes
            (10 if is_original else 0) + _EXT_PREF_ORDER.get(matched_ext, 0),
        )
        candidates.append((rank, name))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def resolve_archive_details_url_stdlib(url: str, *, timeout: float = 15.0) -> str:
    """Resolve an `archive.org/details/<id>` URL to a direct video download URL using stdlib."""
    parsed = urlparse(url)
    if "archive.org" not in parsed.netloc.lower():
        return url
    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) < 2 or parts[0] != "details":
        return url
    item_id = parts[1]
    meta_url = f"https://archive.org/metadata/{item_id}"
    req = urllib.request.Request(meta_url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        meta = json.loads(resp.read().decode("utf-8", errors="replace"))
    files = meta.get("files") if isinstance(meta, dict) else None
    if not files:
        raise InvalidSourceMediaError(
            f"Internet Archive item '{item_id}' has no files (removed or empty).",
            url=url,
            permanent=True,
        )
    best = pick_best_archive_video_file(files)
    if best:
        return f"https://archive.org/download/{item_id}/{best}"
    raise InvalidSourceMediaError(
        f"No playable video file found in Internet Archive item '{item_id}'.",
        url=url,
        permanent=True,
    )


def probe_source_url(url: str, *, timeout: float = 15.0) -> tuple[bool, bool, str]:
    """Perform a lightweight HTTP GET range probe (`bytes=0-511`) on *url*.

    Uses `GET` instead of `HEAD` because presigned S3/CDN redirects (such as PeerTube HLS MP4s)
    reject `HEAD` with HTTP 403 while serving `video/mp4` cleanly on `GET`.

    Returns `(is_ok, is_permanent_failure, detail)`.
    Transient issues (5xx, 429, 403, timeouts, DNS hiccups) return `(False, False, ...)` so healthy
    queued series are never deleted during a temporary outage.
    """
    raw = str(url or "").strip()
    if not raw:
        return False, True, "empty video_url"

    parsed = urlparse(raw)
    if parsed.scheme in ("r2", "s3", ""):
        return True, False, "non-http source (skipped probe)"
    if parsed.scheme not in ("http", "https"):
        return False, True, f"unsupported URL scheme: {parsed.scheme}"
    host = parsed.netloc.lower()
    if "drive.google.com" in host or re.fullmatch(r"[A-Za-z0-9_-]{20,}", raw):
        return True, False, "google drive source (skipped HTTP range probe)"

    target_url = raw
    try:
        if "archive.org" in host:
            target_url = resolve_archive_details_url_stdlib(raw, timeout=timeout)
    except InvalidSourceMediaError as exc:
        return False, exc.permanent, str(exc)
    except urllib.error.HTTPError as exc:
        perm = exc.code in _PERMANENT_HTTP_CODES
        return False, perm, f"archive.org metadata HTTP {exc.code}"
    except Exception as exc:
        return False, False, f"archive.org metadata transient error: {exc}"

    req = urllib.request.Request(
        target_url,
        headers={
            "User-Agent": _USER_AGENT,
            "Range": "bytes=0-511",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200) or 200)
            ctype = resp.headers.get("Content-Type", "")
            clen_raw = resp.headers.get("Content-Length", "")
            head = resp.read(512)
            if is_non_video_content_type(ctype):
                return False, True, f"HTTP {status} returned non-video Content-Type '{ctype}'"
            if looks_like_html_or_text(head):
                return False, True, f"HTTP {status} payload begins with HTML/XML/JSON instead of video"
            # Full-response (non-206) tiny payload check
            if status == 200 and clen_raw.isdigit() and int(clen_raw) < MIN_HTTP_VIDEO_BYTES:
                return False, True, f"HTTP 200 payload too small ({clen_raw} bytes)"
            return True, False, f"HTTP {status} {ctype or 'binary'}"
    except urllib.error.HTTPError as exc:
        if exc.code == 416:
            return True, False, "HTTP 416 (range unsupported/EOF)"
        if exc.code in _PERMANENT_HTTP_CODES:
            return False, True, f"HTTP {exc.code} ({exc.reason})"
        return False, False, f"transient HTTP {exc.code} ({exc.reason})"
    except Exception as exc:
        return False, False, f"transient network error: {exc}"


def prune_broken_series_and_shift(
    cal_data: dict[str, Any],
    base_slug: str,
) -> list[dict[str, Any]]:
    """Remove all unpublished slots for *base_slug* and shift subsequent `day_number`s contiguously up.

    Already-published slots remain untouched at their original `day_number`. Returns the list of
    removed slot dicts. Updates `cal_data['slots']` and `cal_data['total_slots']` in place.
    """
    slug_norm = str(base_slug or "").strip()
    slots = list(cal_data.get("slots") or [])
    if not slug_norm or not slots:
        return []

    kept: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    for slot in slots:
        if (
            isinstance(slot, dict)
            and str(slot.get("base_slug") or "").strip() == slug_norm
            and str(slot.get("status") or "") != "published"
        ):
            removed.append(slot)
        else:
            kept.append(slot)

    if not removed:
        return []

    published_days = [
        int(s.get("day_number", 0))
        for s in kept
        if isinstance(s, dict) and str(s.get("status") or "") == "published"
    ]
    next_day = (max(published_days) + 1) if published_days else 1

    # Preserve relative order of all remaining unpublished slots while closing any gaps seamlessly.
    unpublished = [
        s for s in kept if isinstance(s, dict) and str(s.get("status") or "") != "published"
    ]
    unpublished.sort(key=lambda s: (int(s.get("day_number", 0)), int(s.get("part_number", 1))))
    for s in unpublished:
        s["day_number"] = next_day
        next_day += 1

    kept.sort(key=lambda s: (int(s.get("day_number", 0)), int(s.get("part_number", 1))))
    cal_data["slots"] = kept
    cal_data["total_slots"] = len(kept)
    return removed
