"""Unit tests for pipeline/source_health.py URL probe & calendar prune-and-shift logic."""

from __future__ import annotations

import io
import urllib.error
from unittest import mock

from pipeline.source_health import (
    is_non_video_content_type,
    looks_like_html_or_text,
    probe_source_url,
    prune_broken_series_and_shift,
)


def test_content_type_and_html_sniffing() -> None:
    assert is_non_video_content_type("text/html; charset=utf-8") is True
    assert is_non_video_content_type("application/xml") is True
    assert is_non_video_content_type("video/mp4") is False
    assert is_non_video_content_type("application/octet-stream") is False
    assert looks_like_html_or_text(b"\n  <!DOCTYPE html><html>") is True
    assert looks_like_html_or_text(b"\x00\x00\x00\x18ftypisom") is False


def test_prune_broken_series_and_shift_preserves_published() -> None:
    cal = {
        "schema_version": 1,
        "generated_at": "2026-12-01",
        "total_slots": 6,
        "slots": [
            {"day_number": 1, "base_slug": "a", "part_number": 1, "status": "published"},
            {"day_number": 2, "base_slug": "wing_it", "part_number": 1, "status": "scheduled"},
            {"day_number": 3, "base_slug": "spring", "part_number": 1, "status": "scheduled"},
            {"day_number": 4, "base_slug": "spring", "part_number": 2, "status": "scheduled"},
            {"day_number": 5, "base_slug": "elephants_dream", "part_number": 1, "status": "scheduled"},
            {"day_number": 6, "base_slug": "elephants_dream", "part_number": 2, "status": "scheduled"},
        ],
    }
    rem1 = prune_broken_series_and_shift(cal, "wing_it")
    assert len(rem1) == 1
    assert cal["total_slots"] == 5
    rem2 = prune_broken_series_and_shift(cal, "spring")
    assert len(rem2) == 2
    assert cal["total_slots"] == 3
    assert [(s["day_number"], s["base_slug"], s["part_number"]) for s in cal["slots"]] == [
        (1, "a", 1),
        (2, "elephants_dream", 1),
        (3, "elephants_dream", 2),
    ]


def test_probe_distinguishes_permanent_html_vs_transient_503() -> None:
    class _HtmlResp:
        status = 200

        def __init__(self) -> None:
            self.headers = {"Content-Type": "text/html; charset=utf-8", "Content-Length": "25725"}

        def read(self, n: int = -1) -> bytes:
            return b"<!DOCTYPE html><html><body>PeerTube</body></html>"[:n]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    with mock.patch("urllib.request.urlopen", return_value=_HtmlResp()):
        ok, perm, reason = probe_source_url("https://video.blender.org/download/videos/dead-1080.mp4")
    assert ok is False and perm is True and "text/html" in reason

    err_503 = urllib.error.HTTPError("https://archive.org/x.mp4", 503, "Service Unavailable", {}, io.BytesIO(b""))
    with mock.patch("urllib.request.urlopen", side_effect=err_503):
        ok503, perm503, _ = probe_source_url("https://archive.org/x.mp4")
    assert ok503 is False and perm503 is False

    err_404 = urllib.error.HTTPError("https://example.com/missing.mp4", 404, "Not Found", {}, io.BytesIO(b""))
    with mock.patch("urllib.request.urlopen", side_effect=err_404):
        ok404, perm404, _ = probe_source_url("https://example.com/missing.mp4")
    assert ok404 is False and perm404 is True
