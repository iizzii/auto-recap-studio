"""Unit tests for crisp/funny comment sanitization, URL/license stripping, and OAuth scope hints."""

from __future__ import annotations

import logging
from unittest.mock import MagicMock

import pytest

from pipeline import instagram_publisher, publisher, rights_guard, viral_packager


def test_strip_license_and_source_links_removes_license_pages_and_video_urls() -> None:
    raw = (
        'Bro built a rocket out of lawn chairs 💀\n\n'
        '🎬 Film: Big Buck Bunny (2008) by Blender Foundation. '
        'License: CC-BY 3.0 (https://creativecommons.org/licenses/by/3.0/).\n'
        'Original: https://archive.org/download/BigBuckBunny_124/Content/big_buck_bunny_720p_surround.mp4.\n'
        'License page: https://creativecommons.org/licenses/by/4.0/\n'
        '🎬 "WING IT! - Blender Open Movie" by Blender Studio (video.blender.org), CC BY 4.0'
    )
    cleaned = instagram_publisher.strip_license_and_source_links(raw)
    assert "creativecommons.org" not in cleaned
    assert "archive.org" not in cleaned
    assert ".mp4" not in cleaned
    assert "video.blender.org" not in cleaned
    assert "Big Buck Bunny" in cleaned
    assert "Blender Studio, CC BY 4.0" in cleaned
    assert "Bro built a rocket out of lawn chairs" in cleaned


def test_sanitize_first_comment_strips_all_urls_and_attribution_lines() -> None:
    raw = (
        "Dog pressed the red button with zero hesitation 😂 Which team are you on? Part 2 tomorrow!\n\n"
        "🎬 Film: WING IT! by Blender Studio, CC BY 4.0\n"
        "License: https://creativecommons.org/licenses/by/4.0/\n"
        "Original: https://video.blender.org/w/bd0084a5-1d26-4816-ab5e-1bad9e2fb990\n"
        "Narration generated with text-to-speech."
    )
    cleaned = instagram_publisher.sanitize_first_comment(raw)
    assert "http" not in cleaned.lower()
    assert "license" not in cleaned.lower()
    assert "blender studio" not in cleaned.lower()
    assert "text-to-speech" not in cleaned.lower()
    assert "Dog pressed the red button" in cleaned
    assert len(cleaned) <= 280


def test_build_attribution_block_omits_raw_urls() -> None:
    block = rights_guard.build_attribution_block(
        {
            "work_title": "WING IT!",
            "creator": "Blender Studio",
            "year": 2023,
            "license": "cc_by",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "source_page_url": "https://video.blender.org/download/foo-1080.mp4",
            "commercial_use_allowed": True,
            "derivatives_allowed": True,
            "attribution_text": "WING IT! by Blender Studio, CC BY 4.0",
            "pd_verified_by_human": True,
            "verified_by": "test",
            "verified_on": "2026-12-04",
        }
    )
    assert "WING IT!" in block
    assert "Blender Studio" in block
    assert "CC BY" in block
    assert "http://" not in block
    assert "https://" not in block


def test_viral_package_and_ig_caption_have_no_license_or_video_links() -> None:
    pkg = viral_packager.generate_viral_package(
        work_title="Sprite Fright",
        part=1,
        total_parts=3,
        headline="MUSHROOMS HAD ENOUGH",
        cliffhanger="The forest snaps back.",
        cues_text="- Who packs a cricket bat for camping?",
        attribution_text=(
            "Sprite Fright (2021) by Blender Studio (video.blender.org). "
            "License: CC-BY 4.0 (https://creativecommons.org/licenses/by/4.0/). "
            "Original: https://upload.wikimedia.org/wikipedia/commons/7/76/Sprite_Fright.webm"
        ),
        genre="horror_comedy",
        config={},
        mock_llm=True,
    )
    for field_val in (pkg.youtube_description, pkg.instagram_caption, pkg.pinned_comment):
        assert "http://" not in field_val
        assert "https://" not in field_val
        assert "creativecommons.org" not in field_val
        assert ".webm" not in field_val
    assert "Blender Studio" not in pkg.pinned_comment

    ig_cap = instagram_publisher.build_instagram_caption(
        {
            "instagram_caption": (
                f"{pkg.instagram_caption}\n"
                "License: https://creativecommons.org/licenses/by/4.0/\n"
                "Original: https://archive.org/download/foo/bar.mp4"
            ),
            "instagram_hashtags": pkg.instagram_hashtags,
        },
        {},
    )
    assert "http" not in ig_cap.lower()
    assert "#KikosReel" in ig_cap


def test_youtube_first_comment_sanitizes_and_logs_force_ssl_scope_hint(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_yt = MagicMock()
    sent: list[str] = []

    def _capture(**kwargs):
        sent.append(kwargs["body"]["snippet"]["topLevelComment"]["snippet"]["textOriginal"])
        m = MagicMock()
        m.execute.return_value = {"id": "c123"}
        return m

    fake_yt.commentThreads.return_value.insert.side_effect = _capture
    raw_comment = (
        "Bro really brought a butter knife to a boss fight 😂\n"
        "License: https://creativecommons.org/licenses/by/4.0/"
    )
    assert publisher._post_youtube_first_comment(fake_yt, "eGCIq1Ajrbw", raw_comment) == "posted"
    assert sent == ["Bro really brought a butter knife to a boss fight 😂"]

    fake_yt_403 = MagicMock()
    fake_yt_403.commentThreads.return_value.insert.return_value.execute.side_effect = RuntimeError(
        "HttpError 403 insufficient authentication scopes"
    )
    with caplog.at_level(logging.WARNING):
        status = publisher._post_youtube_first_comment(fake_yt_403, "eGCIq1Ajrbw", "Funny line 😂")
    assert status == "unavailable"
    assert "youtube.force-ssl" in caplog.text
