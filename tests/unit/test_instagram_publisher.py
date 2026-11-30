"""Unit and security tests for official Instagram Graph API Reels Publisher & token auto-revival."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from pipeline import instagram_publisher, publisher
from pipeline.models import Beat, ProjectManifest, RightsRecord, Shot


def _make_valid_mp4(path: Path, payload_bytes: int = 128) -> Path:
    """Write a minimal valid ISO BMFF MP4 header (ftypisom) for file validation tests."""
    header = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isommp41"
    path.write_bytes(header + (b"\x00" * payload_bytes))
    return path


def _mock_response(status_code: int = 200, json_data: dict[str, Any] | None = None, text: str = "") -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_data if json_data is not None else {}
    resp.text = text
    resp.raise_for_status.return_value = None
    return resp


def test_resumable_reel_publish_flow_and_zero_token_in_urls(tmp_path: Path) -> None:
    """Verify full 4-step direct resumable Reels upload & enforce credentials NEVER enter URL query strings."""
    mp4 = _make_valid_mp4(tmp_path / "part1_final_short.mp4")
    secret_tok = "EAA_SUPER_SECRET_SYSTEM_USER_TOKEN_9999"
    captured_calls: list[tuple[str, str, dict[str, Any]]] = []

    def fake_get(url: str, **kwargs: Any) -> MagicMock:
        captured_calls.append(("GET", url, kwargs))
        if url.endswith("/17841400001234567"):
            return _mock_response(200, {"id": "17841400001234567", "username": "kiko_recaps"})
        if url.endswith("/17999900001111111"):
            # First poll IN_PROGRESS, second poll FINISHED
            polls = sum(1 for m, u, _ in captured_calls if m == "GET" and u.endswith("/17999900001111111"))
            code = "IN_PROGRESS" if polls == 1 else "FINISHED"
            return _mock_response(200, {"id": "17999900001111111", "status_code": code})
        if url.endswith("/18000000002222222"):
            return _mock_response(200, {"permalink": "https://www.instagram.com/reel/Cxyz12345/"})
        raise AssertionError(f"Unexpected GET URL: {url}")

    def fake_post(url: str, **kwargs: Any) -> MagicMock:
        captured_calls.append(("POST", url, kwargs))
        if url.endswith("/17841400001234567/media"):
            return _mock_response(
                200,
                {
                    "id": "17999900001111111",
                    "uri": "https://rupload.facebook.com/ig-api-upload/v22.0/17999900001111111",
                },
            )
        if url == "https://rupload.facebook.com/ig-api-upload/v22.0/17999900001111111":
            return _mock_response(200, {"success": True})
        if url.endswith("/17841400001234567/media_publish"):
            return _mock_response(200, {"id": "18000000002222222"})
        raise AssertionError(f"Unexpected POST URL: {url}")

    env = {
        "IG_USER_ID": "17841400001234567",
        "IG_ACCESS_TOKEN": secret_tok,
        "META_APP_ID": "",
        "META_APP_SECRET": "",
    }
    meta = {
        "title": "THESE TEENS WOKE UP THE FOREST",
        "description": "Kiko reacts live to Sprite Fright Part 1!",
        "hashtags": ["#SpriteFright", "#MovieRecap", "#AnimatedShorts"],
    }
    cfg = {"publishing": {"instagram": {"poll_interval_sec": 0.01, "poll_timeout_sec": 10.0}}}

    with (
        patch.dict(os.environ, env, clear=False),
        patch("pipeline.instagram_publisher.requests.get", side_effect=fake_get),
        patch("pipeline.instagram_publisher.requests.post", side_effect=fake_post),
        patch("pipeline.instagram_publisher.time.sleep", return_value=None),
    ):
        res = instagram_publisher.publish_instagram_reel(mp4, meta, cfg)

    assert res["status"] == "published"
    assert res["upload_mode"] == "resumable"
    assert res["media_id"] == "18000000002222222"
    assert res["permalink"] == "https://www.instagram.com/reel/Cxyz12345/"

    # Security check: token MUST NEVER appear in any URL or query params
    for _method, url, kwargs in captured_calls:
        assert secret_tok not in url
        assert secret_tok not in str(kwargs.get("params", ""))

    # Verify binary upload hit rupload.facebook.com with OAuth header + exact file_size
    rupload_calls = [c for c in captured_calls if "rupload.facebook.com" in c[1]]
    assert len(rupload_calls) == 1
    up_headers = rupload_calls[0][2]["headers"]
    assert up_headers["Authorization"] == f"OAuth {secret_tok}"
    assert up_headers["offset"] == "0"
    assert int(up_headers["file_size"]) == mp4.stat().st_size


def test_security_ssrf_and_input_validation(tmp_path: Path) -> None:
    """Reject untrusted hosts, plain HTTP, path-traversal IG_USER_ID, and non-MP4 files."""
    with pytest.raises(ValueError, match="untrusted host"):
        instagram_publisher._validate_meta_url("https://evil.example.com/ig-api-upload/123")
    with pytest.raises(ValueError, match="untrusted host"):
        instagram_publisher._validate_meta_url("http://graph.facebook.com/v22.0/me")
    with pytest.raises(ValueError, match="numeric"):
        instagram_publisher._validate_ig_user_id("../../me")
    with pytest.raises(ValueError, match="Invalid Meta Graph API version"):
        instagram_publisher._validate_api_version("v22.0/../../evil")

    fake_txt = tmp_path / "not_a_video.mp4"
    fake_txt.write_bytes(b"<!DOCTYPE html><html>not an mp4</html>")
    with pytest.raises(ValueError, match="magic-byte"):
        instagram_publisher._validate_mp4_file(fake_txt)


def test_security_rejects_malicious_rupload_uri_from_response(tmp_path: Path) -> None:
    """If an API response ever returns a non-Meta upload URI, refuse to stream bytes or auth headers."""
    mp4 = _make_valid_mp4(tmp_path / "reel.mp4")
    env = {
        "IG_USER_ID": "17841400001234567",
        "IG_ACCESS_TOKEN": "EAA_TOKEN_1234567890",
        "META_APP_ID": "",
        "META_APP_SECRET": "",
    }
    with (
        patch.dict(os.environ, env, clear=False),
        patch(
            "pipeline.instagram_publisher.requests.get",
            return_value=_mock_response(200, {"id": "17841400001234567", "username": "kiko"}),
        ),
        patch(
            "pipeline.instagram_publisher.requests.post",
            return_value=_mock_response(200, {"id": "17999900001111111", "uri": "https://attacker.tld/steal"}),
        ),
        pytest.raises(ValueError, match="untrusted host"),
    ):
        instagram_publisher.publish_instagram_reel(mp4, {"title": "Test", "description": "Desc"}, {})


def test_token_auto_revive_facebook_expiring_and_persist_stdin() -> None:
    """Expiring 60-day Facebook token auto-exchanges via POST body and persists via gh stdin (never argv)."""
    old_tok = "EAA_OLD_EXPIRING_TOKEN_111111"
    new_tok = "EAA_NEW_FRESH_60DAY_TOKEN_222222"
    app_sec = "META_SUPER_SECRET_333333"
    gh_pat = "github_pat_TEST_444444"
    soon_ts = int(time.time()) + (10 * 86400)  # 10 days left (< 20 day threshold)

    def fake_post(url: str, **kwargs: Any) -> MagicMock:
        if url.endswith("/debug_token"):
            assert old_tok not in url
            assert kwargs["data"]["method"] == "get"
            return _mock_response(200, {"data": {"is_valid": True, "expires_at": soon_ts, "type": "USER"}})
        if url.endswith("/oauth/access_token"):
            assert old_tok not in url
            assert app_sec not in url
            assert kwargs["data"]["grant_type"] == "fb_exchange_token"
            return _mock_response(200, {"access_token": new_tok, "expires_in": 5184000})
        if "api.telegram.org" in url:
            assert new_tok not in str(kwargs.get("json", ""))
            return _mock_response(200, {"ok": True})
        raise AssertionError(f"Unexpected POST: {url}")

    sub_ok = MagicMock(returncode=0, stdout="", stderr="")
    env = {
        "IG_ACCESS_TOKEN": old_tok,
        "META_APP_ID": "1234567890",
        "META_APP_SECRET": app_sec,
        "GITHUB_REPOSITORY": "iizzii/auto-recap-studio",
        "GH_SECRETS_PAT": gh_pat,
        "TELEGRAM_BOT_TOKEN": "123:tg_bot_tok",
        "TELEGRAM_CHAT_ID": "99999",
    }
    with (
        patch.dict(os.environ, env, clear=False),
        patch("pipeline.instagram_publisher.requests.post", side_effect=fake_post),
        patch("pipeline.instagram_publisher.shutil.which", return_value="/usr/bin/gh"),
        patch("pipeline.instagram_publisher.subprocess.run", return_value=sub_ok) as mock_run,
    ):
        active_tok, status = instagram_publisher.inspect_and_refresh_token(
            {"publishing": {"instagram": {"refresh_threshold_days": 20}}},
            auto_persist=True,
            notify_telegram=True,
        )

    assert active_tok == new_tok
    assert status["status"] == "healthy"
    assert status["refreshed"] is True
    assert status["persisted_to_github"] is True
    assert new_tok not in str(status)
    assert app_sec not in str(status)

    # Verify gh secret set received token strictly via stdin, NEVER in argv
    cmd_args = mock_run.call_args.args[0]
    assert new_tok not in " ".join(cmd_args)
    assert mock_run.call_args.kwargs["input"] == new_tok


def test_token_system_user_never_expiring_skips_refresh() -> None:
    """Never-expiring Meta System User tokens (expires_at=0) report healthy without unnecessary rotation."""
    env = {
        "IG_ACCESS_TOKEN": "EAA_NEVER_EXPIRING_SYSTEM_USER",
        "META_APP_ID": "1234567890",
        "META_APP_SECRET": "META_APP_SECRET_VAL",
    }
    with (
        patch.dict(os.environ, env, clear=False),
        patch(
            "pipeline.instagram_publisher.requests.post",
            return_value=_mock_response(200, {"data": {"is_valid": True, "expires_at": 0, "type": "SYSTEM_USER"}}),
        ),
    ):
        tok, status = instagram_publisher.inspect_and_refresh_token({}, force_refresh=True)

    assert tok == "EAA_NEVER_EXPIRING_SYSTEM_USER"
    assert status["status"] == "healthy"
    assert status["token_type"] == "system_user_never_expiring"
    assert status["refreshed"] is False
    assert status["expires_in_days"] is None


def test_token_instagram_login_refresh_uses_bearer_header() -> None:
    """Instagram Login tokens (IG...) refresh via graph.instagram.com with Authorization Bearer header."""
    ig_old = "IGQVJ_OLD_INSTAGRAM_TOKEN_12345"
    ig_new = "IGQVJ_NEW_INSTAGRAM_TOKEN_67890"
    seen_gets: list[tuple[str, dict[str, Any]]] = []

    def fake_get(url: str, **kwargs: Any) -> MagicMock:
        seen_gets.append((url, kwargs))
        if url.endswith("/me"):
            return _mock_response(200, {"id": "17841400001234567", "username": "kiko_recaps"})
        if url == "https://graph.instagram.com/refresh_access_token":
            assert kwargs["headers"]["Authorization"] == f"Bearer {ig_old}"
            assert ig_old not in url
            assert ig_old not in str(kwargs.get("params", ""))
            return _mock_response(200, {"access_token": ig_new, "expires_in": 5184000})
        raise AssertionError(f"Unexpected GET: {url}")

    with (
        patch.dict(os.environ, {"IG_ACCESS_TOKEN": ig_old, "GH_SECRETS_PAT": ""}, clear=False),
        patch("pipeline.instagram_publisher.requests.get", side_effect=fake_get),
    ):
        tok, status = instagram_publisher.inspect_and_refresh_token({}, force_refresh=True, auto_persist=False)

    assert tok == ig_new
    assert status["status"] == "healthy"
    assert status["api_host"] == "graph.instagram.com"
    assert status["refreshed"] is True


def test_publisher_routes_instagram_and_all_socials(tmp_path: Path) -> None:
    """publish_outputs routes 'instagram' and 'all_socials' targets cleanly."""
    mp4 = _make_valid_mp4(tmp_path / "final_short.mp4")
    rights = RightsRecord(
        work_title="Sprite Fright",
        creator="Blender Studio",
        year=2021,
        license="cc_by",
        source_page_url="https://studio.blender.org/films/sprite-fright/",
        commercial_use_allowed=True,
        derivatives_allowed=True,
        verified_by="test",
        verified_on="2026-11-29",
    )
    manifest = ProjectManifest(
        project_slug="sprite_fright",
        style="commentary",
        part_number=1,
        title="THESE TEENS WOKE UP THE FOREST",
        banner_text="THESE TEENS WOKE UP",
        description="Kiko reacts live!",
        hashtags=["#SpriteFright", "#MovieRecap"],
        source_title="Sprite Fright",
        attribution_block="Source: Sprite Fright (CC BY).",
        beats=[
            Beat(
                beat_id=1,
                narration="Hold up!",
                source_window_start_sec=0.0,
                source_window_end_sec=5.0,
                visual_cue="woods",
                mood="hook",
                kind="commentary",
            )
        ],
    )
    shots = [Shot(beat_id=1, shot_index=0, src_start_sec=0.0, src_end_sec=5.0, speed_factor=1.0, frames=150, match_score=8.0)]

    with (
        patch("pipeline.publisher.extract_thumbnail", return_value=tmp_path / "thumb.jpg"),
        patch(
            "pipeline.instagram_publisher.publish_instagram_reel",
            return_value={"status": "published", "media_id": "18001", "permalink": "https://instagram.com/reel/abc/"},
        ) as mock_ig,
        patch("pipeline.publisher._publish_youtube", return_value={"status": "uploaded", "video_id": "yt123"}) as mock_yt,
        patch("pipeline.publisher._publish_telegram", return_value={"status": "sent"}) as mock_tg,
    ):
        res_ig = publisher.publish_outputs(
            "sprite_fright", "instagram", mp4, mp4, manifest, rights, shots, tmp_path, tmp_path, {}
        )
        assert res_ig["instagram"]["status"] == "published"
        assert mock_ig.call_count == 1
        assert mock_yt.call_count == 0

        res_all = publisher.publish_outputs(
            "sprite_fright", "all_socials", mp4, mp4, manifest, rights, shots, tmp_path, tmp_path, {}
        )
        assert res_all["instagram"]["status"] == "published"
        assert res_all["youtube"]["status"] == "uploaded"
        assert res_all["telegram"]["status"] == "sent"
        assert mock_tg.call_count == 1


def test_wait_until_publish_time_ist_precision() -> None:
    """IST 19:00 publish gate sleeps exact remaining seconds within window and skips outside window."""
    import datetime as dt

    slept: list[float] = []
    # 13:15:00 UTC == 18:45:00 IST -> 14m45s (885s) before 18:59:45 IST (lead_sec=15)
    t_before = dt.datetime(2026, 11, 29, 13, 15, 0, tzinfo=dt.timezone.utc)
    waited = publisher.wait_until_publish_time_ist("19:00", lead_sec=15, now_utc=t_before, sleep_fn=slept.append)
    assert waited == 885.0
    assert slept == [885.0]

    # 13:31:00 UTC == 19:01:00 IST -> already past 19:00 IST, publish immediately
    slept.clear()
    t_after = dt.datetime(2026, 11, 29, 13, 31, 0, tzinfo=dt.timezone.utc)
    assert publisher.wait_until_publish_time_ist("19:00", lead_sec=15, now_utc=t_after, sleep_fn=slept.append) == 0.0
    assert slept == []

    # 08:30:00 UTC == 14:00:00 IST -> 5h away (>65m cap), skip wait on ad-hoc run
    t_early = dt.datetime(2026, 11, 29, 8, 30, 0, tzinfo=dt.timezone.utc)
    assert publisher.wait_until_publish_time_ist("19:00", lead_sec=15, now_utc=t_early, sleep_fn=slept.append) == 0.0
    assert slept == []


def test_auto_approve_daily_allows_public_and_enforces_cap(tmp_path: Path) -> None:
    """auto_approve_daily allows public YouTube without approval.json while enforcing weekly cap."""
    proj_dir = tmp_path / "projects" / "sprite_fright"
    proj_dir.mkdir(parents=True)
    cfg: dict[str, Any] = {"publishing": {"auto_approve_daily": True, "max_public_uploads_per_week": 14}}
    allowed, reason = publisher.check_public_approval(
        proj_dir, cfg, projects_root=tmp_path / "projects", queue_path=tmp_path / "queue.json"
    )
    assert allowed is True
    assert reason == "auto_approved"


def test_run_next_day_multipart_selects_part2_after_part1_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Publishing sprite_fright_p1 must NOT skip Day 2 sprite_fright_p2."""
    from typer.testing import CliRunner

    import main as main_mod
    from pipeline.models import CalendarSlot, HistoryRecord, PlatformStatus, PublishedHistory, ReleaseCalendar365

    monkeypatch.chdir(tmp_path)
    cal = ReleaseCalendar365(
        generated_at="2026-11-29T00:00:00Z",
        total_slots=2,
        slots=[
            CalendarSlot(
                day_number=1, slot_id="day_001_sprite_fright_p1", base_slug="sprite_fright",
                work_title="Sprite Fright", part_number=1, total_parts=3, source_provider="wikimedia_commons",
                license="cc_by", license_url="https://creativecommons.org/licenses/by/4.0/",
                source_page_url="https://example.com/sf.webm", video_url="https://example.com/sf.webm",
                attribution_text="CC-BY", duration_sec=629.0, editorial_score=95.0,
                viral_hook_angle="Part 1", pd_verified_by_human=True, status="published",
            ),
            CalendarSlot(
                day_number=2, slot_id="day_002_sprite_fright_p2", base_slug="sprite_fright",
                work_title="Sprite Fright", part_number=2, total_parts=3, source_provider="wikimedia_commons",
                license="cc_by", license_url="https://creativecommons.org/licenses/by/4.0/",
                source_page_url="https://example.com/sf.webm", video_url="https://example.com/sf.webm",
                attribution_text="CC-BY", duration_sec=629.0, editorial_score=95.0,
                viral_hook_angle="Part 2", pd_verified_by_human=True, status="scheduled",
            ),
        ],
    )
    (tmp_path / "release_calendar_365.json").write_text(cal.model_dump_json(), encoding="utf-8")
    hist = PublishedHistory(
        records=[
            HistoryRecord(
                slug="sprite_fright_p1",
                work_title="Sprite Fright (Part 1/3)",
                normalized_title="sprite fright part 1 3",
                platforms={"youtube": PlatformStatus(published=True, url="https://youtube.com/shorts/abc")},
            )
        ]
    )
    (tmp_path / "published_history.json").write_text(hist.model_dump_json(), encoding="utf-8")

    runner = CliRunner()
    res = runner.invoke(main_mod.app, ["run-next-day", "--dry-run"])
    assert res.exit_code == 0
    assert "Selected Day 2: Sprite Fright (Part 2/3)" in res.stdout


def test_github_release_staging_and_cleanup(tmp_path: Path) -> None:
    """upload_mode=github_release stages MP4 via gh release, passes HTTPS video_url, and deletes tag in finally."""
    mp4 = _make_valid_mp4(tmp_path / "part1_final_short.mp4")
    sub_ok = MagicMock(returncode=0, stdout="", stderr="")
    seen_posts: list[tuple[str, dict[str, Any]]] = []

    def fake_get(url: str, **kwargs: Any) -> MagicMock:
        if url.endswith("/17841400001234567"):
            return _mock_response(200, {"id": "17841400001234567", "username": "kikosreel"})
        if url.endswith("/17999900001111111"):
            return _mock_response(200, {"id": "17999900001111111", "status_code": "FINISHED"})
        if url.endswith("/18000000002222222"):
            return _mock_response(200, {"permalink": "https://www.instagram.com/reel/StagedOk123/"})
        raise AssertionError(f"Unexpected GET: {url}")

    def fake_post(url: str, **kwargs: Any) -> MagicMock:
        seen_posts.append((url, kwargs))
        if url.endswith("/17841400001234567/media"):
            assert kwargs["data"]["video_url"].startswith(
                "https://github.com/iizzii/auto-recap-studio/releases/download/ig-stage-"
            )
            assert "upload_type" not in kwargs["data"]
            return _mock_response(200, {"id": "17999900001111111"})
        if url.endswith("/17841400001234567/media_publish"):
            return _mock_response(200, {"id": "18000000002222222"})
        raise AssertionError(f"Unexpected POST: {url}")

    env = {
        "IG_USER_ID": "17841400001234567",
        "IG_ACCESS_TOKEN": "EAA_TEST_SYSTEM_USER_TOKEN_9999",
        "META_APP_ID": "",
        "META_APP_SECRET": "",
        "GITHUB_REPOSITORY": "iizzii/auto-recap-studio",
        "GH_TOKEN": "ghs_ephemeral_actions_token",
    }
    cfg = {"publishing": {"instagram": {"upload_mode": "github_release", "poll_interval_sec": 0.01}}}

    with (
        patch.dict(os.environ, env, clear=False),
        patch("pipeline.instagram_publisher.shutil.which", return_value="/usr/bin/gh"),
        patch("pipeline.instagram_publisher.subprocess.run", return_value=sub_ok) as mock_run,
        patch("pipeline.instagram_publisher.requests.get", side_effect=fake_get),
        patch("pipeline.instagram_publisher.requests.post", side_effect=fake_post),
    ):
        res = instagram_publisher.publish_instagram_reel(mp4, {"title": "Part 1", "description": "Desc"}, cfg)

    assert res["status"] == "published"
    assert res["upload_mode"] == "github_release_url"
    assert res["permalink"] == "https://www.instagram.com/reel/StagedOk123/"
    assert len(seen_posts) == 2
    # Verify BOTH create and delete --cleanup-tag were executed
    cmds = [call.args[0] for call in mock_run.call_args_list]
    assert any(c[:3] == ["gh", "release", "create"] for c in cmds)
    assert any(c[:3] == ["gh", "release", "delete"] and "--cleanup-tag" in c for c in cmds)


def test_viral_packager_fallback_and_ig_caption_routing() -> None:
    """Viral Engine 3.0 builds platform-tailored copy and IG caption honors custom hook without duplicating YT title."""
    from pipeline import viral_packager

    pkg = viral_packager.generate_viral_package(
        work_title="Sprite Fright",
        part=1,
        total_parts=3,
        headline="THESE TEENS WOKE UP THE FOREST",
        cliffhanger="The mushrooms just opened their eyes.",
        cues_text="- Who packs a cricket bat for a hike?",
        attribution_text="Sprite Fright (CC BY 4.0 Blender Studio)",
        genre="horror_comedy",
        config={},
        mock_llm=True,
    )
    assert "#shorts" in pkg.youtube_title.lower()
    assert "(Part 1/3)" in pkg.youtube_title
    assert "follow" in pkg.outro_spoken_cta.lower()
    assert "part 2" in pkg.outro_spoken_cta.lower()
    assert len(pkg.instagram_hashtags) == 5
    assert all(t.lower() not in ("#fyp", "#viral") for t in pkg.instagram_hashtags)

    ig_cap = instagram_publisher.build_instagram_caption(
        {
            "title": pkg.youtube_title,
            "instagram_caption": pkg.instagram_caption,
            "instagram_hashtags": ["#fyp", "#viral", *pkg.instagram_hashtags],
        },
        {},
    )
    assert pkg.youtube_title not in ig_cap
    assert pkg.instagram_hook_line in ig_cap
    assert "#fyp" not in ig_cap.lower()
    assert "#KikosReel" in ig_cap


def test_retire_youtube_video_falls_back_to_private_on_403() -> None:
    """retire_youtube_video validates ID and falls back to privacyStatus='private' if delete returns 403."""
    with pytest.raises(ValueError, match="Invalid YouTube video ID"):
        publisher.retire_youtube_video("../../evil")

    fake_yt = MagicMock()
    fake_yt.videos.return_value.delete.return_value.execute.side_effect = RuntimeError("HttpError 403 insufficientPermissions")
    fake_yt.videos.return_value.update.return_value.execute.return_value = {"id": "1G2WTDn98M4"}

    with patch("pipeline.publisher._build_youtube_client", return_value=fake_yt):
        res = publisher.retire_youtube_video("1G2WTDn98M4")

    assert res["status"] == "privated"
    assert res["video_id"] == "1G2WTDn98M4"
    fake_yt.videos.return_value.update.assert_called_once_with(
        part="status",
        body={"id": "1G2WTDn98M4", "status": {"privacyStatus": "private"}},
    )


def test_run_next_day_enforces_one_per_ist_day_cadence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live run-next-day skips cleanly if another reel was already published today in IST."""
    import datetime as dt
    from typer.testing import CliRunner

    import main as main_mod
    from pipeline.models import CalendarSlot, HistoryRecord, PlatformStatus, PublishedHistory, ReleaseCalendar365

    monkeypatch.chdir(tmp_path)
    cal = ReleaseCalendar365(
        generated_at="2026-11-29T00:00:00Z",
        total_slots=1,
        slots=[
            CalendarSlot(
                day_number=2, slot_id="day_002_sprite_fright_p2", base_slug="sprite_fright",
                work_title="Sprite Fright", part_number=2, total_parts=3, source_provider="wikimedia_commons",
                license="cc_by", license_url="https://creativecommons.org/licenses/by/4.0/",
                source_page_url="https://example.com/sf.webm", video_url="https://example.com/sf.webm",
                attribution_text="CC-BY", duration_sec=629.0, editorial_score=95.0,
                viral_hook_angle="Part 2", pd_verified_by_human=True, status="scheduled",
            ),
        ],
    )
    (tmp_path / "release_calendar_365.json").write_text(cal.model_dump_json(), encoding="utf-8")
    now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
    hist = PublishedHistory(
        records=[
            HistoryRecord(
                slug="sprite_fright_p1",
                work_title="Sprite Fright (Part 1/3)",
                normalized_title="sprite fright part 1 3",
                platforms={
                    "youtube": PlatformStatus(
                        published=True,
                        url="https://www.youtube.com/shorts/abc12345678",
                        published_at=now_iso,
                    )
                },
            )
        ]
    )
    (tmp_path / "published_history.json").write_text(hist.model_dump_json(), encoding="utf-8")

    runner = CliRunner()
    res = runner.invoke(main_mod.app, ["run-next-day", "--publish-target", "all_socials"])
    assert res.exit_code == 0
    assert "Already published today" in res.stdout


def test_has_explicit_follow_cta_guard() -> None:
    """Prevent double-spoken outro while ensuring legacy renders without Follow CTA get Kiko's spoken stinger."""
    import main as main_mod

    old_p1_cues = [{"text": "Oh no, the forest just woke up and Ellie is trapped!"}]
    assert main_mod._has_explicit_follow_cta(old_p1_cues, part=1, total_parts=3) is False

    new_p1_cues = [{"text": "The forest just woke up — hit follow for Part 2, dropping tomorrow!"}]
    assert main_mod._has_explicit_follow_cta(new_p1_cues, part=1, total_parts=3) is True


def test_viral_packager_omits_release_clock_time_and_never_overlays_over_kiko(tmp_path: Path) -> None:
    """Viral copy must ONLY say 'tomorrow' (never '7 PM' / 'IST'), protect Kiko headroom, and never overlay y=1216."""
    import numpy as np
    from PIL import Image

    from pipeline import chapter_commentator, viral_packager

    # 1. Sanitizer strips any release clock times while preserving story numbers
    assert (
        chapter_commentator.strip_release_clock_time(
            "Hit follow right now for Part 3! The ultimate final showdown drops tomorrow at 7 PM IST!"
        )
        == "Hit follow right now for Part 3! The ultimate final showdown drops tomorrow!"
    )
    assert (
        chapter_commentator.strip_release_clock_time("Hit follow for Part 2, dropping tomorrow at 7!")
        == "Hit follow for Part 2, dropping tomorrow!"
    )
    assert (
        chapter_commentator.strip_release_clock_time("He fought 7 mushrooms in 10 seconds!")
        == "He fought 7 mushrooms in 10 seconds!"
    )

    # 2. Generated ViralPackage copy (mid-series & finale) never contains clock times
    for part_no in (1, 2, 3):
        pkg = viral_packager.generate_viral_package(
            work_title="Sprite Fright",
            part=part_no,
            total_parts=3,
            headline="THE CUTE MUSHROOMS JUST SNAPPED",
            cliffhanger="The forest creatures swarm the bullies.",
            cues_text="- Who packs a cricket bat for a hike?",
            attribution_text="Sprite Fright (CC BY 4.0 Blender Studio)",
            genre="horror_comedy",
            config={},
            mock_llm=True,
        )
        all_copy = "\n".join(
            [
                pkg.youtube_title,
                pkg.youtube_description,
                pkg.instagram_hook_line,
                pkg.instagram_caption,
                pkg.pinned_comment,
                pkg.outro_spoken_cta,
            ]
        ).lower()
        assert "7 pm" not in all_copy
        assert "7pm" not in all_copy
        assert "at 7" not in all_copy
        assert "19:00" not in all_copy
        assert " ist" not in all_copy
        assert "tomorrow" in all_copy

    # 3. CTA card dim stays strictly above Kiko's pop-out headroom (y >= 1110 must be transparent)
    card_png = viral_packager._render_outro_cta_card_png(
        2, 3, "horror_comedy", tmp_path / "cta.png", protect_kiko_headroom=True
    )
    arr = np.array(Image.open(card_png).convert("RGBA"))
    assert int(arr[1110:, :, 3].max()) == 0

    # 4. enhance_reel_for_virality never overlays y=1216 on top of the composed video
    captured_cmds: list[list[str]] = []
    pkg_p2 = viral_packager.generate_viral_package(
        work_title="Sprite Fright",
        part=2,
        total_parts=3,
        headline="THE CUTE MUSHROOMS JUST SNAPPED",
        cliffhanger="The ambush escalates.",
        cues_text="- Wild twist!",
        attribution_text="CC BY",
        genre="horror_comedy",
        config={},
        mock_llm=True,
    )
    with (
        patch("pipeline.ffutil.duration", return_value=80.0),
        patch("pipeline.ffutil.run", side_effect=lambda cmd: captured_cmds.append(cmd)),
    ):
        viral_packager.enhance_reel_for_virality(
            tmp_path / "in.mp4",
            tmp_path / "out.mp4",
            tmp_path / "vw",
            part=2,
            total_parts=3,
            genre="horror_comedy",
            viral_pkg=pkg_p2,
            config={},
            append_spoken_outro=False,
            mock_tts=True,
        )
    joined_cmd = " ".join(captured_cmds[-1])
    assert "y=1216" not in joined_cmd
    assert "neon_progress_bar" not in joined_cmd


def test_is_within_ist_publish_window_6pm_blocks_overnight_drift() -> None:
    """6:00 PM IST window guard allows 16:35–22:00 IST and rejects 2:22 AM IST delayed crons."""
    import datetime as dt

    import yaml

    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    assert cfg["publishing"]["daily_publish_time_ist"] == "18:00"

    # 20:52 UTC == 02:22 IST (delayed GitHub cron) -> MUST reject
    t_2am = dt.datetime(2026, 11, 29, 20, 52, 0, tzinfo=dt.timezone.utc)
    ok_2am, _ = publisher.is_within_ist_publish_window("18:00", now_utc=t_2am)
    assert ok_2am is False

    # 11:04 UTC == 16:34 IST (86 min early) -> reject; 11:05 UTC == 16:35 IST (85 min early) -> allow
    t_too_early = dt.datetime(2026, 12, 1, 11, 4, 0, tzinfo=dt.timezone.utc)
    t_edge_early = dt.datetime(2026, 12, 1, 11, 5, 0, tzinfo=dt.timezone.utc)
    assert publisher.is_within_ist_publish_window("18:00", now_utc=t_too_early)[0] is False
    assert publisher.is_within_ist_publish_window("18:00", now_utc=t_edge_early)[0] is True

    # 11:23 UTC == 16:53 IST (primary cron) -> allowed & waits 61m (3660s) until 17:54:00 IST (lead_sec=360)
    t_primary = dt.datetime(2026, 12, 1, 11, 23, 0, tzinfo=dt.timezone.utc)
    assert publisher.is_within_ist_publish_window("18:00", now_utc=t_primary)[0] is True
    slept: list[float] = []
    waited = publisher.wait_until_publish_time_ist("18:00", lead_sec=360, now_utc=t_primary, sleep_fn=slept.append)
    assert waited == 3660.0
    assert slept == [3660.0]

    # 12:43 UTC == 18:13 IST (backup catch-up cron) -> allowed & publishes immediately
    t_backup = dt.datetime(2026, 12, 1, 12, 43, 0, tzinfo=dt.timezone.utc)
    assert publisher.is_within_ist_publish_window("18:00", now_utc=t_backup)[0] is True
    assert publisher.wait_until_publish_time_ist("18:00", lead_sec=360, now_utc=t_backup, sleep_fn=slept.append) == 0.0

    # 16:30 UTC == 22:00 IST (late boundary) -> allow; 16:31 UTC == 22:01 IST -> reject
    t_edge_late = dt.datetime(2026, 12, 1, 16, 30, 0, tzinfo=dt.timezone.utc)
    t_too_late = dt.datetime(2026, 12, 1, 16, 31, 0, tzinfo=dt.timezone.utc)
    assert publisher.is_within_ist_publish_window("18:00", now_utc=t_edge_late)[0] is True
    assert publisher.is_within_ist_publish_window("18:00", now_utc=t_too_late)[0] is False


def test_broadcast_day_ist_allows_today_6pm_after_early_morning_republish() -> None:
    """06:00 IST rollover ensures a 1:08 AM IST publish belongs to previous broadcast day, not blocking 6 PM IST."""
    import datetime as dt

    import main as main_mod
    from pipeline.models import HistoryRecord, PlatformStatus, PublishedHistory

    hist = PublishedHistory(
        records=[
            HistoryRecord(
                slug="sprite_fright_p3",
                work_title="Sprite Fright (Part 3/3)",
                normalized_title="sprite fright part 3 3",
                status="published_all",
                platforms={
                    # 2026-11-30T19:38:23Z == 2026-12-01 01:08:23 IST (before 06:00 IST rollover -> Nov 30 day!)
                    "youtube": PlatformStatus(published=True, published_at="2026-11-30T19:38:23+00:00"),
                    "instagram": PlatformStatus(published=True, published_at="2026-11-30T19:38:23+00:00"),
                },
            )
        ]
    )
    # 2026-12-01 16:53 IST (11:23 UTC) -> new broadcast day (Dec 1), so Part 3 at 01:08 AM IST MUST NOT block Day 4!
    t_dec01_primary = dt.datetime(2026, 12, 1, 11, 23, 0, tzinfo=dt.timezone.utc)
    assert main_mod._published_today_ist(hist, now_utc=t_dec01_primary) == []

    # Once Day 4 publishes at 2026-12-01 18:00 IST (12:30 UTC), backup cron at 18:13 IST MUST see it and skip!
    hist.records.append(
        HistoryRecord(
            slug="big_buck_bunny_p1",
            work_title="Big Buck Bunny (Part 1/2)",
            normalized_title="big buck bunny part 1 2",
            status="published_all",
            platforms={
                "youtube": PlatformStatus(published=True, published_at="2026-12-01T12:30:02+00:00"),
                "instagram": PlatformStatus(published=True, published_at="2026-12-01T12:30:02+00:00"),
            },
        )
    )
    t_dec01_backup = dt.datetime(2026, 12, 1, 12, 43, 0, tzinfo=dt.timezone.utc)
    assert main_mod._published_today_ist(hist, now_utc=t_dec01_backup) == ["big_buck_bunny_p1"]

    # Next day 2026-12-02 16:53 IST (11:23 UTC) -> clean new broadcast day for Day 5!
    t_dec02_primary = dt.datetime(2026, 12, 2, 11, 23, 0, tzinfo=dt.timezone.utc)
    assert main_mod._published_today_ist(hist, now_utc=t_dec02_primary) == []


def test_compute_ist_publish_at_utc_and_youtube_schedule_plus_fallback(tmp_path: Path) -> None:
    """Verify exact 18:00:00 IST UTC scheduling, YouTube publishAt payload, and automatic fallback."""
    import datetime as dt

    # 17:54:00 IST (12:24:00 UTC) -> 6 min ahead -> valid publishAt 12:30:00Z
    t_pre = dt.datetime(2026, 12, 1, 12, 24, 0, tzinfo=dt.timezone.utc)
    assert publisher.compute_ist_publish_at_utc("18:00", now_utc=t_pre) == "2026-12-01T12:30:00Z"

    # 17:59:00 IST (60s < 90s min_lead_sec) -> None; 18:01:00 IST (past) -> None
    t_close = dt.datetime(2026, 12, 1, 12, 29, 0, tzinfo=dt.timezone.utc)
    t_past = dt.datetime(2026, 12, 1, 12, 31, 0, tzinfo=dt.timezone.utc)
    assert publisher.compute_ist_publish_at_utc("18:00", now_utc=t_close) is None
    assert publisher.compute_ist_publish_at_utc("18:00", now_utc=t_past) is None

    mp4 = _make_valid_mp4(tmp_path / "reel.mp4")
    thumb = tmp_path / "thumb.jpg"
    thumb.write_bytes(b"")
    meta = {
        "title": "Big Buck Bunny Chaos",
        "description": "Test desc",
        "hashtags": ["#Shorts"],
        "pinned_comment": "Was the bunny justified?",
    }

    # Case 1: publishAt succeeds -> uploads private+publishAt and defers first comment
    fake_yt = MagicMock()
    inserted_bodies: list[dict[str, Any]] = []

    def _insert_ok(**kwargs: Any) -> MagicMock:
        inserted_bodies.append(kwargs["body"])
        m = MagicMock()
        m.execute.return_value = {"id": "ytSched001", "status": {"privacyStatus": "private"}}
        return m

    fake_yt.videos.return_value.insert.side_effect = _insert_ok
    with (
        patch("pipeline.publisher._build_youtube_client", return_value=fake_yt),
        patch("googleapiclient.http.MediaFileUpload", return_value=MagicMock()),
    ):
        res = publisher._publish_youtube(
            mp4, thumb, meta, "public", {}, publish_at_utc="2026-12-01T12:30:00Z"
        )
    assert res["status"] == "uploaded"
    assert res["scheduled_publish_at"] == "2026-12-01T12:30:00Z"
    assert res["first_comment_status"] == "deferred_until_publish_at"
    assert inserted_bodies[0]["status"]["privacyStatus"] == "private"
    assert inserted_bodies[0]["status"]["publishAt"] == "2026-12-01T12:30:00Z"

    # Case 2: publishAt rejected by API -> cleanly falls back to immediate public upload + posts comment
    fake_yt_fb = MagicMock()
    fb_bodies: list[dict[str, Any]] = []

    def _insert_fb(**kwargs: Any) -> MagicMock:
        fb_bodies.append(dict(kwargs["body"]["status"]))
        m = MagicMock()
        if len(fb_bodies) == 1:
            m.execute.side_effect = RuntimeError("publishAt invalid")
        else:
            m.execute.return_value = {"id": "ytPub002", "status": {"privacyStatus": "public"}}
        return m

    fake_yt_fb.videos.return_value.insert.side_effect = _insert_fb
    fake_yt_fb.commentThreads.return_value.insert.return_value.execute.return_value = {"id": "c1"}
    with (
        patch("pipeline.publisher._build_youtube_client", return_value=fake_yt_fb),
        patch("googleapiclient.http.MediaFileUpload", return_value=MagicMock()),
    ):
        res_fb = publisher._publish_youtube(
            mp4, thumb, meta, "public", {}, publish_at_utc="2026-12-01T12:30:00Z"
        )
    assert res_fb["status"] == "uploaded"
    assert "scheduled_publish_at" not in res_fb
    assert res_fb["privacy"] == "public"
    assert res_fb["first_comment_status"] == "posted"
    assert fb_bodies[0]["publishAt"] == "2026-12-01T12:30:00Z"
    assert "publishAt" not in fb_bodies[1]
    assert fb_bodies[1]["privacyStatus"] == "public"


def test_instagram_before_publish_hook_runs_after_finished_and_before_media_publish(tmp_path: Path) -> None:
    """Precision publish hook must fire strictly AFTER container polling finishes and BEFORE media_publish."""
    mp4 = _make_valid_mp4(tmp_path / "reel.mp4")
    events: list[str] = []

    def fake_get(url: str, **kwargs: Any) -> MagicMock:
        if url.endswith("/17841400001234567"):
            return _mock_response(200, {"id": "17841400001234567"})
        if url.endswith("/17999900001111111"):
            events.append("poll_finished")
            return _mock_response(200, {"status_code": "FINISHED"})
        if url.endswith("/18000000009999999"):
            return _mock_response(200, {"permalink": "https://www.instagram.com/reel/Exact6PM/"})
        raise AssertionError(f"Unexpected GET {url}")

    def fake_post(url: str, **kwargs: Any) -> MagicMock:
        if url.endswith("/media"):
            events.append("create_container")
            return _mock_response(200, {"id": "17999900001111111"})
        if url.endswith("/media_publish"):
            events.append("media_publish")
            return _mock_response(200, {"id": "18000000009999999"})
        raise AssertionError(f"Unexpected POST {url}")

    env = {"IG_USER_ID": "17841400001234567", "IG_ACCESS_TOKEN": "EAA_VALID_TOKEN_XYZ"}
    with (
        patch.dict(os.environ, env, clear=False),
        patch("pipeline.instagram_publisher._prepare_meta_strict_mp4", return_value=(mp4, False)),
        patch("pipeline.instagram_publisher.requests.get", side_effect=fake_get),
        patch("pipeline.instagram_publisher.requests.post", side_effect=fake_post),
    ):
        res = instagram_publisher.publish_instagram_reel(
            mp4,
            {"title": "Test", "description": "Desc", "hashtags": ["#Reels"]},
            {"publishing": {"instagram": {"upload_mode": "url", "poll_interval_sec": 0.01}}},
            r2_url="https://cdn.example.com/reel.mp4",
            before_publish_hook=lambda: events.append("wait_until_18_00_00_ist"),
        )
    assert res["status"] == "published"
    assert events == ["create_container", "poll_finished", "wait_until_18_00_00_ist", "media_publish"]
