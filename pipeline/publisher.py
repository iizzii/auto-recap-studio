"""Zero-local delivery publisher (Artifact, Telegram, R2, YouTube, Instagram Reels) with approval gate."""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import boto3
import cv2
import requests

from pipeline import ffutil, instagram_publisher
from pipeline.models import ApprovalRecord, ProjectManifest, QueueFile, RightsRecord, Shot

log = logging.getLogger(__name__)

_EXIT_CODE_ALL_PUBLISH_FAILED = 9
_IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
_YT_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,20}$")


def wait_until_publish_time_ist(
    target_hhmm: str = "18:00",
    *,
    lead_sec: int = 15,
    max_wait_sec: int = 5100,
    now_utc: dt.datetime | None = None,
    sleep_fn: Any = None,
) -> float:
    """Sleep until *target_hhmm* IST (minus *lead_sec* upload buffer) if within *max_wait_sec*.

    Returns the number of seconds slept. Never sleeps if already at/past the target
    window or if the target is more than *max_wait_sec* away (e.g. ad-hoc daytime trigger).
    """
    raw = target_hhmm.strip()
    if not raw or ":" not in raw:
        return 0.0
    parts = raw.split(":", 1)
    hour, minute = int(parts[0]), int(parts[1])
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Invalid IST time format: {target_hhmm!r} (expected HH:MM)")

    cur_utc = now_utc or dt.datetime.now(dt.timezone.utc)
    if cur_utc.tzinfo is None:
        cur_utc = cur_utc.replace(tzinfo=dt.timezone.utc)
    cur_ist = cur_utc.astimezone(_IST)
    target_ist = cur_ist.replace(hour=hour, minute=minute, second=0, microsecond=0) - dt.timedelta(
        seconds=max(0, lead_sec)
    )
    remaining = (target_ist.astimezone(dt.timezone.utc) - cur_utc).total_seconds()
    if remaining <= 0:
        log.info(
            "Publish gate: current IST time %s is already at/past target %s IST; publishing immediately.",
            cur_ist.strftime("%H:%M:%S"),
            raw,
        )
        return 0.0
    if remaining > max_wait_sec:
        log.info(
            "Publish gate: target %s IST is %.1f min away (> %.1f min cap); skipping wait.",
            raw,
            remaining / 60.0,
            max_wait_sec / 60.0,
        )
        return 0.0

    log.info(
        "Publish gate: waiting %.1fs until %s IST (lead=%ds) before going live...",
        remaining,
        raw,
        lead_sec,
    )
    (sleep_fn or time.sleep)(remaining)
    return remaining


def compute_ist_publish_at_utc(
    target_hhmm: str = "18:00",
    *,
    min_lead_sec: int = 90,
    max_lead_sec: int = 10800,
    now_utc: dt.datetime | None = None,
) -> str | None:
    """Return RFC 3339 UTC timestamp for today's *target_hhmm* IST if within ``[min_lead_sec, max_lead_sec]`` ahead.

    Used to lock YouTube Data API v3 ``status.publishAt`` to the exact second (e.g. ``18:00:00 IST``)
    when uploading ahead of the target slot.
    """
    raw = target_hhmm.strip()
    if not raw or ":" not in raw:
        return None
    parts = raw.split(":", 1)
    hour, minute = int(parts[0]), int(parts[1])
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Invalid IST time format: {target_hhmm!r} (expected HH:MM)")

    cur_utc = now_utc or dt.datetime.now(dt.timezone.utc)
    if cur_utc.tzinfo is None:
        cur_utc = cur_utc.replace(tzinfo=dt.timezone.utc)
    cur_ist = cur_utc.astimezone(_IST)
    target_ist = cur_ist.replace(hour=hour, minute=minute, second=0, microsecond=0)
    target_utc = target_ist.astimezone(dt.timezone.utc)
    remaining = (target_utc - cur_utc).total_seconds()
    if float(min_lead_sec) <= remaining <= float(max_lead_sec):
        return target_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    return None


def is_within_ist_publish_window(
    target_hhmm: str = "18:00",
    *,
    early_margin_min: int = 85,
    late_margin_min: int = 240,
    now_utc: dt.datetime | None = None,
) -> tuple[bool, str]:
    """Return ``(allowed, reason)`` for whether current IST time is inside the target publish window.

    Prevents delayed GitHub Actions cron triggers (e.g. an 8-hour backlog firing at 2 AM IST)
    from bypassing ``wait_until_publish_time_ist`` and publishing overnight.
    """
    raw = target_hhmm.strip()
    if not raw or ":" not in raw:
        return True, "no target IST time configured"
    parts = raw.split(":", 1)
    hour, minute = int(parts[0]), int(parts[1])
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Invalid IST time format: {target_hhmm!r} (expected HH:MM)")

    cur_utc = now_utc or dt.datetime.now(dt.timezone.utc)
    if cur_utc.tzinfo is None:
        cur_utc = cur_utc.replace(tzinfo=dt.timezone.utc)
    cur_ist = cur_utc.astimezone(_IST)

    cur_min = cur_ist.hour * 60 + cur_ist.minute + cur_ist.second / 60.0
    target_min = float(hour * 60 + minute)
    # Shortest signed delta in minutes across midnight wrap: [-720, +720)
    diff_min = (cur_min - target_min + 720.0) % 1440.0 - 720.0

    start_min = int((target_min - early_margin_min) % 1440)
    end_min = int((target_min + late_margin_min) % 1440)
    win_str = f"{start_min // 60:02d}:{start_min % 60:02d}-{end_min // 60:02d}:{end_min % 60:02d} IST"
    cur_str = cur_ist.strftime("%H:%M:%S IST")

    if (-float(early_margin_min)) <= diff_min <= float(late_margin_min):
        return True, f"{cur_str} is inside {win_str} (target {raw} IST)"
    return False, f"{cur_str} is outside {win_str} (target {raw} IST)"


def extract_thumbnail(source_path: Path, shots: list[Shot], out_jpg: Path) -> Path:
    """Save the highest-scoring Beat 1 frame as ``thumbnail.jpg``."""
    b1_shots = [s for s in shots if s.beat_id == 1]
    best = max(
        b1_shots or shots,
        key=lambda s: s.match_score if s.match_score is not None else 0.0,
    )
    mid_ms = ((best.src_start_sec + best.src_end_sec) * 0.5) * 1000.0
    cap = cv2.VideoCapture(str(source_path))
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, mid_ms)
        ret, frame = cap.read()
        if ret:
            cv2.imwrite(str(out_jpg), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            return out_jpg
    finally:
        cap.release()
    out_jpg.write_bytes(b"")
    return out_jpg


def count_weekly_public_uploads(projects_root: Path, queue_path: Path) -> int:
    """Count public YouTube uploads completed in the last 7 days."""
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=7)
    count = 0

    if projects_root.exists():
        for report_file in projects_root.glob("*/run_report.json"):
            try:
                data = json.loads(report_file.read_text(encoding="utf-8"))
                yt = data.get("publish_results", {}).get("youtube", {})
                if yt.get("privacy") == "public" and yt.get("uploaded_at"):
                    ts = dt.datetime.fromisoformat(yt["uploaded_at"])
                    if ts >= cutoff:
                        count += 1
            except Exception:
                continue

    if queue_path.exists():
        try:
            q = QueueFile(**json.loads(queue_path.read_text(encoding="utf-8")))
            for item in q.items:
                if item.status == "done" and item.publish_target == "youtube_public" and item.completed_on:
                    ts = dt.datetime.fromisoformat(item.completed_on)
                    if ts.tzinfo is None:
                        ts = ts.replace(tzinfo=dt.timezone.utc)
                    if ts >= cutoff:
                        count += 1
        except Exception:
            pass
    return count


def check_public_approval(
    project_dir: Path,
    config: dict[str, Any],
    *,
    projects_root: Path = Path("projects"),
    queue_path: Path = Path("queue.json"),
) -> tuple[bool, str]:
    """Return ``(allowed, reason)`` for public YouTube publishing."""
    pub_cfg = config.get("publishing", {})
    auto_approve = bool(pub_cfg.get("auto_approve_daily", False))

    if not auto_approve:
        approval_path = project_dir / "approval.json"
        if not approval_path.exists():
            return False, "approval.json missing"
        approval = ApprovalRecord(**json.loads(approval_path.read_text(encoding="utf-8")))
        if not approval.approved:
            return False, "approval.json has approved=false"

    max_per_week = int(pub_cfg.get("max_public_uploads_per_week", 3))
    recent = count_weekly_public_uploads(projects_root, queue_path)
    if recent >= max_per_week:
        return False, f"weekly public upload cap reached ({recent}/{max_per_week})"
    return True, "auto_approved" if auto_approve else "approved"


def build_metadata(
    manifest: ProjectManifest,
    rights: RightsRecord,
    out_dir: Path,
) -> dict[str, Any]:
    """Build ``metadata.json`` with mandatory attribution and synthetic media disclosure."""
    full_desc = (
        f"{manifest.description.strip()}\n\n"
        f"{manifest.attribution_block.strip()}\n"
        "Narration generated with text-to-speech."
    )
    meta = {
        "title": manifest.title,
        "description": full_desc,
        "hashtags": manifest.hashtags,
        "source_title": rights.work_title,
        "license": rights.license,
        "attribution_block": manifest.attribution_block,
        "contains_synthetic_media": True,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def _publish_telegram(
    final_mp4: Path,
    thumb_jpg: Path,
    meta: dict[str, Any],
    config: dict[str, Any],
    r2_url: str | None = None,
) -> dict[str, Any]:
    """Send thumbnail + caption and video (if <= max_video_mb) to Telegram."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return {"status": "skipped", "reason": "TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID missing"}

    max_mb = float(config.get("publishing", {}).get("telegram", {}).get("max_video_mb", 50))
    base = f"https://api.telegram.org/bot{token}"
    clean_tg_desc = instagram_publisher.strip_license_and_source_links(str(meta.get("description") or ""))
    caption = f"{meta['title']}\n\n{clean_tg_desc[:700]}"
    if r2_url:
        caption += f"\n\nDownload: {r2_url}"

    if thumb_jpg.exists() and thumb_jpg.stat().st_size > 0:
        with thumb_jpg.open("rb") as fh:
            r = requests.post(
                f"{base}/sendPhoto",
                data={"chat_id": chat_id, "caption": caption[:1024]},
                files={"photo": fh},
                timeout=60,
            )
            r.raise_for_status()

    gh_server = os.environ.get("GITHUB_SERVER_URL", "https://github.com").strip()
    gh_repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    gh_run_id = os.environ.get("GITHUB_RUN_ID", "").strip()
    gh_run_url = (
        f"{gh_server}/{gh_repo}/actions/runs/{gh_run_id}"
        if gh_repo and gh_run_id
        else ""
    )

    size_mb = final_mp4.stat().st_size / (1024 * 1024)
    orig_size_mb = size_mb
    upload_mp4 = final_mp4
    if size_mb > max_mb:
        # Re-encode a Telegram-sized copy targeting ~88% of max_mb so sendVideo succeeds
        dur = max(1.0, ffutil.duration(final_mp4))
        target_total_kbps = int(((max_mb * 0.88) * 8 * 1024) / dur)
        audio_kbps = 128
        video_kbps = max(400, target_total_kbps - audio_kbps)
        tg_copy = final_mp4.parent.parent / "telegram_upload.mp4"
        ffutil.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(final_mp4),
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-b:v",
                f"{video_kbps}k",
                "-maxrate",
                f"{int(video_kbps * 1.15)}k",
                "-bufsize",
                f"{video_kbps * 2}k",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                f"{audio_kbps}k",
                "-movflags",
                "+faststart",
                str(tg_copy),
            ]
        )
        if tg_copy.exists() and tg_copy.stat().st_size / (1024 * 1024) <= max_mb:
            upload_mp4 = tg_copy
            size_mb = upload_mp4.stat().st_size / (1024 * 1024)

    if size_mb <= max_mb:
        vid_caption = meta["title"]
        if orig_size_mb > max_mb and gh_run_url:
            vid_caption = f"{meta['title']}\n\nFull quality ({orig_size_mb:.1f} MB) on GitHub:\n{gh_run_url}"
        try:
            with upload_mp4.open("rb") as fh:
                r = requests.post(
                    f"{base}/sendVideo",
                    data={"chat_id": chat_id, "caption": vid_caption[:1024]},
                    files={"video": fh},
                    timeout=180,
                )
                r.raise_for_status()
            res_dict: dict[str, Any] = {"status": "sent", "video_mb": round(size_mb, 2)}
            if gh_run_url:
                res_dict["github_url"] = gh_run_url
            return res_dict
        except requests.RequestException as exc:
            log.warning("Telegram sendVideo failed (%s); falling back to GitHub download link.", exc)

    fallback_msg = f"Video is {orig_size_mb:.1f} MB (> {max_mb} MB Telegram limit)."
    if gh_run_url:
        fallback_msg += f"\n\nDownload from GitHub Actions Artifacts:\n{gh_run_url}"
    if r2_url:
        fallback_msg += f"\n\nDirect Download: {r2_url}"
    requests.post(
        f"{base}/sendMessage",
        json={"chat_id": chat_id, "text": fallback_msg},
        timeout=30,
    ).raise_for_status()
    out: dict[str, Any] = {"status": "notice_sent", "video_mb": round(orig_size_mb, 2)}
    if gh_run_url:
        out["github_url"] = gh_run_url
    return out


def _publish_r2(
    final_mp4: Path,
    slug: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Upload ``final_short.mp4`` to Cloudflare R2 / S3 and return presigned URL."""
    endpoint = os.environ.get("R2_ENDPOINT_URL", "").strip()
    key_id = os.environ.get("R2_ACCESS_KEY_ID", "").strip()
    secret = os.environ.get("R2_SECRET_ACCESS_KEY", "").strip()
    bucket = os.environ.get("R2_OUTPUT_BUCKET", "").strip()
    if not all([endpoint, key_id, secret, bucket]):
        return {"status": "skipped", "reason": "R2 credentials missing"}

    days = int(config.get("publishing", {}).get("r2", {}).get("presign_days", 7))
    client = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=key_id,
        aws_secret_access_key=secret,
    )
    object_key = f"recaps/{slug}/{final_mp4.name}"
    client.upload_file(str(final_mp4), bucket, object_key)
    url = client.generate_presigned_url(
        "get_object",
        Params={"Bucket": bucket, "Key": object_key},
        ExpiresIn=days * 86400,
    )
    return {"status": "uploaded", "url": url, "expires_days": days}


def _build_youtube_client() -> Any | None:
    """Build authenticated YouTube Data API v3 client from OAuth environment secrets."""
    cid = os.environ.get("YT_CLIENT_ID", "").strip()
    csec = os.environ.get("YT_CLIENT_SECRET", "").strip()
    rtok = os.environ.get("YT_REFRESH_TOKEN", "").strip()
    if not all([cid, csec, rtok]):
        return None

    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build

    creds = Credentials(
        token=None,
        refresh_token=rtok,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=cid,
        client_secret=csec,
    )
    return build("youtube", "v3", credentials=creds)


def retire_youtube_video(video_id: str) -> dict[str, Any]:
    """Delete an older YouTube upload, gracefully falling back to private if OAuth lacks delete scope."""
    vid = str(video_id or "").strip()
    if not vid:
        return {"status": "skipped", "reason": "empty video_id"}
    if not _YT_VIDEO_ID_RE.match(vid):
        raise ValueError(f"Invalid YouTube video ID format: {vid!r}")

    yt = _build_youtube_client()
    if yt is None:
        return {"status": "skipped", "video_id": vid, "reason": "YouTube OAuth secrets missing"}

    try:
        yt.videos().delete(id=vid).execute()
        log.info("Deleted previous YouTube video %s.", vid)
        return {"status": "deleted", "video_id": vid}
    except Exception as del_exc:
        del_msg = str(del_exc)
        if "404" in del_msg or "videoNotFound" in del_msg:
            log.info("Previous YouTube video %s is already deleted/not found.", vid)
            return {"status": "already_gone", "video_id": vid}
        log.warning(
            "YouTube videos.delete(%s) unavailable (%s); falling back to privacyStatus='private'...",
            vid,
            del_msg[:180],
        )
        try:
            yt.videos().update(
                part="status",
                body={"id": vid, "status": {"privacyStatus": "private"}},
            ).execute()
            log.info("Privated previous YouTube video %s cleanly.", vid)
            return {"status": "privated", "video_id": vid}
        except Exception as upd_exc:
            log.warning("Could not private YouTube video %s: %s", vid, str(upd_exc)[:180])
            return {"status": "failed", "video_id": vid, "error": str(upd_exc)[:200]}


def _post_youtube_first_comment(yt: Any, video_id: str, pinned_comment: str) -> str:
    """Post the crisp, funny first comment on a public YouTube video (no URLs/license text)."""
    clean_comment = instagram_publisher.sanitize_first_comment(pinned_comment)
    if not video_id or not clean_comment:
        return "skipped"
    client = yt or _build_youtube_client()
    if client is None:
        return "skipped"
    try:
        client.commentThreads().insert(
            part="snippet",
            body={
                "snippet": {
                    "videoId": video_id,
                    "topLevelComment": {
                        "snippet": {"textOriginal": clean_comment[:10000]},
                    },
                }
            },
        ).execute()
        log.info("Posted viral debate-starter first comment on YouTube video %s.", video_id)
        return "posted"
    except Exception as exc:
        err_str = str(exc)[:180]
        hint = (
            " — re-mint YT_REFRESH_TOKEN with scope `https://www.googleapis.com/auth/youtube.force-ssl`"
            if ("403" in err_str or "insufficient" in err_str.lower() or "scope" in err_str.lower())
            else ""
        )
        log.warning("YouTube first comment skipped (%s%s); video uploaded cleanly.", err_str, hint)
        return "unavailable"


def _publish_youtube(
    final_mp4: Path,
    thumb_jpg: Path,
    meta: dict[str, Any],
    privacy: str,
    config: dict[str, Any],
    *,
    publish_at_utc: str | None = None,
) -> dict[str, Any]:
    """Upload video to YouTube Data API v3 using refresh-token OAuth (with optional native publishAt)."""
    yt = _build_youtube_client()
    if yt is None:
        return {"status": "skipped", "reason": "YouTube OAuth secrets missing"}

    from googleapiclient.http import MediaFileUpload

    yt_cfg = config.get("publishing", {}).get("youtube", {})
    raw_tags = meta.get("youtube_tags") or [t.lstrip("#") for t in meta.get("hashtags", [])]
    clean_tags: list[str] = []
    seen_tags: set[str] = set()
    counted_len = 0
    for raw_t in raw_tags:
        tag = str(raw_t).lstrip("#").replace(",", " ").replace("<", "").replace(">", "").strip()
        if not tag or tag.lower() in seen_tags:
            continue
        # YouTube counts multi-word tags with surrounding quotes plus comma separators (500-char max).
        entry_len = len(tag) + (2 if " " in tag else 0) + (1 if clean_tags else 0)
        if counted_len + entry_len > 480:
            continue
        seen_tags.add(tag.lower())
        clean_tags.append(tag)
        counted_len += entry_len
        if len(clean_tags) >= 30:
            break
    default_lang = str(yt_cfg.get("default_language", "en") or "en").strip()
    use_publish_at = bool(publish_at_utc) and privacy == "public"
    status_payload: dict[str, Any] = {
        "privacyStatus": "private" if use_publish_at else privacy,
        "containsSyntheticMedia": True,
    }
    if use_publish_at:
        status_payload["publishAt"] = str(publish_at_utc)

    clean_desc = instagram_publisher.strip_license_and_source_links(str(meta.get("description") or ""))
    body = {
        "snippet": {
            "title": meta["title"][:100],
            "description": clean_desc[:5000],
            "tags": clean_tags,
            "categoryId": str(yt_cfg.get("category_id", "1")),
            "defaultLanguage": default_lang,
            "defaultAudioLanguage": default_lang,
        },
        "status": status_payload,
    }
    scheduled_publish_at: str | None = str(publish_at_utc) if use_publish_at else None
    try:
        media = MediaFileUpload(str(final_mp4), mimetype="video/mp4", resumable=True)
        resp = yt.videos().insert(part="snippet,status", body=body, media_body=media).execute()
    except Exception as exc:
        if not use_publish_at:
            raise
        log.warning(
            "YouTube scheduled publishAt=%s rejected (%s); falling back to immediate public upload.",
            publish_at_utc,
            str(exc)[:180],
        )
        scheduled_publish_at = None
        body["status"] = {"privacyStatus": privacy, "containsSyntheticMedia": True}
        media = MediaFileUpload(str(final_mp4), mimetype="video/mp4", resumable=True)
        resp = yt.videos().insert(part="snippet,status", body=body, media_body=media).execute()

    vid_id = resp.get("id")
    actual_privacy = resp.get("status", {}).get("privacyStatus", privacy)
    if scheduled_publish_at:
        log.info(
            "Scheduled YouTube Short %s for exact server-side release at %s.",
            vid_id,
            scheduled_publish_at,
        )
    elif privacy == "public" and actual_privacy != "public":
        log.warning(
            "YouTube forced upload %s to '%s' (unverified API project restriction).",
            vid_id,
            actual_privacy,
        )

    if vid_id and thumb_jpg.exists() and thumb_jpg.stat().st_size > 0:
        try:
            yt.thumbnails().set(
                videoId=vid_id,
                media_body=MediaFileUpload(str(thumb_jpg), mimetype="image/jpeg"),
            ).execute()
        except Exception as exc:
            log.warning("Thumbnail upload failed: %s", exc)

    first_comment_status = "skipped"
    pinned_comment = str(meta.get("pinned_comment") or "").strip()
    if scheduled_publish_at and vid_id and pinned_comment:
        first_comment_status = "deferred_until_publish_at"
    elif vid_id and pinned_comment and actual_privacy == "public":
        first_comment_status = _post_youtube_first_comment(yt, vid_id, pinned_comment)

    result: dict[str, Any] = {
        "status": "uploaded",
        "video_id": vid_id,
        "privacy": "scheduled_public" if scheduled_publish_at else actual_privacy,
        "requested_privacy": privacy,
        "first_comment_status": first_comment_status,
        "uploaded_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    if scheduled_publish_at:
        result["scheduled_publish_at"] = scheduled_publish_at
    return result


def _extract_frame_jpg(video_path: Path, out_jpg: Path, at_sec: float = 1.5) -> Path:
    """Extract a crisp JPEG thumbnail frame from an already-rendered MP4."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, at_sec) * 1000.0)
        ret, frame = cap.read()
        if ret:
            cv2.imwrite(str(out_jpg), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            return out_jpg
    finally:
        cap.release()
    out_jpg.write_bytes(b"")
    return out_jpg


def _deliver_targets(
    slug: str,
    publish_target: str,
    final_mp4: Path,
    thumb_jpg: Path,
    meta: dict[str, Any],
    project_dir: Path,
    config: dict[str, Any],
    *,
    wait_ist_time: str = "",
) -> dict[str, Any]:
    """Deliver a rendered MP4 + metadata to requested targets with synchronized IST release."""
    if publish_target == "artifact_only":
        return {"artifact": {"status": "ready", "path": str(final_mp4)}}

    targets: list[str]
    if publish_target == "all_private":
        targets = ["r2_link", "telegram", "youtube_private"]
    elif publish_target == "youtube_and_instagram":
        targets = ["youtube_private", "instagram", "telegram"]
    elif publish_target == "all_socials":
        targets = ["youtube_public", "instagram", "telegram"]
    else:
        targets = [publish_target]

    # Precision daily publish gate (e.g. "18:00" IST):
    # Pre-upload starting 6 min early (17:54 IST): YouTube locks exact server-side publishAt=18:00:00 IST,
    # Instagram uploads & finishes transcoding early then fires media_publish right at 18:00:00 IST!
    eff_wait = wait_ist_time.strip() or os.environ.get("PUBLISH_AT_IST", "").strip()
    has_social = any(t in targets for t in ("youtube_public", "youtube_private", "instagram"))
    if eff_wait and has_social:
        wait_until_publish_time_ist(eff_wait, lead_sec=360)

    results: dict[str, Any] = {}
    errors: list[str] = []
    r2_url: str | None = None

    if "r2_link" in targets:
        try:
            res = _publish_r2(final_mp4, slug, config)
            results["r2_link"] = res
            r2_url = res.get("url")
        except Exception as exc:
            errors.append(f"r2_link: {exc}")
            results["r2_link"] = {"status": "failed", "error": str(exc)}

    if "youtube_private" in targets or "youtube_public" in targets:
        privacy = "private"
        if "youtube_public" in targets:
            allowed, reason = check_public_approval(project_dir, config)
            if allowed:
                privacy = "public"
            else:
                log.warning("Downgrading youtube_public to private: %s", reason)
                results["approval_downgrade_reason"] = reason
        publish_at_utc = compute_ist_publish_at_utc(eff_wait) if (eff_wait and privacy == "public") else None
        if eff_wait and privacy == "public" and publish_at_utc is None:
            # Too close (<90s) for publishAt: hold until ~20s before target so immediate upload lands on time
            wait_until_publish_time_ist(eff_wait, lead_sec=20)
        try:
            yt_kwargs: dict[str, Any] = {}
            if publish_at_utc:
                yt_kwargs["publish_at_utc"] = publish_at_utc
            results["youtube"] = _publish_youtube(final_mp4, thumb_jpg, meta, privacy, config, **yt_kwargs)
        except Exception as exc:
            errors.append(f"youtube: {exc}")
            results["youtube"] = {"status": "failed", "error": str(exc)}

    if "instagram" in targets:
        ig_kwargs: dict[str, Any] = {"r2_url": r2_url}
        if eff_wait:
            ig_kwargs["before_publish_hook"] = lambda: wait_until_publish_time_ist(eff_wait, lead_sec=1)
        try:
            results["instagram"] = instagram_publisher.publish_instagram_reel(
                final_mp4, meta, config, **ig_kwargs
            )
        except Exception as exc:
            errors.append(f"instagram: {exc}")
            results["instagram"] = {"status": "failed", "error": str(exc)}

    # If YouTube used native publishAt, wait until right after target IST (+6s grace) and post first comment
    yt_res = results.get("youtube", {})
    if (
        eff_wait
        and yt_res.get("status") == "uploaded"
        and yt_res.get("scheduled_publish_at")
        and yt_res.get("video_id")
    ):
        wait_until_publish_time_ist(eff_wait, lead_sec=0)
        pinned_comment = str(meta.get("pinned_comment") or "").strip()
        if pinned_comment and yt_res.get("first_comment_status") == "deferred_until_publish_at":
            time.sleep(6.0)
            yt_res["first_comment_status"] = _post_youtube_first_comment(
                None, str(yt_res["video_id"]), pinned_comment
            )
        yt_res["privacy"] = "public"

    if "telegram" in targets:
        live_lines: list[str] = []
        yt_res = results.get("youtube", {})
        if yt_res.get("status") == "uploaded" and yt_res.get("video_id"):
            live_lines.append(
                f"YouTube ({yt_res.get('privacy', 'public')}): https://youtube.com/shorts/{yt_res['video_id']}"
            )
        ig_res = results.get("instagram", {})
        if ig_res.get("status") == "published":
            ig_link = ig_res.get("permalink") or f"media_id={ig_res.get('media_id', '')}"
            live_lines.append(f"Instagram Reels: {ig_link}")
        tg_meta = dict(meta)
        if live_lines:
            tg_meta["description"] = "\n".join(live_lines) + "\n\n" + str(meta.get("description", ""))
        try:
            results["telegram"] = _publish_telegram(final_mp4, thumb_jpg, tg_meta, config, r2_url)
        except Exception as exc:
            errors.append(f"telegram: {exc}")
            results["telegram"] = {"status": "failed", "error": str(exc)}

    if len(errors) == len(targets) and targets:
        log.error("All requested publish targets failed: %s", errors)
        sys.exit(_EXIT_CODE_ALL_PUBLISH_FAILED)

    return results


def publish_outputs(
    slug: str,
    publish_target: str,
    final_mp4: Path,
    source_path: Path,
    manifest: ProjectManifest,
    rights: RightsRecord,
    shots: list[Shot],
    project_dir: Path,
    out_dir: Path,
    config: dict[str, Any],
    *,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate thumbnail/metadata and deliver to requested targets."""
    thumb_jpg = out_dir / "thumbnail.jpg"
    meta = build_metadata(manifest, rights, out_dir)
    if extra_meta:
        meta.update(extra_meta)
    if final_mp4.is_file() and final_mp4.stat().st_size > 100_000:
        try:
            from pipeline import viral_packager

            peak_ms = viral_packager.pick_peak_cover_offset_ms(final_mp4, thumb_jpg)
            meta.setdefault("thumb_offset_ms", peak_ms)
        except Exception as exc:
            log.warning("Peak-CTR cover selection fallback (%s); using Beat 1 thumbnail.", exc)
            thumb_jpg = extract_thumbnail(source_path, shots, thumb_jpg)
    else:
        thumb_jpg = extract_thumbnail(source_path, shots, thumb_jpg)
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return _deliver_targets(
        slug=slug,
        publish_target=publish_target,
        final_mp4=final_mp4,
        thumb_jpg=thumb_jpg,
        meta=meta,
        project_dir=project_dir,
        config=config,
    )


def publish_existing_reel(
    slug: str,
    publish_target: str,
    final_mp4: Path,
    meta: dict[str, Any],
    project_dir: Path,
    out_dir: Path,
    config: dict[str, Any],
    *,
    wait_ist_time: str = "",
) -> dict[str, Any]:
    """Publish an already-rendered 9:16 MP4 Reel/Short to YouTube, Instagram, and/or Telegram."""
    out_dir.mkdir(parents=True, exist_ok=True)
    thumb_jpg = out_dir / "thumbnail.jpg"
    meta = dict(meta)
    if final_mp4.is_file() and final_mp4.stat().st_size > 100_000:
        try:
            from pipeline import viral_packager

            peak_ms = viral_packager.pick_peak_cover_offset_ms(final_mp4, thumb_jpg)
            meta.setdefault("thumb_offset_ms", peak_ms)
        except Exception as exc:
            log.warning("Peak-CTR cover selection fallback (%s); using 1.5s frame.", exc)
            thumb_jpg = _extract_frame_jpg(final_mp4, thumb_jpg, at_sec=1.5)
    else:
        thumb_jpg = _extract_frame_jpg(final_mp4, thumb_jpg, at_sec=1.5)
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return _deliver_targets(
        slug=slug,
        publish_target=publish_target,
        final_mp4=final_mp4,
        thumb_jpg=thumb_jpg,
        meta=meta,
        project_dir=project_dir,
        config=config,
        wait_ist_time=wait_ist_time,
    )

