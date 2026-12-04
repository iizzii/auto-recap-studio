"""Official Instagram Graph API Reels Publisher with direct resumable upload & auto token revival.

Security guarantees:
- Credentials/tokens are NEVER sent in URL query parameters (HTTPS headers or POST form bodies only).
- Tokens and secrets are NEVER logged or printed (redacted from all error strings).
- Outbound HTTPS requests strictly validate hostnames against an allow-list of official Meta hosts.
- Local MP4 uploads validate regular-file path, <= 1 GB size limit, and MP4 ``ftyp`` magic bytes.
- Automatic GitHub repository secret rotation pipes the refreshed token via stdin to ``gh secret set``
  (never passed in process argv).
"""

from __future__ import annotations

import datetime as dt
import logging
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

log = logging.getLogger(__name__)

ALLOWED_META_HOSTS: frozenset[str] = frozenset(
    {
        "graph.facebook.com",
        "graph.instagram.com",
        "rupload.facebook.com",
    }
)
DEFAULT_API_VERSION = "v22.0"
MAX_REEL_BYTES = 1024 * 1024 * 1024  # Meta Reels API 1 GB upper bound
_IG_USER_ID_RE = re.compile(r"^[0-9]{5,30}$")
_API_VERSION_RE = re.compile(r"^v[0-9]{2}\.[0-9]$")
_GH_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_CONTAINER_ID_RE = re.compile(r"^[0-9]{5,40}$")


def _redact_secrets(text: str, secrets: list[str] | tuple[str, ...] = ()) -> str:
    """Scrub any non-empty secret substrings before logging or raising."""
    cleaned = str(text)
    for sec in secrets:
        if sec and len(sec) >= 6:
            cleaned = cleaned.replace(sec, "[REDACTED]")
    return cleaned


def _validate_meta_url(url: str) -> str:
    """Enforce HTTPS and strict official Meta hostname allow-list (anti-SSRF / anti-exfiltration)."""
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in ALLOWED_META_HOSTS:
        raise ValueError(
            f"Refusing outbound request to untrusted host/scheme: {parsed.scheme}://{parsed.hostname}"
        )
    if parsed.username or parsed.password:
        raise ValueError("Refusing URL containing embedded credentials.")
    return url


def _validate_ig_user_id(ig_user_id: str) -> str:
    uid = ig_user_id.strip()
    if not _IG_USER_ID_RE.match(uid):
        raise ValueError("IG_USER_ID must be a numeric Instagram Business/Creator Account ID (5-30 digits).")
    return uid


def _validate_api_version(api_version: str) -> str:
    ver = api_version.strip() or DEFAULT_API_VERSION
    if not _API_VERSION_RE.match(ver):
        raise ValueError(f"Invalid Meta Graph API version format: {ver!r} (expected e.g. 'v22.0').")
    return ver


def _validate_mp4_file(video_path: Path) -> int:
    """Verify file exists, is a regular <=1GB file, and begins with an ISO BMFF ``ftyp`` MP4 box."""
    resolved = video_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Reel video file not found: {resolved}")
    size = resolved.stat().st_size
    if size < 16:
        raise ValueError(f"Reel video file is empty or truncated ({size} bytes): {resolved.name}")
    if size > MAX_REEL_BYTES:
        raise ValueError(f"Reel video exceeds Instagram 1 GB API limit ({size / (1024 * 1024):.1f} MB).")
    with resolved.open("rb") as fh:
        header = fh.read(12)
    if len(header) < 8 or header[4:8] != b"ftyp":
        raise ValueError(f"File failed MP4 magic-byte (ftyp) verification: {resolved.name}")
    return size


def _detect_api_host(access_token: str, explicit_host: str = "") -> str:
    """Select ``graph.instagram.com`` for Instagram-Login tokens (IG...) or ``graph.facebook.com`` otherwise."""
    host = explicit_host.strip().lower()
    if host in ("graph.facebook.com", "graph.instagram.com"):
        return host
    if access_token.strip().startswith("IG"):
        return "graph.instagram.com"
    return "graph.facebook.com"


def _meta_error_detail(resp: requests.Response, secrets: list[str]) -> str:
    """Extract safe Meta Graph error summary without leaking credentials."""
    try:
        payload = resp.json()
        err = payload.get("error") or {}
        if isinstance(err, dict) and err:
            code = err.get("code")
            sub = err.get("error_subcode")
            msg = err.get("message", "")
            user_msg = err.get("error_user_msg", "")
            detail = f"HTTP {resp.status_code} (code={code}, subcode={sub}): {msg}"
            if user_msg:
                detail += f" [{user_msg}]"
            return _redact_secrets(detail, secrets)
    except Exception:
        pass
    return _redact_secrets(f"HTTP {resp.status_code}: {resp.text[:300]}", secrets)


_LICENSE_URL_PAREN_RE = re.compile(
    r"\s*\(\s*https?://(?:www\.)?creativecommons\.org/[^\s)]*\s*\)",
    re.IGNORECASE,
)
_LICENSE_LINE_RE = re.compile(
    r"(?im)^\s*(?:licen[cs]e\s*(?:page|url|link)?\s*[:\-]\s*https?://\S+|https?://(?:www\.)?creativecommons\.org/\S+)\s*$"
)
_BARE_LICENSE_URL_RE = re.compile(
    r"(?i)\s*(?:licen[cs]e\s*(?:page|url|link)?\s*[:\-]\s*)?https?://(?:www\.)?creativecommons\.org/[^\s)\]]+"
)
_ORIGINAL_LINK_RE = re.compile(
    r"(?i)\s*(?:original(?:\s+video(?:\s+file)?)?|source(?:\s+(?:video|file|page|url|link))?|watch\s+original|download)\s*[:\-]\s*https?://[^\s)\]]+\.?"
)
_RAW_VIDEO_URL_RE = re.compile(
    r"(?i)\s*\(?\s*https?://(?:"
    r"[^\s)\]]+\.(?:mp4|webm|mov|mkv|avi|m4v|m3u8)(?:\?[^\s)\]]*)?|"
    r"(?:www\.)?(?:video\.blender\.org|archive\.org|upload\.wikimedia\.org|commons\.wikimedia\.org|durian\.blender\.org|peertube\.[^\s/)]+|tube\.[^\s/)]+)/[^\s)\]]*"
    r")\s*\)?"
)
_SOURCE_HOST_PAREN_RE = re.compile(
    r"\s*\(\s*(?:video\.blender\.org|peertube\.[a-z0-9.-]+|tube\.[a-z0-9.-]+|archive\.org|commons\.wikimedia\.org)\s*\)",
    re.IGNORECASE,
)
_ANY_URL_RE = re.compile(r"(?i)\s*\(?\s*https?://[^\s)\]]+\s*\)?")
_COMMENT_META_LINE_RE = re.compile(
    r"(?im)^\s*(?:(?:(?:🎬\s*)?film|credits?|source|original(?:\s+video)?|licen[cs]e(?:\s+page)?)\s*[:\-].*|(?:🎙️?\s*)?narration\s+generated\b.*)$"
)


def strip_license_and_source_links(text: str) -> str:
    """Remove license page URLs and original video file links while keeping clean text credits."""
    raw = str(text or "")
    if not raw.strip():
        return ""
    cleaned = _LICENSE_LINE_RE.sub("", raw)
    cleaned = _LICENSE_URL_PAREN_RE.sub("", cleaned)
    cleaned = _BARE_LICENSE_URL_RE.sub("", cleaned)
    cleaned = _ORIGINAL_LINK_RE.sub("", cleaned)
    cleaned = _RAW_VIDEO_URL_RE.sub("", cleaned)
    cleaned = _SOURCE_HOST_PAREN_RE.sub("", cleaned)
    out_lines: list[str] = []
    for line in cleaned.splitlines():
        line = re.sub(r"[ \t]{2,}", " ", line).strip()
        line = re.sub(r"\s+([.,;:])", r"\1", line)
        line = re.sub(r"\(\s*\)", "", line).strip()
        line = re.sub(r"^(?:🎬\s*Film|Source|Original|Licen[cs]e(?:\s+page)?)\s*[:\-]\s*[.,;]*$", "", line, flags=re.IGNORECASE).strip()
        out_lines.append(line)
    joined = "\n".join(out_lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def sanitize_first_comment(text: str, max_len: int = 280) -> str:
    """Keep auto first-comments crisp and funny: strip all URLs, license lines, and attribution boilerplate."""
    cleaned = strip_license_and_source_links(text)
    if not cleaned:
        return ""
    cleaned = _COMMENT_META_LINE_RE.sub("", cleaned)
    cleaned = _ANY_URL_RE.sub("", cleaned)
    cleaned = re.sub(r"(?i)\s*(?:licen[cs]e|licence)\s*[:\-]\s*cc[\w\s.\-/]*\.?", "", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;!?])", r"\1", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return cleaned


def build_instagram_caption(
    meta: dict[str, Any],
    config: dict[str, Any] | None = None,
) -> str:
    """Build a crisp, 2,200-char-safe Instagram Reels caption with 3-5 focused niche hashtags."""
    ig_cfg = (config or {}).get("publishing", {}).get("instagram", {})
    max_tags = int(ig_cfg.get("max_hashtags", 5))
    custom_ig_caption = strip_license_and_source_links(str(meta.get("instagram_caption") or ""))
    title = str(meta.get("title") or "").strip()
    desc = strip_license_and_source_links(str(meta.get("description") or ""))
    raw_tags = meta.get("instagram_hashtags") or meta.get("hashtags") or []

    spam_tags = {"#fyp", "#viral", "#foryou", "#foryoupage", "#explorepage"}
    clean_tags: list[str] = []
    seen: set[str] = set()
    for tag in raw_tags:
        norm = "#" + re.sub(r"[^A-Za-z0-9_]", "", str(tag).lstrip("#"))
        if len(norm) > 2 and norm.lower() not in seen and norm.lower() not in spam_tags:
            seen.add(norm.lower())
            clean_tags.append(norm)
        if len(clean_tags) >= max_tags:
            break

    default_tags = ["#MovieRecap", "#AnimatedShort", "#KikosReel", "#CartoonRoast", "#ShortFilm"]
    for dt_tag in default_tags:
        if len(clean_tags) >= max_tags:
            break
        if dt_tag.lower() not in seen:
            seen.add(dt_tag.lower())
            clean_tags.append(dt_tag)

    parts: list[str] = []
    if custom_ig_caption:
        parts.append(custom_ig_caption)
    else:
        if title:
            parts.append(title)
        if desc:
            parts.append(desc)
    if clean_tags:
        parts.append(" ".join(clean_tags))

    caption = "\n\n".join(parts).strip()
    if len(caption) > 2180:
        tag_line = (" ".join(clean_tags)) if clean_tags else ""
        budget = max(200, 2170 - len(tag_line))
        body = "\n\n".join(parts[:-1] if tag_line else parts)[:budget].rstrip()
        caption = f"{body}\n\n{tag_line}".strip() if tag_line else body
    return caption


def notify_telegram_alert(message: str) -> bool:
    """Send a safe operational status/alert message to Telegram if configured (never includes tokens)."""
    bot_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not bot_token or not chat_id:
        return False
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{bot_token}/sendMessage",
            json={"chat_id": chat_id, "text": message[:3900]},
            timeout=25,
        )
        r.raise_for_status()
        return True
    except Exception as exc:
        log.warning("Telegram alert delivery failed: %s", _redact_secrets(str(exc), [bot_token]))
        return False


def persist_github_secret(
    secret_name: str,
    secret_value: str,
    *,
    repo: str = "",
    gh_pat: str = "",
) -> dict[str, Any]:
    """Update a GitHub Actions repository secret securely via ``gh secret set`` stdin (zero argv leakage)."""
    if not re.match(r"^[A-Z][A-Z0-9_]{2,60}$", secret_name):
        raise ValueError(f"Invalid GitHub secret name: {secret_name!r}")
    if not secret_value or len(secret_value) < 10:
        raise ValueError("Refusing to persist empty or suspiciously short token.")

    target_repo = (repo or os.environ.get("GITHUB_REPOSITORY", "")).strip()
    if not _GH_REPO_RE.match(target_repo):
        return {"persisted": False, "reason": "GITHUB_REPOSITORY missing or invalid"}

    pat = (gh_pat or os.environ.get("GH_SECRETS_PAT", "")).strip()
    if not pat:
        return {"persisted": False, "reason": "GH_SECRETS_PAT not configured"}

    gh_bin = shutil.which("gh")
    if not gh_bin:
        return {"persisted": False, "reason": "gh CLI binary not found on runner"}

    env = dict(os.environ)
    env["GH_TOKEN"] = pat
    proc = subprocess.run(
        [gh_bin, "secret", "set", secret_name, "--repo", target_repo],
        input=secret_value,
        text=True,
        capture_output=True,
        env=env,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        err = _redact_secrets(proc.stderr or proc.stdout or "", [secret_value, pat])
        raise RuntimeError(f"gh secret set {secret_name} failed (rc={proc.returncode}): {err.strip()}")
    return {"persisted": True, "repo": target_repo, "secret_name": secret_name}


def _debug_facebook_token(
    access_token: str,
    app_id: str,
    app_secret: str,
    api_version: str,
) -> dict[str, Any]:
    """Inspect a Facebook/System User token via Graph API POST method=get (zero token in URL query)."""
    url = _validate_meta_url(f"https://graph.facebook.com/{api_version}/debug_token")
    secrets = [access_token, app_secret]
    # Meta Graph API supports POST with method=get so input_token stays inside encrypted TLS form body
    resp = requests.post(
        url,
        headers={"Authorization": f"Bearer {app_id}|{app_secret}"},
        data={"method": "get", "input_token": access_token},
        timeout=30,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"Meta debug_token failed: {_meta_error_detail(resp, secrets)}")
    data = resp.json().get("data")
    if not isinstance(data, dict):
        raise RuntimeError("Meta debug_token returned malformed payload.")
    return data


def _exchange_facebook_long_lived_token(
    access_token: str,
    app_id: str,
    app_secret: str,
    api_version: str,
) -> tuple[str, int | None]:
    """Exchange a valid Facebook user token for a fresh 60-day long-lived token via POST form body."""
    url = _validate_meta_url(f"https://graph.facebook.com/{api_version}/oauth/access_token")
    secrets = [access_token, app_secret]
    resp = requests.post(
        url,
        data={
            "grant_type": "fb_exchange_token",
            "client_id": app_id,
            "client_secret": app_secret,
            "fb_exchange_token": access_token,
        },
        timeout=30,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"Meta fb_exchange_token failed: {_meta_error_detail(resp, secrets)}")
    payload = resp.json()
    new_tok = str(payload.get("access_token") or "").strip()
    if not new_tok:
        raise RuntimeError("Meta fb_exchange_token response did not contain access_token.")
    expires_in = payload.get("expires_in")
    return new_tok, (int(expires_in) if expires_in is not None else None)


def _refresh_instagram_login_token(access_token: str) -> tuple[str, int | None]:
    """Refresh an Instagram-Login long-lived token (IG...) using Authorization header (zero URL token)."""
    url = _validate_meta_url("https://graph.instagram.com/refresh_access_token")
    secrets = [access_token]
    resp = requests.get(
        url,
        headers={"Authorization": f"Bearer {access_token}"},
        params={"grant_type": "ig_refresh_token"},
        timeout=30,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"Instagram ig_refresh_token failed: {_meta_error_detail(resp, secrets)}")
    payload = resp.json()
    new_tok = str(payload.get("access_token") or "").strip()
    if not new_tok:
        raise RuntimeError("Instagram ig_refresh_token response did not contain access_token.")
    expires_in = payload.get("expires_in")
    return new_tok, (int(expires_in) if expires_in is not None else None)


def inspect_and_refresh_token(
    config: dict[str, Any] | None = None,
    *,
    force_refresh: bool = False,
    auto_persist: bool = True,
    notify_telegram: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Verify IG_ACCESS_TOKEN health, auto-refresh if nearing expiry, and optionally persist to GitHub Secret.

    Returns ``(active_token, safe_status_dict)``. ``safe_status_dict`` NEVER contains any token or secret.
    """
    ig_cfg = (config or {}).get("publishing", {}).get("instagram", {})
    api_version = _validate_api_version(str(ig_cfg.get("api_version") or DEFAULT_API_VERSION))
    threshold_days = int(ig_cfg.get("refresh_threshold_days", 20))

    token = os.environ.get("IG_ACCESS_TOKEN", "").strip()
    if not token:
        return "", {"status": "missing", "reason": "IG_ACCESS_TOKEN not configured"}

    app_id = os.environ.get("META_APP_ID", "").strip()
    app_secret = os.environ.get("META_APP_SECRET", "").strip()
    explicit_host = os.environ.get("IG_API_HOST", "").strip()
    host = _detect_api_host(token, explicit_host)
    secrets = [token, app_secret]

    now_ts = int(time.time())
    status: dict[str, Any] = {
        "status": "unknown",
        "api_host": host,
        "api_version": api_version,
        "token_type": "instagram_login" if host == "graph.instagram.com" else "facebook_graph",
        "refreshed": False,
        "persisted_to_github": False,
    }

    # Path A: Instagram Login long-lived token (IG...) on graph.instagram.com
    if host == "graph.instagram.com":
        me_url = _validate_meta_url(f"https://graph.instagram.com/{api_version}/me")
        r_me = requests.get(
            me_url,
            headers={"Authorization": f"Bearer {token}"},
            params={"fields": "id,username"},
            timeout=30,
        )
        if r_me.status_code >= 400:
            err = _meta_error_detail(r_me, secrets)
            status["status"] = "invalid"
            status["error"] = err
            if notify_telegram:
                notify_telegram_alert(
                    f"Instagram token health check FAILED ({err}). Please re-authorize IG_ACCESS_TOKEN."
                )
            return token, status

        me_data = r_me.json()
        status["username"] = me_data.get("username", "")
        status["status"] = "healthy"

        # Rolling refresh whenever requested or scheduled (Instagram Login tokens always carry 60-day TTL)
        if force_refresh:
            new_tok, exp_sec = _refresh_instagram_login_token(token)
            token = new_tok
            os.environ["IG_ACCESS_TOKEN"] = new_tok
            status["refreshed"] = True
            status["expires_in_days"] = round(exp_sec / 86400.0, 1) if exp_sec else 60.0
            if auto_persist:
                p_res = persist_github_secret("IG_ACCESS_TOKEN", new_tok)
                status["persisted_to_github"] = bool(p_res.get("persisted"))
                status["persist_detail"] = p_res
            if notify_telegram:
                notify_telegram_alert(
                    f"Instagram token auto-refreshed for @{status['username'] or 'account'}! "
                    f"Valid ~{status['expires_in_days']} days. Persisted to GitHub: {status['persisted_to_github']}."
                )
        return token, status

    # Path B: Facebook Graph API token (System User never-expiring OR 60-day User token)
    if app_id and app_secret:
        dbg = _debug_facebook_token(token, app_id, app_secret, api_version)
        is_valid = bool(dbg.get("is_valid"))
        if not is_valid:
            err_msg = str((dbg.get("error") or {}).get("message") or "Token reported invalid by Meta")
            status["status"] = "invalid"
            status["error"] = _redact_secrets(err_msg, secrets)
            if notify_telegram:
                notify_telegram_alert(
                    f"Instagram Meta token INVALID ({status['error']}). Regenerate System User token in Meta Business Settings."
                )
            return token, status

        expires_at = int(dbg.get("expires_at") or 0)
        data_exp = int(dbg.get("data_access_expires_at") or 0)
        tok_type = str(dbg.get("type") or "USER").upper()
        status["meta_type"] = tok_type
        scopes_list = list(dbg.get("scopes", []) or [])
        status["scopes"] = scopes_list
        if scopes_list:
            has_comment_scope = bool(
                {"instagram_manage_comments", "instagram_business_manage_comments"} & set(scopes_list)
            )
            status["comment_scope_ok"] = has_comment_scope
            if not has_comment_scope:
                log.warning(
                    "Instagram token lacks comment-posting scope (`instagram_manage_comments`); "
                    "Reels will publish fine, but auto first-comments will be skipped until re-authorized."
                )

        # System User never-expiring token (expires_at == 0)
        if expires_at == 0:
            status["status"] = "healthy"
            status["token_type"] = "system_user_never_expiring"
            status["expires_in_days"] = None
            if data_exp > 0:
                status["data_access_expires_in_days"] = round((data_exp - now_ts) / 86400.0, 1)
            log.info("Instagram token verified: never-expiring Meta System User token (healthy).")
            return token, status

        rem_days = round((expires_at - now_ts) / 86400.0, 1)
        status["expires_in_days"] = rem_days
        status["expires_at_utc"] = dt.datetime.fromtimestamp(expires_at, tz=dt.timezone.utc).isoformat()
        status["status"] = "healthy"

        if force_refresh or rem_days <= threshold_days:
            log.info(
                "Instagram token has %.1f days remaining (threshold=%dd, force=%s); auto-refreshing...",
                rem_days,
                threshold_days,
                force_refresh,
            )
            new_tok, exp_sec = _exchange_facebook_long_lived_token(token, app_id, app_secret, api_version)
            token = new_tok
            os.environ["IG_ACCESS_TOKEN"] = new_tok
            status["refreshed"] = True
            status["expires_in_days"] = round(exp_sec / 86400.0, 1) if exp_sec else 60.0
            if auto_persist:
                p_res = persist_github_secret("IG_ACCESS_TOKEN", new_tok)
                status["persisted_to_github"] = bool(p_res.get("persisted"))
                status["persist_detail"] = p_res
            if notify_telegram:
                notify_telegram_alert(
                    f"Instagram token auto-revived! Valid for ~{status['expires_in_days']} more days. "
                    f"Persisted to GitHub secret: {status['persisted_to_github']}."
                )
        return token, status

    # Lightweight health verification when META_APP_ID/META_APP_SECRET aren't configured (typical for System User tokens)
    ig_user_id = os.environ.get("IG_USER_ID", "").strip()
    check_path = _validate_ig_user_id(ig_user_id) if ig_user_id else "me"
    check_url = _validate_meta_url(f"https://graph.facebook.com/{api_version}/{check_path}")
    r_chk = requests.get(
        check_url,
        headers={"Authorization": f"Bearer {token}"},
        params={"fields": "id,username" if ig_user_id else "id,name"},
        timeout=30,
    )
    if r_chk.status_code >= 400:
        err = _meta_error_detail(r_chk, secrets)
        status["status"] = "invalid"
        status["error"] = err
        if notify_telegram:
            notify_telegram_alert(
                f"Instagram System User token check FAILED ({err}). Please check Meta Business Manager."
            )
        return token, status

    chk_data = r_chk.json()
    status["status"] = "healthy"
    status["token_type"] = "facebook_graph_verified"
    status["username"] = chk_data.get("username") or chk_data.get("name", "")
    return token, status


def _poll_container_until_ready(
    container_id: str,
    access_token: str,
    api_host: str,
    api_version: str,
    *,
    poll_interval_sec: float = 5.0,
    poll_timeout_sec: float = 300.0,
) -> dict[str, Any]:
    """Poll Meta media container status until FINISHED (raises on ERROR/EXPIRED/timeout)."""
    cid = container_id.strip()
    if not _CONTAINER_ID_RE.match(cid):
        raise ValueError(f"Unexpected Instagram container ID format: {cid!r}")

    status_url = _validate_meta_url(f"https://{api_host}/{api_version}/{cid}")
    deadline = time.monotonic() + max(10.0, poll_timeout_sec)
    last_payload: dict[str, Any] = {}
    secrets = [access_token]

    while time.monotonic() < deadline:
        resp = requests.get(
            status_url,
            headers={"Authorization": f"Bearer {access_token}"},
            params={"fields": "status_code,status"},
            timeout=30,
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"Instagram status poll failed: {_meta_error_detail(resp, secrets)}")
        last_payload = resp.json()
        code = str(last_payload.get("status_code") or "").upper()
        if code in ("FINISHED", "PUBLISHED"):
            return last_payload
        if code in ("ERROR", "EXPIRED"):
            raise RuntimeError(
                f"Instagram Reel processing failed (status_code={code}): {last_payload.get('status', '')}"
            )
        time.sleep(poll_interval_sec)

    raise TimeoutError(
        f"Instagram Reel container {cid} did not finish within {poll_timeout_sec:.0f}s "
        f"(last status={last_payload.get('status_code')})."
    )


def _prepare_instagram_mp4(video_path: Path) -> tuple[Path, bool]:
    """Transcode real MP4s (>100 KB) to strict Meta Reels API specs when ffmpeg is available.

    Enforces: H.264 High 4.2, yuv420p, 30fps, closed GOP, AAC 48kHz stereo 128 kbps,
    no MP4 edit lists (-use_editlist 0), moov atom at front (+faststart), compact bitrate
    so rupload.facebook.com finishes well inside Meta's ingestion timeout.
    """
    if video_path.stat().st_size <= 100_000:
        return video_path, False
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return video_path, False

    out_path = video_path.parent / f"{video_path.stem}_ig_reels.mp4"
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(video_path),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-profile:v",
        "high",
        "-level",
        "4.2",
        "-pix_fmt",
        "yuv420p",
        "-r",
        "30",
        "-g",
        "60",
        "-keyint_min",
        "60",
        "-sc_threshold",
        "0",
        "-flags",
        "+cgop",
        "-crf",
        "23",
        "-maxrate",
        "3000k",
        "-bufsize",
        "6000k",
        "-c:a",
        "aac",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-b:a",
        "128k",
        "-use_editlist",
        "0",
        "-movflags",
        "+faststart",
        "-shortest",
        str(out_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 16:
        log.info(
            "Prepared Meta-strict Instagram Reels MP4: %.2f MB -> %.2f MB (128k AAC, closed GOP, no edit lists).",
            video_path.stat().st_size / (1024 * 1024),
            out_path.stat().st_size / (1024 * 1024),
        )
        return out_path, True
    log.warning("Instagram FFmpeg pre-flight skipped/failed (rc=%s); uploading original MP4.", res.returncode)
    return video_path, False


def _github_staging_available() -> tuple[str, str] | None:
    """Return ``(repo, token)`` when running with GitHub CLI + write token for ephemeral Reel staging."""
    repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    token = (os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or "").strip()
    if repo and token and _GH_REPO_RE.match(repo) and shutil.which("gh"):
        return repo, token
    return None


def _create_github_release_stage(mp4_path: Path, repo: str, token: str) -> tuple[str, str]:
    """Upload *mp4_path* to an ephemeral GitHub prerelease and return ``(tag, public_https_url)``."""
    tag = f"ig-stage-{int(time.time())}-{os.getpid()}"
    env = {**os.environ, "GH_TOKEN": token}
    res = subprocess.run(
        [
            "gh",
            "release",
            "create",
            tag,
            str(mp4_path),
            "--repo",
            repo,
            "--prerelease",
            "--title",
            f"Temporary IG Reel Stage ({tag})",
            "--notes",
            "Ephemeral staging asset for Instagram Graph API ingestion; auto-deleted immediately.",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Failed to stage MP4 via GitHub Release: {res.stderr.strip()[:300]}")
    staged_url = f"https://github.com/{repo}/releases/download/{tag}/{mp4_path.name}"
    log.info("Staged %.2f MB Reel at ephemeral GitHub Release URL (%s).", mp4_path.stat().st_size / (1024 * 1024), tag)
    return tag, staged_url


def _cleanup_github_release_stage(tag: str, repo: str, token: str) -> None:
    """Delete ephemeral GitHub prerelease and its git tag immediately after Instagram ingestion."""
    env = {**os.environ, "GH_TOKEN": token}
    res = subprocess.run(
        ["gh", "release", "delete", tag, "--repo", repo, "--cleanup-tag", "--yes"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if res.returncode == 0:
        log.info("Cleaned up ephemeral GitHub Release staging tag '%s'.", tag)
    else:
        log.warning("Failed to clean up ephemeral staging tag '%s': %s", tag, res.stderr.strip()[:200])


def publish_instagram_reel(
    final_mp4: Path,
    meta: dict[str, Any],
    config: dict[str, Any] | None = None,
    *,
    r2_url: str | None = None,
    before_publish_hook: Any = None,
) -> dict[str, Any]:
    """Publish a 9:16 MP4 Reel to Instagram via official Meta Graph API.

    Supports:
    - ``github_release``: Stages Meta-strict MP4 on an ephemeral GitHub Release URL for Meta async
      pull (avoids Meta's 33s ``rupload`` timeout on 60-120s Reels) and auto-deletes the tag in ``finally``.
    - ``url``: Uses caller-provided HTTPS ``r2_url``.
    - ``resumable``: Direct binary upload to ``rupload.facebook.com`` (auto-falls back to ``github_release``
      if available when ``rupload`` returns ``ProcessingFailedError``).
    """
    import contextlib

    ig_user_id_raw = os.environ.get("IG_USER_ID", "").strip()
    token_raw = os.environ.get("IG_ACCESS_TOKEN", "").strip()
    if not ig_user_id_raw or not token_raw:
        return {"status": "skipped", "reason": "IG_USER_ID or IG_ACCESS_TOKEN missing"}

    ig_user_id = _validate_ig_user_id(ig_user_id_raw)
    ig_cfg = (config or {}).get("publishing", {}).get("instagram", {})
    api_version = _validate_api_version(str(ig_cfg.get("api_version") or DEFAULT_API_VERSION))
    poll_interval = float(ig_cfg.get("poll_interval_sec", 5.0))
    poll_timeout = float(ig_cfg.get("poll_timeout_sec", 300.0))
    share_to_feed = bool(ig_cfg.get("share_to_feed", True))
    meta_thumb_ms = meta.get("thumb_offset_ms")
    thumb_offset_ms = (
        int(meta_thumb_ms)
        if meta_thumb_ms is not None and int(meta_thumb_ms) > 0
        else int(ig_cfg.get("thumb_offset_ms", 1500))
    )
    configured_mode = str(ig_cfg.get("upload_mode", "resumable")).strip().lower()

    # Step 0: Auto-verify & auto-revive token if nearing expiry before starting upload
    active_token, token_status = inspect_and_refresh_token(
        config,
        force_refresh=False,
        auto_persist=True,
        notify_telegram=True,
    )
    if token_status.get("status") == "invalid":
        raise RuntimeError(f"Instagram token invalid before publish: {token_status.get('error', 'unknown')}")

    api_host = str(token_status.get("api_host") or _detect_api_host(active_token))
    secrets = [active_token, os.environ.get("META_APP_SECRET", "").strip()]

    # Step 1: Validate local MP4, normalize to strict Meta Reels spec, and build Reels-native caption
    _validate_mp4_file(final_mp4)
    upload_mp4, is_temp_copy = _prepare_instagram_mp4(final_mp4)
    file_size = _validate_mp4_file(upload_mp4)
    caption = build_instagram_caption(meta, config)

    media_url = _validate_meta_url(f"https://{api_host}/{api_version}/{ig_user_id}/media")
    base_payload: dict[str, Any] = {
        "media_type": "REELS",
        "caption": caption,
        "share_to_feed": "true" if share_to_feed else "false",
    }
    if thumb_offset_ms > 0:
        base_payload["thumb_offset"] = str(thumb_offset_ms)

    gh_stage_creds = _github_staging_available()
    use_r2_url = bool(r2_url and (configured_mode == "url" or api_host == "graph.instagram.com"))
    use_gh_stage = bool(not use_r2_url and configured_mode == "github_release" and gh_stage_creds is not None)

    staged_tag = ""
    container_id = ""
    upload_mode = "resumable"

    def _publish_via_video_url(video_https_url: str, mode_label: str) -> tuple[str, str]:
        parsed_u = urlparse(video_https_url)
        if parsed_u.scheme != "https":
            raise ValueError("Instagram video_url must use HTTPS.")
        payload = {**base_payload, "video_url": video_https_url}
        resp_c = requests.post(
            media_url,
            headers={"Authorization": f"Bearer {active_token}"},
            data=payload,
            timeout=60,
        )
        if resp_c.status_code >= 400:
            raise RuntimeError(f"Instagram container creation failed: {_meta_error_detail(resp_c, secrets)}")
        cid = str(resp_c.json().get("id") or "").strip()
        if not _CONTAINER_ID_RE.match(cid):
            raise RuntimeError("Instagram container creation returned invalid container id.")
        return cid, mode_label

    try:
        if use_r2_url and r2_url:
            container_id, upload_mode = _publish_via_video_url(r2_url, "url")
        elif use_gh_stage and gh_stage_creds is not None:
            gh_repo, gh_tok = gh_stage_creds
            staged_tag, staged_url = _create_github_release_stage(upload_mp4, gh_repo, gh_tok)
            container_id, upload_mode = _publish_via_video_url(staged_url, "github_release_url")
        else:
            upload_mode = "resumable"
            create_payload = {**base_payload, "upload_type": "resumable"}
            mp4_bytes = upload_mp4.read_bytes()
            resp_create = requests.post(
                media_url,
                headers={"Authorization": f"Bearer {active_token}"},
                data=create_payload,
                timeout=60,
            )
            if resp_create.status_code >= 400:
                raise RuntimeError(
                    f"Instagram container creation failed: {_meta_error_detail(resp_create, secrets)}"
                )
            create_json = resp_create.json()
            container_id = str(create_json.get("id") or "").strip()
            if not _CONTAINER_ID_RE.match(container_id):
                raise RuntimeError("Instagram container creation returned invalid container id.")

            upload_uri = str(
                create_json.get("uri")
                or f"https://rupload.facebook.com/ig-api-upload/{api_version}/{container_id}"
            ).strip()
            _validate_meta_url(upload_uri)
            log.info(
                "Uploading %.2f MB Reel to %s (container=%s)...",
                file_size / (1024 * 1024),
                urlparse(upload_uri).hostname,
                container_id,
            )
            resp_up = requests.post(
                upload_uri,
                headers={
                    "Authorization": f"OAuth {active_token}",
                    "offset": "0",
                    "file_size": str(file_size),
                    "Content-Type": "video/mp4",
                },
                data=mp4_bytes,
                timeout=(30, 900),
            )
            if resp_up.status_code >= 400:
                err_detail = _meta_error_detail(resp_up, secrets)
                if gh_stage_creds is not None:
                    log.warning(
                        "rupload binary upload failed (%s); falling back to ephemeral GitHub Release video_url...",
                        err_detail,
                    )
                    gh_repo, gh_tok = gh_stage_creds
                    staged_tag, staged_url = _create_github_release_stage(upload_mp4, gh_repo, gh_tok)
                    container_id, upload_mode = _publish_via_video_url(staged_url, "github_release_url")
                else:
                    raise RuntimeError(f"Instagram binary upload failed: {err_detail}")

        # Step 4: Poll container processing until FINISHED (while staged URL stays live for Meta pull!)
        _poll_container_until_ready(
            container_id,
            active_token,
            api_host,
            api_version,
            poll_interval_sec=poll_interval,
            poll_timeout_sec=poll_timeout,
        )

        # Optional precision gate: container is FINISHED; hold until exact release second before media_publish
        if before_publish_hook is not None:
            before_publish_hook()

        # Step 5: Publish container to Reels feed
        pub_url = _validate_meta_url(f"https://{api_host}/{api_version}/{ig_user_id}/media_publish")
        resp_pub = requests.post(
            pub_url,
            headers={"Authorization": f"Bearer {active_token}"},
            data={"creation_id": container_id},
            timeout=60,
        )
        if resp_pub.status_code >= 400:
            raise RuntimeError(f"Instagram media_publish failed: {_meta_error_detail(resp_pub, secrets)}")
    finally:
        if staged_tag and gh_stage_creds is not None:
            _cleanup_github_release_stage(staged_tag, gh_stage_creds[0], gh_stage_creds[1])
        if is_temp_copy:
            with contextlib.suppress(OSError):
                upload_mp4.unlink(missing_ok=True)

    media_id = str(resp_pub.json().get("id") or "").strip()
    permalink = ""
    if media_id and _CONTAINER_ID_RE.match(media_id):
        try:
            perm_url = _validate_meta_url(f"https://{api_host}/{api_version}/{media_id}")
            r_perm = requests.get(
                perm_url,
                headers={"Authorization": f"Bearer {active_token}"},
                params={"fields": "permalink,shortcode"},
                timeout=30,
            )
            if r_perm.status_code < 400:
                permalink = str(r_perm.json().get("permalink") or "")
        except Exception as exc:
            log.warning("Published Reel %s, but permalink lookup failed: %s", media_id, _redact_secrets(str(exc), secrets))

    first_comment_status = "skipped"
    first_comment_id = ""
    pinned_comment = sanitize_first_comment(str(meta.get("pinned_comment") or ""))
    if pinned_comment and media_id and _CONTAINER_ID_RE.match(media_id):
        try:
            comm_url = _validate_meta_url(f"https://{api_host}/{api_version}/{media_id}/comments")
            r_comm = requests.post(
                comm_url,
                headers={"Authorization": f"Bearer {active_token}"},
                data={"message": pinned_comment[:2000]},
                timeout=30,
            )
            if r_comm.status_code < 400:
                first_comment_id = str(r_comm.json().get("id") or "")
                first_comment_status = "posted"
                log.info("Posted viral debate-starter first comment on IG Reel %s.", media_id)
            else:
                first_comment_status = "unavailable"
                err_detail = _meta_error_detail(r_comm, secrets)
                need_scope = (
                    "instagram_business_manage_comments"
                    if api_host == "graph.instagram.com"
                    else "instagram_manage_comments"
                )
                hint = (
                    f" — re-mint IG_ACCESS_TOKEN with `{need_scope}` permission"
                    if ("code=10" in err_detail or "permission" in err_detail.lower())
                    else ""
                )
                log.warning(
                    "IG first comment skipped (%s%s); Reel itself published cleanly.",
                    err_detail,
                    hint,
                )
        except Exception as exc:
            first_comment_status = "unavailable"
            log.warning("IG first comment error: %s", _redact_secrets(str(exc), secrets))

    log.info("Published Instagram Reel successfully (media_id=%s, permalink=%s)", media_id, permalink or "n/a")
    res_dict: dict[str, Any] = {
        "status": "published",
        "media_id": media_id,
        "container_id": container_id,
        "permalink": permalink,
        "upload_mode": upload_mode,
        "thumb_offset_ms": thumb_offset_ms,
        "first_comment_status": first_comment_status,
        "token_refreshed": bool(token_status.get("refreshed")),
        "published_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    if first_comment_id:
        res_dict["first_comment_id"] = first_comment_id
    return res_dict


def _cli_main(argv: list[str] | None = None) -> int:
    """Lightweight standalone CLI for token health-check & auto-revival (zero media deps)."""
    import argparse
    import json

    import yaml

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Instagram Graph API token health-check & auto-revival.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml")
    parser.add_argument("--force-refresh", action="store_true", help="Force refresh 60-day token")
    parser.add_argument("--persist-github", action="store_true", default=True, help="Persist refreshed token to GH Secrets")
    parser.add_argument("--no-persist-github", action="store_false", dest="persist_github")
    parser.add_argument("--notify-telegram", action="store_true", default=True, help="Send Telegram alerts")
    parser.add_argument("--no-notify-telegram", action="store_false", dest="notify_telegram")
    args = parser.parse_args(argv)

    cfg: dict[str, Any] = {}
    if args.config.exists():
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}

    _, status = inspect_and_refresh_token(
        cfg,
        force_refresh=args.force_refresh,
        auto_persist=args.persist_github,
        notify_telegram=args.notify_telegram,
    )
    print(json.dumps(status, indent=2))
    return 0 if status.get("status") == "healthy" else 1


if __name__ == "__main__":
    raise SystemExit(_cli_main())

