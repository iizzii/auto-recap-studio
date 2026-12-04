"""Native Gemini video+audio commentary writer, dialogue-collision resolver, dynamic prosody TTS & freeze SFX."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import random
import re
import time
import wave
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel

from pipeline import caption_engine, ffutil, meme_sfx
from pipeline.models import ChapterCommentaryScript, ChapterSlice, CommentaryCue, ScriptBeat

log = logging.getLogger(__name__)

_PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "chapter_commentary_writer.txt"

VOICE_FALLBACK_CHAIN: tuple[str, ...] = (
    "en-US-ChristopherNeural",
    "en-US-AndrewNeural",
    "en-US-AndrewMultilingualNeural",
)

EMOTION_VOICE_PROSODY: dict[str, tuple[str, str]] = {
    "laughing": ("+10%", "+0Hz"),
    "shocked": ("+10%", "+0Hz"),
    "hyped": ("+10%", "+0Hz"),
    "horrified": ("+9%", "+0Hz"),
    "disgusted": ("+7%", "+0Hz"),
    "smug": ("+8%", "+0Hz"),
    "suspicious": ("+7%", "+0Hz"),
    "facepalm": ("+7%", "+0Hz"),
    "sad": ("+6%", "+0Hz"),
    "neutral": ("+8%", "+0Hz"),
}

_GENRE_VOICES: dict[str, tuple[str, str]] = {
    "comedy": ("en-US-ChristopherNeural", "+8%"),
    "horror_comedy": ("en-US-ChristopherNeural", "+8%"),
    "action_scifi": ("en-US-ChristopherNeural", "+10%"),
    "emotional_drama": ("en-US-ChristopherNeural", "+4%"),
}

_RESOLVED_VOICE_CACHE: str | None = None
_EXHAUSTED_KEY_MODELS: set[tuple[str, str]] = set()

PLACEHOLDER_REGEX = re.compile(r"watch\s+what\s+happens\s+right\s+here\s+in\s+scene\s+\d+", re.IGNORECASE)

# Exact @KIKOSREEL anti-AI cliché blocklist (enforced case-insensitively in Python & prompt).
VIRALITY_BANNED_PHRASES: tuple[str, ...] = (
    "osha",
    "insurance",
    "zero insurance",
    "peace was never an option",
    "what could go wrong",
    "terminal velocity",
    "collective heart attack",
    "plot twist",
    "in pure panic mode",
    "play stupid games",
    "fafo",
    "not on my bingo card",
    "living rent free",
    "let that sink in",
)

BANNED_COMMENTARY_CLICHES: tuple[str, ...] = (
    "big mistake",
    "bad idea",
    "pure madness",
    "pure chaos",
    "unbelievable",
    "worst idea ever",
    "recipe for disaster",
    "talk about a",
    "watch what happens right here",
    "plot twist",
    "little did",
    "buckle up",
    "instant karma",
    "wild ride",
    "things just got",
    "you can't make this up",
    "did not see that coming",
    "hit different",
    "absolute cinema",
    "let's dive in",
    "without further ado",
    "osha",
    "insurance",
    "zero insurance",
    "peace was never an option",
    "what could go wrong",
    "terminal velocity",
    "collective heart attack",
    "in pure panic mode",
    "play stupid games",
    "fafo",
    "not on my bingo card",
    "living rent free",
    "let that sink in",
)

_WORD_BOUNDARY_BANNED_TOKENS: frozenset[str] = frozenset({"osha", "fafo"})

BANNED_GENERIC_HEADLINES: frozenset[str] = frozenset(
    {
        "they messed with the wrong one",
        "they messed with the wrong hero",
        "mayday mid air disaster",
        "mayday mid-air disaster",
        "payback just got ruthless",
        "things got out of hand",
        "it went horribly wrong",
        "chaos ensues",
        "epic fail",
        "movie recap",
    }
)

_SCREEN_NARRATION_RE = re.compile(
    r"(?i)\b(?:"
    r"total\s+\w+\s+panic\s+as|"
    r"look\s+at\s+(?:those|that|him|her|them)\s+(?:\w+\s+)?\w+ing|"
    r"as\s+altitude\s+drops|"
    r"meanwhile\s+(?:back\s+)?(?:at|in)\s+the|"
    r"you\s+can\s+see\s+(?:him|her|them)\s+\w+ing|"
    r"here\s+we\s+see\s+"
    r")"
)

_BRIDGE_TRANSITION_RE = re.compile(
    r"(?i)(?:\b(?:"
    r"wait|hold on|and right when|right when|so naturally|then he|then she|then they|"
    r"now watch|watch what|except|but then|gets worse|even worse|somehow|"
    r"next thing|meanwhile|plot hole|until|seconds later|right after|because of that|"
    r"instead|that's when|so of course|of course|suddenly|turns out|not only"
    r")\b)"
)

KIKO_POSE_TO_EMOTION: dict[str, str] = {
    "pointing": "smug",
    "neutral": "neutral",
    "laughing": "laughing",
    "shocked": "shocked",
    "horrified": "horrified",
    "smug": "smug",
    "hyped": "hyped",
    "sad": "sad",
    "facepalm": "facepalm",
    "disgusted": "disgusted",
    "suspicious": "suspicious",
}


def find_banned_phrase(text: str, extra_phrases: tuple[str, ...] = ()) -> str | None:
    """Return the first matched banned cliché/phrase in *text* (case-insensitive), or ``None``.

    Short acronym tokens (``osha``, ``fafo``) use word boundaries so unrelated words never false-trigger.
    """
    raw = str(text or "")
    low = raw.lower()
    if not low.strip():
        return None
    for phrase in (*BANNED_COMMENTARY_CLICHES, *extra_phrases):
        p = phrase.lower().strip()
        if not p:
            continue
        if p in _WORD_BOUNDARY_BANNED_TOKENS:
            if re.search(rf"\b{re.escape(p)}\b", low):
                return phrase
        elif p in low:
            return phrase
    return None


def normalize_kiko_pose_to_emotion(pose: str | None) -> str:
    """Map a structured beat ``kiko_pose`` (including ``'pointing'``) to a valid Kiko 3.0 sprite emotion."""
    cleaned = str(pose or "").strip().lower()
    return KIKO_POSE_TO_EMOTION.get(cleaned, "shocked")


def build_structured_beats(
    cues: list[CommentaryCue],
    silent_beats_raw: list[dict[str, Any]] | None,
    chapter_duration: float,
    *,
    min_silent_beats: int = 2,
    max_silent_beats: int = 3,
) -> list[ScriptBeat]:
    """Assemble sorted interleaved ``speech`` and ``silence`` :class:`ScriptBeat` items matching the JSON schema."""
    ordered_cues = sorted(cues, key=lambda c: float(c.start_sec))
    speech_beats: list[ScriptBeat] = []
    for c in ordered_cues:
        cs = round(max(0.0, float(c.start_sec)), 2)
        est_d = max(1.0, min(float(c.max_duration_sec), len(c.text.split()) / 3.45))
        ce = round(min(max(cs + 0.4, chapter_duration), cs + est_d), 2) if chapter_duration > 0 else round(cs + est_d, 2)
        sfx_clean = None if str(c.sfx or "none").strip().lower() in {"", "none", "null"} else str(c.sfx).strip().lower()
        speech_beats.append(
            ScriptBeat(
                type="speech",
                text=c.text.strip(),
                duration=None,
                clip_start=cs,
                clip_end=ce,
                kiko_pose=str(c.emotion),
                sfx=sfx_clean,
            )
        )

    silence_beats: list[ScriptBeat] = []
    for sb in (silent_beats_raw or [])[:max_silent_beats]:
        if not isinstance(sb, dict):
            continue
        try:
            s_start = round(max(0.0, float(sb.get("clip_start", 0.0))), 2)
            raw_dur = float(sb.get("duration") or (float(sb.get("clip_end", s_start)) - s_start) or 1.8)
        except (TypeError, ValueError):
            continue
        s_dur = round(max(1.5, min(2.0, raw_dur)), 2)
        s_end = round(s_start + s_dur, 2)
        if chapter_duration > 0 and s_end > chapter_duration:
            s_end = round(chapter_duration, 2)
            s_start = round(max(0.0, s_end - s_dur), 2)
            s_dur = round(max(0.5, s_end - s_start), 2)
        pose = str(sb.get("kiko_pose", "shocked") or "shocked").strip().lower()
        if pose not in KIKO_POSE_TO_EMOTION:
            pose = "shocked"
        sfx_raw = sb.get("sfx")
        sfx_val = None if (sfx_raw is None or str(sfx_raw).strip().lower() in {"", "none", "null"}) else str(sfx_raw).strip().lower()
        silence_beats.append(
            ScriptBeat(
                type="silence",
                text=None,
                duration=s_dur,
                clip_start=s_start,
                clip_end=s_end,
                kiko_pose=pose,
                sfx=sfx_val,
            )
        )

    # If the chapter is full-length and fewer than min_silent_beats were supplied, derive them from the
    # widest natural gaps between spoken cues so the Talk -> Reaction -> Silence rhythm stays explicit.
    if chapter_duration >= 20.0 and len(silence_beats) < min_silent_beats and len(speech_beats) >= 2:
        gap_cands: list[tuple[float, float, float, str]] = []
        for idx in range(len(speech_beats) - 1):
            g_lo = speech_beats[idx].clip_end
            g_hi = speech_beats[idx + 1].clip_start
            span = g_hi - g_lo
            if span >= 1.4:
                pose = str(ordered_cues[idx].pause_emotion or "shocked")
                gap_cands.append((span, g_lo, g_hi, pose))
        gap_cands.sort(key=lambda x: x[0], reverse=True)
        for span, g_lo, g_hi, pose in gap_cands:
            if len(silence_beats) >= min_silent_beats:
                break
            dur_w = round(max(1.5, min(2.0, span)), 2)
            st = round(g_lo + max(0.0, (span - dur_w) * 0.5), 2)
            en = round(min(g_hi, st + dur_w), 2)
            if any(not (en <= ex.clip_start or st >= ex.clip_end) for ex in silence_beats):
                continue
            silence_beats.append(
                ScriptBeat(
                    type="silence",
                    text=None,
                    duration=round(max(1.5, min(2.0, en - st)), 2),
                    clip_start=st,
                    clip_end=round(st + max(1.5, min(2.0, en - st)), 2),
                    kiko_pose=pose if pose in KIKO_POSE_TO_EMOTION else "shocked",
                    sfx="pop" if not silence_beats else None,
                )
            )

    combined = sorted(
        [*speech_beats, *silence_beats],
        key=lambda b: (b.clip_start, 0 if b.type == "speech" else 1),
    )
    return combined


def export_structured_part_script(script: ChapterCommentaryScript) -> dict[str, Any]:
    """Return the compact @KIKOSREEL structured beat payload (`part_number`, `top_headline`, `mid_cta`, `end_cta`, `beats`)."""
    beats = script.beats or build_structured_beats(script.cues, None, 0.0, min_silent_beats=0)
    beat_dicts: list[dict[str, Any]] = []
    for b in beats:
        if b.type == "silence":
            beat_dicts.append(
                {
                    "type": "silence",
                    "duration": b.duration,
                    "clip_start": b.clip_start,
                    "clip_end": b.clip_end,
                    "kiko_pose": b.kiko_pose,
                    "sfx": b.sfx,
                }
            )
        else:
            beat_dicts.append(
                {
                    "type": "speech",
                    "text": b.text or "",
                    "clip_start": b.clip_start,
                    "clip_end": b.clip_end,
                    "kiko_pose": b.kiko_pose,
                    "sfx": b.sfx,
                }
            )
    return {
        "part_number": int(script.part_number),
        "top_headline": script.top_headline,
        "mid_cta": script.mid_cta,
        "end_cta": script.end_cta,
        "beats": beat_dicts,
    }


_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "that", "this", "with", "from", "just", "they", "them",
        "have", "what", "when", "where", "there", "their", "about", "into",
        "right", "here", "going", "like", "really", "actually", "literally",
    }
)

_CTA_HINTS: tuple[str, ...] = (
    "part 2",
    "part 3",
    "part two",
    "part three",
    "next part",
    "follow for part",
    "hit follow",
    "follow @kikosreel",
    "subscribe for part",
    "profile",
    "live right now",
)


# Plain-type Gemini wire schemas (NO Field(gt=...) / Field(ge=...) because
# google-genai==1.14.0 rejects exclusiveMinimum in response_schema).
class _GeminiCommentaryCue(BaseModel):
    cue_id: int
    visual_event_sec: float
    visual_event_end_sec: float
    start_sec: float
    max_duration_sec: float
    text: str
    emphasis_word: str
    emotion: Literal[
        "neutral", "laughing", "shocked", "horrified",
        "smug", "hyped", "sad", "facepalm",
        "disgusted", "suspicious",
    ]
    pause_emotion: Literal[
        "neutral", "laughing", "shocked", "horrified",
        "smug", "hyped", "sad", "facepalm",
        "disgusted", "suspicious",
    ]
    freeze_frame: bool
    freeze_duration_sec: float
    sfx: Literal[
        "none", "pop", "vine_boom", "bonk", "record_scratch", "boing",
        "whoosh", "bruh_horn", "dun_dun", "ding", "gasp_sting",
    ]


class _GeminiSilentBeat(BaseModel):
    clip_start: float
    clip_end: float
    duration: float
    kiko_pose: Literal[
        "pointing", "shocked", "laughing", "horrified",
        "smug", "hyped", "facepalm", "disgusted",
        "suspicious", "sad", "neutral",
    ]
    sfx: Literal[
        "none", "pop", "vine_boom", "bonk", "record_scratch", "boing",
        "whoosh", "bruh_horn", "dun_dun", "ding", "gasp_sting",
    ]


class _GeminiChapterCommentaryScript(BaseModel):
    genre: Literal["comedy", "horror_comedy", "action_scifi", "emotional_drama"]
    voice_name: str
    voice_rate: str
    chapter_title: str
    top_headline: str
    mid_cta: str
    end_cta: str
    cliffhanger_summary: str
    cues: list[_GeminiCommentaryCue]
    silent_beats: list[_GeminiSilentBeat]


class _GeminiTimingCueVerdict(BaseModel):
    cue_id: int
    status: Literal["ON_TIME", "TOO_EARLY", "TOO_LATE", "NOT_VISIBLE"]
    observed_event_sec: float
    reason: str


class _GeminiTimingAuditReport(BaseModel):
    verdicts: list[_GeminiTimingCueVerdict]


def _extract_status_code(exc: Exception) -> str:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code is not None:
        return str(code)
    m = re.search(r"\b(400|401|403|404|429|500|502|503|504)\b", str(exc))
    return m.group(1) if m else "UNKNOWN"


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    return m.group(1).strip() if m else text


def _upload_and_wait_active(client: Any, video_path: Path, timeout_sec: float = 120.0) -> Any:
    """Upload MP4 via Gemini Files API and poll every 2s until state == ACTIVE."""
    log.info("Uploading %s (%.2f MB) to Gemini Files API...", video_path.name, video_path.stat().st_size / (1024 * 1024))
    video_file = client.files.upload(file=str(video_path))
    deadline = time.monotonic() + timeout_sec
    while True:
        state_obj = getattr(video_file, "state", None)
        state_name = str(getattr(state_obj, "name", state_obj or "")).upper()
        if state_name == "ACTIVE":
            log.info("Gemini Files API ready: %s (state=ACTIVE)", video_file.name)
            return video_file
        if state_name == "FAILED":
            with contextlib.suppress(Exception):
                client.files.delete(name=video_file.name)
            raise RuntimeError(f"Gemini Files API processing FAILED for {video_path.name}")
        if time.monotonic() > deadline:
            with contextlib.suppress(Exception):
                client.files.delete(name=video_file.name)
            raise TimeoutError(
                f"Gemini Files API timed out after {timeout_sec:.0f}s for {video_path.name} (state={state_name})"
            )
        time.sleep(2.0)
        video_file = client.files.get(name=video_file.name)


def call_gemini_structured(
    prompt: str,
    images: list[Path],
    wire_schema: type[BaseModel],
    config: dict[str, Any],
    *,
    video_path: Path | None = None,
    label: str = "gemini_call",
) -> dict[str, Any]:
    """Call Gemini with native MP4 video+audio (via Files API) or images + constrained JSON wire schema.

    NEVER falls back to mock data. Raises a loud RuntimeError containing the exact
    HTTP status code, model name, and error snippet if all retries fail.
    """
    api_keys: list[tuple[str, str]] = []
    for env_k in ("GEMINI_API_KEY3", "GEMINI_API_KEY2", "GEMINI_API_KEY", "GEMINI_API_KEY1"):
        val = os.environ.get(env_k, "").strip()
        if val and all(val != existing for _, existing in api_keys):
            api_keys.append((env_k, val))
    if not api_keys:
        raise RuntimeError(
            f"{label}: GEMINI_API_KEY is missing while mock_llm=False. "
            "Silent mock fallback is permanently disabled."
        )

    from google import genai
    from google.genai import types

    llm_cfg = config.get("llm", {})
    primary = str(llm_cfg.get("model", "gemini-3.5-flash")).strip() or "gemini-3.5-flash"
    extra_models = list(
        llm_cfg.get("fallback_models", ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-2.0-flash"])
    )
    models_to_try: list[str] = []
    for m_name in [primary, *extra_models]:
        if m_name and m_name not in models_to_try:
            models_to_try.append(m_name)

    temperature = float(llm_cfg.get("temperature", 0.7))
    req_timeout_ms = 120_000 if video_path is not None else 90_000
    clients = [
        (lbl, genai.Client(api_key=k_val, http_options=types.HttpOptions(timeout=req_timeout_ms)))
        for lbl, k_val in api_keys
    ]

    image_parts: list[Any] = []
    if video_path is None:
        for img_path in images:
            if img_path.exists():
                mime = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"
                image_parts.append(types.Part.from_bytes(data=img_path.read_bytes(), mime_type=mime))

    backoff_delays = (4.0, 10.0, 22.0)
    errors_seen: list[str] = []

    # Try primary model across ALL unexhausted API keys BEFORE degrading to fallback models
    fallback_models = [m for m in models_to_try if m != primary]
    model_batches = [[primary]] + ([fallback_models] if fallback_models else [])

    for model_batch in model_batches:
        for key_lbl, client in clients:
            avail_models = [m for m in model_batch if (key_lbl, m) not in _EXHAUSTED_KEY_MODELS]
            if not avail_models:
                continue
            uploaded_file: Any = None
            try:
                if video_path is not None and video_path.exists():
                    for up_attempt in range(3):
                        try:
                            uploaded_file = _upload_and_wait_active(client, video_path)
                            break
                        except Exception as up_exc:
                            errors_seen.append(f"key={key_lbl} upload_attempt={up_attempt + 1}/3 detail={str(up_exc)[:220]}")
                            if up_attempt < 2:
                                time.sleep(3.0 * (up_attempt + 1))
                    if uploaded_file is None:
                        continue
                    contents: list[Any] = [uploaded_file, prompt]
                else:
                    contents = [prompt, *image_parts]

                for model_name in avail_models:
                    for attempt in range(4):  # 1 initial + 3 retries
                        try:
                            media_desc = f"video={video_path.name}" if uploaded_file is not None else f"images={len(image_parts)}"
                            log.info(
                                "%s: calling Gemini model=%s (%s, attempt %d/4, %s)",
                                label,
                                model_name,
                                key_lbl,
                                attempt + 1,
                                media_desc,
                            )
                            resp = client.models.generate_content(
                                model=model_name,
                                contents=contents,
                                config=types.GenerateContentConfig(
                                    temperature=temperature,
                                    response_mime_type="application/json",
                                    response_schema=wire_schema,
                                ),
                            )
                            raw_text = (resp.text or "").strip()
                            if not raw_text:
                                raise RuntimeError(f"Empty response text from model={model_name}")
                            return json.loads(_strip_json_fences(raw_text))
                        except Exception as exc:
                            status = _extract_status_code(exc)
                            snippet = str(exc).replace("\n", " ")[:280]
                            err_line = f"key={key_lbl} model={model_name} status={status} attempt={attempt + 1}/4 detail={snippet}"
                            errors_seen.append(err_line)

                            if status == "404" or "NOT_FOUND" in str(exc):
                                _EXHAUSTED_KEY_MODELS.add((key_lbl, model_name))
                                log.warning("%s: %s -> moving to next model", label, err_line)
                                break

                            low_exc = str(exc).lower()
                            if status == "429" and ("limit: 0" in low_exc or "perday" in low_exc or "daily" in low_exc or "quota" in low_exc):
                                _EXHAUSTED_KEY_MODELS.add((key_lbl, model_name))
                                log.warning("%s: daily quota/429 on %s/%s -> marking exhausted and rotating", label, key_lbl, model_name)
                                break
                            if status == "429" and attempt >= 1:
                                log.warning("%s: 429 on %s/%s -> rotating to next model/key", label, key_lbl, model_name)
                                break

                            if (status in {"503", "504"} or "DEADLINE_EXCEEDED" in str(exc).upper() or "UNAVAILABLE" in str(exc).upper()) and attempt >= 1:
                                log.warning("%s: persistent %s on %s/%s -> rotating to next model/key", label, status, key_lbl, model_name)
                                break

                            is_retryable = status in {"429", "500", "502", "503", "504"} or any(
                                tok in str(exc).upper()
                                for tok in ("RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE_EXCEEDED", "TIMED OUT", "JSON")
                            )
                            if is_retryable and attempt < 3:
                                delay = backoff_delays[attempt] + random.uniform(0.0, 1.5)
                                log.warning("%s: retryable error (%s); sleeping %.1fs", label, err_line, delay)
                                time.sleep(delay)
                                continue

                            log.error("%s: non-retryable or exhausted on %s", label, err_line)
                            break
            finally:
                if uploaded_file is not None:
                    try:
                        client.files.delete(name=uploaded_file.name)
                        log.info("Deleted temporary Gemini uploaded file %s", uploaded_file.name)
                    except Exception as del_exc:
                        log.warning("Failed to delete Gemini uploaded file %s: %s", uploaded_file.name, del_exc)

    summary = " | ".join(errors_seen[-4:])
    raise RuntimeError(
        f"{label} FAILED after retries across models {models_to_try}. "
        f"Errors: {summary}"
    )


def _tokenize_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9']+", text.lower()) if w}


def normalize_busy_intervals(
    busy_intervals: list[tuple[float, float]] | list[list[float]] | None,
) -> list[tuple[float, float]]:
    if not busy_intervals:
        return []
    pairs = sorted((float(iv[0]), float(iv[1])) for iv in busy_intervals if len(iv) >= 2 and float(iv[1]) > float(iv[0]))
    merged: list[tuple[float, float]] = []
    for s, e in pairs:
        if merged and s <= merged[-1][1] + 0.05:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def compute_busy_overlap(
    start_sec: float,
    end_sec: float,
    busy_intervals: list[tuple[float, float]],
) -> float:
    """Return total seconds that [start_sec, end_sec] overlaps any BUSY_DIALOGUE span."""
    if end_sec <= start_sec or not busy_intervals:
        return 0.0
    total = 0.0
    for bs, be in busy_intervals:
        if be <= start_sec:
            continue
        if bs >= end_sec:
            break
        total += max(0.0, min(end_sec, be) - max(start_sec, bs))
    return round(total, 4)


def _longest_dialogue_wall_sec(
    busy: list[tuple[float, float]],
    chapter_duration: float,
    min_open_gap: float = 2.2,
) -> float:
    """Return longest contiguous span (sec) without a >= min_open_gap open speech pause."""
    if not busy or chapter_duration < 40.0:
        return 0.0
    cur = 0.0
    usable_gaps: list[tuple[float, float]] = []
    for bs, be in busy:
        if bs - cur >= min_open_gap:
            usable_gaps.append((cur, bs))
        cur = max(cur, be)
    if chapter_duration - cur >= min_open_gap:
        usable_gaps.append((cur, chapter_duration))

    prev_gap_end = 0.0
    max_wall = 0.0
    for gs, ge in usable_gaps:
        max_wall = max(max_wall, gs - prev_gap_end)
        prev_gap_end = ge
    max_wall = max(max_wall, chapter_duration - prev_gap_end)
    return round(max_wall, 2)


def strip_release_clock_time(text: str) -> str:
    """Remove any specific release clock time/timezone (e.g. 'at 7 PM IST', 'at 7') while keeping 'tomorrow'."""
    s = str(text or "")
    s = re.sub(
        r"(?i)\s*(?:\bat\s+)?\b\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)(?:\s*(?:ist|est|pst|cst|gmt|utc))?\b",
        "",
        s,
    )
    s = re.sub(
        r"(?i)\s*(?:\bat\s+)?\b\d{1,2}:\d{2}\s*(?:ist|est|pst|cst|gmt|utc)\b",
        "",
        s,
    )
    s = re.sub(
        r"(?i)\b(tomorrow|daily|every\s+day|tonight)\s+at\s+\d{1,2}(?::\d{2})?(?:\s*(?:ist|est|pst|cst|gmt|utc))?\b",
        r"\1",
        s,
    )
    s = re.sub(
        r"(?i)\b(tomorrow|daily|every\s+day|drops?|releases?)\s+(?:ist|utc|gmt)\b",
        r"\1",
        s,
    )
    s = re.sub(r"\s+([!?,.;:])", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s)
    return s.strip()


def _is_cta_text(text: str) -> bool:
    low = text.lower()
    return any(h in low for h in _CTA_HINTS)


def align_cues_after_scene_cuts(
    cues: list[CommentaryCue],
    scene_cuts: list[float] | None,
    busy: list[tuple[float, float]],
    chapter_duration: float,
    *,
    reaction_lag_sec: float = 0.35,
    pre_cut_guard_sec: float = 0.70,
    post_cut_pad_sec: float = 0.45,
) -> list[CommentaryCue]:
    """Align mid-chapter cues strictly AFTER visual onset and BEFORE visual scene end (never before/after the actual)."""
    sorted_cuts = sorted(float(c) for c in (scene_cuts or []) if 0.25 < float(c) < chapter_duration - 0.5)
    aligned: list[CommentaryCue] = []
    for idx, cue in enumerate(cues):
        orig = float(cue.start_sec)
        # Preserve instant 00:00 scroll-stopping opening hook
        if idx == 0 and orig <= 0.5:
            aligned.append(cue)
            continue

        target = orig
        ev_start = (
            max(0.0, min(chapter_duration, float(cue.visual_event_sec)))
            if cue.visual_event_sec is not None
            else None
        )
        ev_end = (
            max(0.0, min(chapter_duration, float(cue.visual_event_end_sec)))
            if cue.visual_event_end_sec is not None
            else None
        )

        # 1. Explicit visual-event onset guard: NEVER start before the referenced action/prop appears!
        if ev_start is not None:
            target = max(target, ev_start + max(0.35, reaction_lag_sec))

        # 2. Pre-cut spoiler guard: if a new shot cuts in right AT or up to eff_pre_cut AFTER orig,
        #    let the new shot visibly land on screen for eff_post_cut FIRST before Kiko reacts or freezes!
        eff_pre_cut = max(pre_cut_guard_sec, reaction_lag_sec + 0.25)
        eff_post_cut = max(post_cut_pad_sec, reaction_lag_sec)
        for ct in sorted_cuts:
            if orig - 0.05 <= ct <= orig + eff_pre_cut:
                # Only snap across the cut if no explicit earlier scene bound says this cue belongs strictly before ct
                if ev_start is None or ev_start >= ct - 0.50:
                    target = max(target, ct + eff_post_cut)
                break

        # 3. Natural human reaction-lag floor (prevents jumping the gun on mid-scene visual gags too)
        if ev_start is None and reaction_lag_sec > 0.0:
            target = max(target, orig + reaction_lag_sec)

        # 4. Post-event guard: NEVER let shifting push cue start AFTER the visual scene already ended!
        if ev_end is not None:
            floor_start = (ev_start + 0.35) if ev_start is not None else orig
            if ev_end > floor_start + 0.15 and target >= ev_end - 0.15:
                target = max(floor_start, ev_end - 0.30)
                if not cue.freeze_frame:
                    cue.freeze_frame = True
                    cue.freeze_duration_sec = round(max(1.8, cue.freeze_duration_sec or 2.4), 2)

        max_pos = max(orig, chapter_duration - 1.8)
        target = min(target, max_pos)

        # 5. For non-freeze cues that started clean, avoid pushing them into an upcoming BUSY_DIALOGUE block
        if not cue.freeze_frame and busy and target > orig:
            fit_dur = max(1.0, len(cue.text.split()) / 3.55) / 1.15
            orig_ov = compute_busy_overlap(orig, orig + fit_dur, busy)
            if orig_ov <= 0.35 and compute_busy_overlap(target, target + fit_dur, busy) > 0.35:
                best_clean = orig
                steps = max(1, int(round((target - orig) / 0.05)))
                for k in range(steps, 0, -1):
                    cand = orig + (target - orig) * (k / float(steps))
                    if ev_start is not None and cand < ev_start + 0.30:
                        break
                    if compute_busy_overlap(cand, cand + fit_dur, busy) <= 0.35:
                        best_clean = cand
                        break
                target = best_clean

        cue.start_sec = round(target, 2)
        aligned.append(cue)
    return aligned


def resolve_dialogue_collisions_and_cta(
    script: ChapterCommentaryScript,
    chapter_duration: float,
    busy_intervals: list[tuple[float, float]] | list[list[float]] | None,
    open_gaps: list[dict[str, float]] | None,
    *,
    part_number: int,
    total_parts: int,
    max_freezes: int = 4,
    last_movie_word_end: float = 0.0,
    scene_cuts: list[float] | None = None,
    reaction_lag_sec: float = 0.35,
) -> ChapterCommentaryScript:
    """Enforce reaction-after-scene timing, zero early-pull spoilers, zero dialogue interruption (>0.35s), and post-dialogue CTA."""
    busy = normalize_busy_intervals(busy_intervals)
    gaps = sorted(open_gaps or [], key=lambda g: float(g.get("start_sec", 0.0)))
    cues = [c.model_copy(deep=True) for c in sorted(script.cues, key=lambda x: x.start_sec)]
    if not cues:
        return script

    # 1. Exact End-of-Clip Cliffhanger Freeze CTA anchored strictly AFTER final spoken movie word
    cta_cue: CommentaryCue | None = None
    if part_number < total_parts and chapter_duration >= 15.0:
        cta_idx = len(cues) - 1
        for idx in range(len(cues) - 1, -1, -1):
            if _is_cta_text(cues[idx].text):
                cta_idx = idx
                break
        cta_cue = cues.pop(cta_idx)
        last_word = max(
            float(last_movie_word_end or 0.0),
            max((be for _, be in busy), default=0.0),
        )
        raw_cta_anchor = max(chapter_duration - 0.12, last_word + 0.30) if last_word > 0.0 else (chapter_duration - 0.12)
        cta_cue.start_sec = round(max(0.0, min(chapter_duration, raw_cta_anchor)), 2)
        cta_cue.freeze_frame = True
        est_cta_dur = max(1.6, len(cta_cue.text.split()) / 3.40)
        cta_cue.freeze_duration_sec = round(min(4.5, max(1.8, est_cta_dur + 0.60)), 2)

        # Keep pre-CTA cues cleanly ahead of the final freeze (allow cues up to -0.9s so no pre-CTA dead air!)
        filtered_pre_cta: list[CommentaryCue] = []
        for c in cues:
            if c.start_sec > chapter_duration - 0.9:
                log.warning("Dropping cue %d at %.2fs too close to ending CTA.", c.cue_id, c.start_sec)
            else:
                filtered_pre_cta.append(c)
        cues = filtered_pre_cta

    # 1b. Reaction-after-scene alignment: shift mid-chapter cues cleanly AFTER visual cuts & reaction lag!
    cues = align_cues_after_scene_cuts(
        cues,
        scene_cuts,
        busy,
        chapter_duration,
        reaction_lag_sec=reaction_lag_sec,
    )

    # Reserve freeze budget: 3 mid-chapter roasts normally, or up to 5 when dialogue-walled (<40% open silence OR >=22s speech wall)
    # Prioritize freezes inside/adjacent to BUSY_DIALOGUE walls over freezes in wide OPEN_GAPs (which work cleanly without freezing!)
    busy_total = sum(max(0.0, be - bs) for bs, be in busy)
    open_gap_ratio = max(0.0, chapter_duration - busy_total) / max(1.0, chapter_duration)
    max_wall = _longest_dialogue_wall_sec(busy, chapter_duration)
    dialogue_walled = bool(busy and chapter_duration >= 40.0 and (open_gap_ratio < 0.40 or max_wall >= 22.0))
    has_dialogue_wall = max_wall >= 12.0
    max_non_cta_freezes = (
        min(5, max(3, max_freezes + 1))
        if dialogue_walled
        else min(3, max(1, max_freezes - (1 if cta_cue is not None else 0)))
    )
    min_freeze_spacing = 5.0 if (dialogue_walled or has_dialogue_wall) else 6.0
    non_cta_freezes = 0
    kept_frz_times: list[float] = []
    # Sort freeze candidates so cues colliding with busy speech claim freeze slots before open-gap cues
    frz_indices = [i for i, c in enumerate(cues) if c.freeze_frame]
    frz_indices.sort(
        key=lambda i: (
            0
            if (
                busy
                and compute_busy_overlap(
                    cues[i].start_sec,
                    cues[i].start_sec + max(1.5, len(cues[i].text.split()) / 3.85),
                    busy,
                )
                > 0.32
            )
            else 1,
            cues[i].start_sec,
        )
    )
    allowed_frz_idx: set[int] = set()
    for i in frz_indices:
        t_c = cues[i].start_sec
        if non_cta_freezes < max_non_cta_freezes and all(abs(t_c - ft) >= min_freeze_spacing for ft in kept_frz_times):
            allowed_frz_idx.add(i)
            kept_frz_times.append(t_c)
            non_cta_freezes += 1
    for i, c in enumerate(cues):
        if c.freeze_frame and i not in allowed_frz_idx:
            c.freeze_frame = False
            c.freeze_duration_sec = 0.0

    # 2. Forward-only dialogue-collision resolver on all non-freeze cues (NEVER pulls cues earlier than scene!)
    if busy:
        eff_gaps: list[tuple[float, float]] = []
        if gaps:
            eff_gaps = [(float(g.get("start_sec", 0.0)), float(g.get("end_sec", 0.0))) for g in gaps]
        else:
            cur_g = 0.0
            for bs, be in busy:
                if bs - cur_g >= 0.7:
                    eff_gaps.append((cur_g, bs))
                cur_g = max(cur_g, be)
            if chapter_duration - cur_g >= 0.7:
                eff_gaps.append((cur_g, chapter_duration))

        used_intervals: list[tuple[float, float]] = []
        freeze_times: list[float] = [c.start_sec for c in cues if c.freeze_frame]

        def _find_clean_gap_slot(
            target_t: float,
            est_d: float,
            max_dist: float,
            *,
            max_start_cap: float | None = None,
        ) -> float | None:
            """Search strictly FORWARD in [target_t, target_t + max_dist] without crossing visual_event_end_sec."""
            best_c: float | None = None
            best_d = 9999.0
            fit_d = est_d / 1.15
            lo_win = max(0.0, target_t)
            hi_win = min(chapter_duration - 1.5, target_t + max_dist)
            if max_start_cap is not None:
                hi_win = min(hi_win, max_start_cap)
            if hi_win < lo_win:
                return None
            for gs, ge in eff_gaps:
                if ge - gs < 0.7 or ge < lo_win or gs > hi_win:
                    continue
                cands: list[float] = [
                    max(lo_win, gs + 0.04),
                    min(ge - 0.4, max(lo_win, gs + 0.04)),
                ]
                t_scan = max(gs + 0.04, lo_win)
                scan_end = min(ge - 0.4, hi_win)
                while t_scan <= scan_end:
                    cands.append(t_scan)
                    t_scan += 0.25
                for cand in cands:
                    if cand < lo_win or cand > hi_win:
                        continue
                    dist = cand - target_t
                    if dist < 0.0 or dist > max_dist or dist >= best_d:
                        continue
                    if any(cand < ue and (cand + fit_d + 0.18) > us for us, ue in used_intervals):
                        continue
                    if compute_busy_overlap(cand, cand + fit_d, busy) <= 0.35:
                        best_d = dist
                        best_c = cand
            return best_c

        kept_cues: list[CommentaryCue] = []
        last_kept_end = 0.0
        for idx, cue in enumerate(cues):
            orig_t = float(cue.start_sec)
            est_dur = max(1.0, len(cue.text.split()) / 3.55)
            fit_dur = est_dur / 1.15
            if cue.freeze_frame:
                used_intervals.append((cue.start_sec, cue.start_sec + 0.8))
                last_kept_end = max(last_kept_end, cue.start_sec)
                kept_cues.append(cue)
                continue

            overlap = compute_busy_overlap(orig_t, orig_t + fit_dur, busy)
            crashes_prev = any(orig_t < ue and (orig_t + fit_dur + 0.18) > us for us, ue in used_intervals)
            if overlap <= 0.35 and not crashes_prev:
                used_intervals.append((orig_t, orig_t + fit_dur + 0.18))
                last_kept_end = max(last_kept_end, orig_t + fit_dur)
                kept_cues.append(cue)
                continue

            # Opening hook colliding with 0.0s dialogue -> promote to 00:00 opening freeze if budget permits
            if idx == 0 and orig_t <= 0.6 and non_cta_freezes < max_non_cta_freezes:
                cue.start_sec = 0.05
                cue.freeze_frame = True
                cue.freeze_duration_sec = round(min(3.2, max(1.5, est_dur + 0.55)), 2)
                non_cta_freezes += 1
                freeze_times.append(cue.start_sec)
                used_intervals.append((cue.start_sec, cue.start_sec + 0.8))
                last_kept_end = max(last_kept_end, cue.start_sec)
                kept_cues.append(cue)
                continue

            # Pass 1 (FORWARD-ONLY HARD CAP +1.8s for dialogue collision; +2.0s inside OPEN_GAP to clear prev cue tail)
            nudge_cap = 2.0 if (overlap <= 0.35 and crashes_prev) else 1.8
            ev_end_cap = (
                (float(cue.visual_event_end_sec) - 0.25)
                if cue.visual_event_end_sec is not None and float(cue.visual_event_end_sec) > orig_t + 0.25
                else None
            )
            best_cand = _find_clean_gap_slot(orig_t, est_dur, max_dist=nudge_cap, max_start_cap=ev_end_cap)
            if best_cand is not None:
                cue.start_sec = round(best_cand, 2)
                used_intervals.append((cue.start_sec, cue.start_sec + fit_dur + 0.18))
                last_kept_end = max(last_kept_end, cue.start_sec + fit_dur)
                kept_cues.append(cue)
                continue

            # Pass 2 (BOUNDED FREEZE <= orig_t + 2.45s): only wait for the SINGLE busy line containing orig_t!
            # If orig_t is already inside a short OPEN_GAP (not inside busy), freeze RIGHT AT orig_t (0.00s drift!).
            containing_end: float | None = None
            for bs, be in busy:
                if bs <= orig_t < be:
                    containing_end = be
                    break
            target_t = (
                round(max(0.2, min(chapter_duration - 1.5, containing_end + 0.06)), 2)
                if containing_end is not None
                else round(max(0.2, min(chapter_duration - 1.5, orig_t)), 2)
            )
            # Allow gap-breaker freeze inside true >=12s speech walls if dropping creates a >=12.5s silent dead zone!
            next_t = float(cues[idx + 1].start_sec) if (idx + 1 < len(cues)) else chapter_duration
            is_gap_breaker = has_dialogue_wall and (
                (target_t - last_kept_end) >= 10.5 or (next_t - last_kept_end) >= 12.5
            )
            eff_frz_cap = min(6, max_non_cta_freezes + 1) if is_gap_breaker else max_non_cta_freezes
            if (
                (target_t - orig_t) <= 2.45
                and non_cta_freezes < eff_frz_cap
                and all(abs(target_t - ft) >= min_freeze_spacing for ft in freeze_times)
            ):
                cue.start_sec = target_t
                cue.freeze_frame = True
                cue.freeze_duration_sec = round(min(3.2, max(1.5, est_dur + 0.55)), 2)
                non_cta_freezes += 1
                freeze_times.append(target_t)
                used_intervals.append((cue.start_sec, cue.start_sec + 0.8))
                last_kept_end = max(last_kept_end, cue.start_sec)
                kept_cues.append(cue)
                continue

            # Pass 3 (CLEAN DROP): NEVER push a cue >1.8s late or cascade into unrelated scenes!
            log.warning(
                "Dropping colliding cue %d at %.2fs (no forward open gap within +1.8s; post-line %.2fs ineligible for freeze) "
                "to prevent cue-cascade drift.",
                cue.cue_id,
                orig_t,
                target_t,
            )

        cues = kept_cues

    if cta_cue is not None:
        cues.append(cta_cue)

    cues.sort(key=lambda c: c.start_sec)

    # 3. Freeze-clock dead-air guard: a freeze pauses the raw movie clock (0.0s raw time elapses!).
    # If a mid-video freeze cue sits >2.2s before the next cue in an open gap, unfreeze it so Kiko talks
    # over live motion instead of leaving a 4-7s dead-air chasm; if needed, move that freeze slot onto a
    # tight-gap beat (<=2.2s to next cue) so >=2 crisp freezes remain with ZERO post-freeze dead air!
    if len(cues) >= 3 and chapter_duration >= 25.0:
        for i in range(len(cues) - 1):
            c = cues[i]
            if not c.freeze_frame or i == 0:
                continue
            raw_gap_after = float(cues[i + 1].start_sec) - float(c.start_sec)
            if raw_gap_after <= 2.2:
                continue
            est_d = max(1.2, len(c.text.split()) / 3.55)
            if busy and compute_busy_overlap(c.start_sec, c.start_sec + est_d, busy) > 0.35:
                continue
            # Only unfreeze if we still have >=2 freezes OR can swap onto a tight-gap mid-chapter cue!
            total_frz = sum(1 for x in cues if x.freeze_frame)
            if total_frz > 2:
                c.freeze_frame = False
                c.freeze_duration_sec = 0.0
                continue
            # Find the tightest-gap candidate cue (< raw_gap_after - 0.4 and <= 2.45s, >=4.5s away from other freezes)
            other_frz_ts = [float(x.start_sec) for k, x in enumerate(cues) if x.freeze_frame and k != i]
            swap_candidates: list[tuple[float, int]] = []
            for j in range(1, len(cues) - 1):
                if j == i or cues[j].freeze_frame:
                    continue
                gap_j = float(cues[j + 1].start_sec) - float(cues[j].start_sec)
                if (
                    gap_j <= 2.45
                    and gap_j < raw_gap_after - 0.4
                    and all(abs(float(cues[j].start_sec) - ft) >= 4.5 for ft in other_frz_ts)
                ):
                    swap_candidates.append((gap_j, j))
            if swap_candidates:
                swap_candidates.sort(key=lambda pair: pair[0])
                swap_idx = swap_candidates[0][1]
                c.freeze_frame = False
                c.freeze_duration_sec = 0.0
                est_dj = max(1.2, len(cues[swap_idx].text.split()) / 3.55)
                cues[swap_idx].freeze_frame = True
                cues[swap_idx].freeze_duration_sec = round(min(2.8, max(1.6, est_dj + 0.50)), 2)

        # Final-part tail guard: NEVER let cues[-1] freeze >1.5s before EOF (which leaves a silent dead tail!)
        if part_number == total_parts and cues[-1].freeze_frame:
            last_c = cues[-1]
            tail_rem = chapter_duration - float(last_c.start_sec)
            if tail_rem > 1.5:
                est_last_d = max(1.2, len(last_c.text.split()) / 3.55)
                if tail_rem <= 2.2:
                    last_c.start_sec = round(max(0.0, chapter_duration - 0.12), 2)
                elif (
                    not busy or compute_busy_overlap(last_c.start_sec, last_c.start_sec + est_last_d, busy) <= 0.35
                ) and (float(last_c.start_sec) + (est_last_d / 1.15) <= chapter_duration - 0.35):
                    last_c.freeze_frame = False
                    last_c.freeze_duration_sec = 0.0
                    if sum(1 for x in cues if x.freeze_frame) < 2:
                        other_frz_ts = [float(x.start_sec) for x in cues if x.freeze_frame]
                        cands = [
                            (float(cues[j + 1].start_sec) - float(cues[j].start_sec), j)
                            for j in range(1, len(cues) - 1)
                            if not cues[j].freeze_frame
                            and (float(cues[j + 1].start_sec) - float(cues[j].start_sec)) <= 2.45
                            and all(abs(float(cues[j].start_sec) - ft) >= 4.5 for ft in other_frz_ts)
                        ]
                        if cands:
                            cands.sort(key=lambda pair: pair[0])
                            s_idx = cands[0][1]
                            est_sj = max(1.2, len(cues[s_idx].text.split()) / 3.55)
                            cues[s_idx].freeze_frame = True
                            cues[s_idx].freeze_duration_sec = round(min(2.8, max(1.6, est_sj + 0.50)), 2)

    for new_id, c in enumerate(cues, start=1):
        c.cue_id = new_id

    updated = script.model_copy(deep=True)
    updated.cues = cues
    return updated


_PAYOFF_REACTION_RE = re.compile(
    r"\b(boom|bonk|smack|slap|hit|hits|crushed|squashed|evicted|launch|launched|flying|catapult|"
    r"flight|pelting|pelt|threw|throwing|chop|karate|rekt|flattened|splat|ouch|flinch|deserved|"
    r"knocked|slammed|smashed|headshot|orbit|airborne|lumber|revenge|payback|trap|log|rock|arrow|"
    r"nut|nuts|berry|apple|bird|butterfly|vine|snap|snapped|splatter|karma)\b",
    re.IGNORECASE,
)

_PLAY_BY_PLAY_OPENER_RE = re.compile(
    r"^(testing|snapping|stepping|peeking|walking|painting|aiming|holding|climbing|running|"
    r"standing|looking|grabbing|pulling|throwing|picking|watching|sitting|carrying|swinging|"
    r"crawling|tiptoeing|bending|tying|carving|sharpening|chasing|jumping|falling|gliding)\b",
    re.IGNORECASE,
)


def enforce_post_peak_reaction_timing(
    script: ChapterCommentaryScript,
    ordered_clips: list[dict[str, Any]],
    *,
    chapter_duration: float,
    reaction_lag_sec: float = 0.35,
    busy_intervals: list[tuple[float, float]] | list[list[float]] | None = None,
    max_gap_sec: float = 4.8,
) -> ChapterCommentaryScript:
    """Deterministically push early freeze-frame roasts & peak-impact reactions AFTER each clip's peak_chapter_sec.

    Guarantees Kiko NEVER freezes or fires a slapstick punchline 3-6s early during slow pre-action wind-up.
    Opening flash-forward hook (Cue 1) and final CTA cue are never shifted.
    """
    if not ordered_clips or len(script.cues) < 3:
        return script

    busy = normalize_busy_intervals(busy_intervals)
    cues = sorted((c.model_copy(deep=True) for c in script.cues), key=lambda c: float(c.start_sec))
    shifted_count = 0

    for cl in ordered_clips:
        role = str(cl.get("role", "")).strip().lower()
        if role in {"hook_flash_forward", "setup"}:
            continue
        pk_raw = cl.get("peak_chapter_sec")
        if pk_raw is None:
            continue
        cs = float(cl.get("chapter_start_sec", 0.0))
        ce = float(cl.get("chapter_end_sec", cs))
        pk = float(pk_raw)
        if (pk - cs) < 1.5 or (ce - pk) < 0.85:
            continue

        # Indices of mid-chapter cues (never Cue 0 hook or final CTA) falling inside this clip
        clip_indices = [
            i for i in range(1, len(cues) - 1) if (cs - 0.15) <= float(cues[i].start_sec) < (ce - 0.20)
        ]
        if not clip_indices:
            continue

        early_indices = [i for i in clip_indices if float(cues[i].start_sec) < (pk - 0.25)]
        if not early_indices:
            continue

        target_post_peak = round(min(chapter_duration - 0.55, ce - 0.35, pk + max(0.25, reaction_lag_sec)), 2)
        if target_post_peak <= cs + 0.3:
            continue

        has_post_peak_cue = any(float(cues[j].start_sec) >= (pk - 0.15) for j in clip_indices)
        # Walk from latest early cue backwards so we move the main freeze/reaction cleanly right after pk
        for idx in reversed(early_indices):
            cue = cues[idx]
            is_freeze = bool(cue.freeze_frame)
            is_sole_cue = len(clip_indices) == 1
            has_payoff_word = bool(_PAYOFF_REACTION_RE.search(cue.text or ""))
            is_far_early = (not has_post_peak_cue) and ((pk - float(cue.start_sec)) >= 1.5)
            if not (is_freeze or is_sole_cue or has_payoff_word or is_far_early):
                continue

            next_cue = cues[idx + 1]
            min_next_clearance = 0.30 if is_freeze else max(1.15, len(cue.text.split()) / 3.9)
            if float(next_cue.start_sec) - target_post_peak < min_next_clearance:
                continue

            prev_cue = cues[idx - 1]
            prev_dur = 0.0 if prev_cue.freeze_frame else max(1.0, len(prev_cue.text.split()) / 3.55)
            prev_end = float(prev_cue.start_sec) + prev_dur
            # Always shift freeze roasts onto the actual peak frame; bound non-freeze shifts so dead-air stays legal
            if not is_freeze and (target_post_peak - prev_end) > (max_gap_sec + 0.15):
                continue

            est_dur = max(1.0, len(cue.text.split()) / 3.65)
            if not is_freeze and busy and compute_busy_overlap(target_post_peak, target_post_peak + est_dur, busy) > 0.35:
                continue

            old_t = float(cue.start_sec)
            if target_post_peak > old_t + 0.20:
                cue.start_sec = target_post_peak
                cue.visual_event_sec = round(max(float(cue.visual_event_sec or 0.0), pk), 2)
                if cue.visual_event_end_sec is None or float(cue.visual_event_end_sec) < cue.visual_event_sec:
                    cue.visual_event_end_sec = round(max(cue.visual_event_sec, ce), 2)
                shifted_count += 1
                log.info(
                    "Post-peak sync guard shifted %s cue %d from %.2fs -> %.2fs (peak=%.2fs, clip=[%.1f-%.1f]s).",
                    "FREEZE" if is_freeze else "reaction",
                    cue.cue_id,
                    old_t,
                    target_post_peak,
                    pk,
                    cs,
                    ce,
                )
                break

    if shifted_count == 0:
        return script

    cues.sort(key=lambda c: float(c.start_sec))
    for new_id, c in enumerate(cues, start=1):
        c.cue_id = new_id
    out = script.model_copy(deep=True)
    out.cues = cues
    return out


def _estimate_max_silent_gap(cues: list[CommentaryCue], chapter_duration_sec: float) -> tuple[float, float]:
    """Return (max_silent_gap_sec, gap_start_sec) across estimated cue placements."""
    if not cues:
        return round(chapter_duration_sec, 2), 0.0
    ordered = sorted(cues, key=lambda c: c.start_sec)
    max_gap = float(ordered[0].start_sec)
    max_gap_at = 0.0
    prev_end = 0.0
    for c in ordered:
        gap = float(c.start_sec) - prev_end
        if gap > max_gap:
            max_gap = gap
            max_gap_at = prev_end
        est_dur = 0.0 if c.freeze_frame else max(1.0, len(c.text.split()) / 3.40)
        prev_end = max(prev_end, float(c.start_sec) + est_dur)
    tail_gap = max(0.0, chapter_duration_sec - prev_end)
    if tail_gap > max_gap:
        max_gap = tail_gap
        max_gap_at = prev_end
    return round(max_gap, 2), round(max_gap_at, 1)


def prune_excess_commentary_cues(
    script: ChapterCommentaryScript,
    chapter_duration_sec: float,
    *,
    max_share: float = 0.38,
    target_share: float | None = None,
    max_gap_sec: float = 10.5,
    min_cues: int = 5,
    timings: list[dict[str, Any]] | None = None,
    expanded_duration_sec: float | None = None,
) -> tuple[ChapterCommentaryScript, list[int]]:
    """Deterministically drop the tightest-spaced non-freeze mid-chapter cues when talk share exceeds max_share.

    Always preserves Cue 1 (opening hook), the final CTA cue, and freeze_frame=true roast moments so
    story structure stays intact while guaranteeing commentary never balloons past the sparse budget.
    """
    if len(script.cues) <= min_cues or chapter_duration_sec <= 0.0:
        return script, []

    dur_by_cid: dict[int, float] = {}
    if timings:
        for t in timings:
            cid = int(t.get("cue_id", 0))
            d = max(0.0, float(t.get("end_sec", 0.0)) - float(t.get("start_sec", 0.0)))
            if d > 0.0:
                dur_by_cid[cid] = d

    cues = sorted((c.model_copy(deep=True) for c in script.cues), key=lambda c: float(c.start_sec))

    def _cue_dur(c: CommentaryCue) -> float:
        return dur_by_cid.get(int(c.cue_id), max(1.0, len(c.text.split()) / 3.45))

    def _total_dur(cur: list[CommentaryCue]) -> float:
        if expanded_duration_sec is not None and expanded_duration_sec > 0.0:
            return float(expanded_duration_sec)
        est_frz = sum(min(3.5, max(1.5, float(c.freeze_duration_sec or 2.0))) for c in cur if c.freeze_frame)
        return max(1.0, float(chapter_duration_sec) + est_frz)

    def _share(cur: list[CommentaryCue]) -> float:
        return sum(_cue_dur(c) for c in cur) / _total_dur(cur)

    if _share(cues) <= max_share:
        return script, []

    stop_share = min(max_share, max(float(target_share), max_share - 0.04)) if target_share is not None else max_share - 0.02
    dropped_ids: list[int] = []

    while len(cues) > min_cues and _share(cues) > stop_share:
        candidates: list[tuple[int, float, float, int]] = []
        for i in range(1, len(cues) - 1):
            c = cues[i]
            if c.freeze_frame:
                continue
            prev_c = cues[i - 1]
            next_c = cues[i + 1]
            prev_raw_end = float(prev_c.start_sec) + (0.0 if prev_c.freeze_frame else _cue_dur(prev_c))
            resulting_gap = max(0.0, float(next_c.start_sec) - prev_raw_end)
            if resulting_gap <= max_gap_sec:
                tier = 0
            elif resulting_gap <= max_gap_sec + 2.0 and _share(cues) > max_share:
                tier = 1
            else:
                continue
            candidates.append((tier, round(resulting_gap, 3), -_cue_dur(c), i))
        if not candidates:
            break
        candidates.sort()
        drop_idx = candidates[0][3]
        dropped = cues.pop(drop_idx)
        dropped_ids.append(int(dropped.cue_id))
        if _share(cues) <= max_share and target_share is None:
            break

    if not dropped_ids:
        return script, []

    for new_id, c in enumerate(cues, start=1):
        c.cue_id = new_id
    out = script.model_copy(deep=True)
    out.cues = cues
    log.info(
        "Pruned %d excess mid-chapter cue(s) %s -> %d cues (est share %.1f%% <= %.0f%%).",
        len(dropped_ids),
        dropped_ids,
        len(cues),
        _share(cues) * 100.0,
        max_share * 100.0,
    )
    return out, dropped_ids


def validate_chapter_commentary(
    script: ChapterCommentaryScript,
    *,
    chapter_duration_sec: float | None = None,
    min_emotions: int = 5,
    require_freeze_frames: bool = False,
    min_commentary_share: float = 0.16,
    max_commentary_share: float = 0.72,
    max_silent_gap_sec: float = 18.0,
    strict_virality: bool = False,
    require_silent_beats: bool = False,
    has_twist: bool = True,
) -> list[str]:
    """Validate a ChapterCommentaryScript against placeholder, repetition, cliche, reviewer-voice, pacing, and diversity rules."""
    errors: list[str] = []
    cues = script.cues
    if not cues:
        return ["Script contains zero commentary cues."]

    if script.top_headline:
        hit = find_banned_phrase(script.top_headline)
        if hit:
            errors.append(f"top_headline uses banned cliche '{hit}': {script.top_headline!r}")
        norm_head = " ".join(re.sub(r"[^\w\s'-]", " ", script.top_headline.lower()).split())
        if norm_head in BANNED_GENERIC_HEADLINES:
            errors.append(
                f"top_headline is a banned vague title ({script.top_headline!r}); write an ultra-specific 4-5 word ALL CAPS headline about the funniest visual in this part!"
            )
        if strict_virality:
            # Count alphabetic/numeric words (ignore trailing emoji tokens)
            head_words = [w for w in script.top_headline.split() if re.search(r"[A-Za-z0-9]", w)]
            if len(head_words) > 5:
                errors.append(
                    f"top_headline has {len(head_words)} words ({script.top_headline!r}); keep it <= 5 punchy ALL CAPS words!"
                )

    for cta_field in ("mid_cta", "end_cta"):
        cta_val = str(getattr(script, cta_field, "") or "").strip()
        if not cta_val:
            continue
        hit_cta = find_banned_phrase(cta_val)
        if hit_cta:
            errors.append(f"{cta_field} uses banned cliche '{hit_cta}': {cta_val!r}")
        if not has_twist and re.search(r"(?i)\b(?:rate\s+this\s+twist|wait\s+for\s+the\s+twist)\b", cta_val):
            errors.append(
                f"{cta_field} promises a 'twist' ({cta_val!r}) when this part has no twist; match it to the real climax or debate!"
            )

    tokenized: list[tuple[int, set[str]]] = []
    participle_openers: list[int] = []
    screen_narration_ids: list[int] = []
    bridge_hits = 0
    for cue in cues:
        txt = cue.text.strip()
        if not txt:
            errors.append(f"Cue {cue.cue_id} has empty text.")
            continue
        if PLACEHOLDER_REGEX.search(txt):
            errors.append(f"Cue {cue.cue_id} contains forbidden placeholder text: {txt!r}")
        hit = find_banned_phrase(txt)
        if hit:
            errors.append(f"Cue {cue.cue_id} uses banned cliche '{hit}': {txt!r}")
        if _SCREEN_NARRATION_RE.search(txt):
            screen_narration_ids.append(cue.cue_id)
        if _PLAY_BY_PLAY_OPENER_RE.match(txt):
            participle_openers.append(cue.cue_id)
        if _BRIDGE_TRANSITION_RE.search(txt):
            bridge_hits += 1
        tokenized.append((cue.cue_id, _tokenize_words(txt)))

    # Also validate any structured speech beats against the banned-phrase blocklist.
    for b_idx, beat in enumerate(getattr(script, "beats", []) or [], start=1):
        if beat.type == "speech" and beat.text:
            b_hit = find_banned_phrase(beat.text)
            if b_hit and not any(b_hit in e for e in errors):
                errors.append(f"Beat {b_idx} uses banned cliche '{b_hit}': {beat.text!r}")

    if screen_narration_ids:
        errors.append(
            f"Cues {screen_narration_ids[:5]} read like screen narration ('Total panic as...', 'Look at those... flapping'); "
            "rewrite as a joke, judgment, exaggeration, or setup — never state what viewers can already see!"
        )

    # Reject robotic play-by-play narration spam (viewers have eyes — be a funny movie reviewer!)
    if len(participle_openers) >= 4:
        errors.append(
            f"Too many robotic play-by-play narration openers on cues {participle_openers[:6]} "
            "(e.g. 'Testing...', 'Snapping...', 'Walking...', 'Peeking...'); rewrite them as funny movie-reviewer reactions, roasts, or inner monologue!"
        )

    req_bridges = 2 if len(cues) >= 11 else 1
    if strict_virality and len(cues) >= 6 and bridge_hits < req_bridges:
        errors.append(
            f"Only {bridge_hits} connected transition bridge(s) across {len(cues)} cues; "
            f"add at least {req_bridges} short conversational bridge/open loop (e.g. 'Wait—it gets worse...', 'So naturally he doubles down.')!"
        )

    # Pairwise >70% token overlap rejection across whole script, plus >55% adjacent-cue echo rejection
    for i in range(len(tokenized)):
        id_a, tok_a = tokenized[i]
        if len(tok_a) < 3:
            continue
        for j in range(i + 1, len(tokenized)):
            id_b, tok_b = tokenized[j]
            if len(tok_b) < 3:
                continue
            inter = len(tok_a & tok_b)
            union = len(tok_a | tok_b)
            max_len = max(len(tok_a), len(tok_b))
            min_len = min(len(tok_a), len(tok_b))
            if (union > 0 and (inter / union) > 0.70) or (max_len > 0 and (inter / max_len) > 0.70):
                errors.append(
                    f"Cues {id_a} and {id_b} share >70% token overlap ({inter}/{max_len})."
                )
            elif j == i + 1 and min_len >= 3 and (inter / min_len) > 0.55:
                errors.append(
                    f"Adjacent cues {id_a} and {id_b} echo each other ({inter}/{min_len} shared words); make each cue a fresh reaction!"
                )

    # Emotion diversity across Kiko 3.0's 10 poses
    speaking_emotions = {c.emotion for c in cues}
    req_em = min(min_emotions, len(cues))
    if len(speaking_emotions) < req_em:
        errors.append(
            f"Only {len(speaking_emotions)} distinct emotions used ({sorted(speaking_emotions)}); "
            f"need at least {req_em} across Kiko poses (neutral/laughing/shocked/horrified/smug/hyped/sad/facepalm/disgusted/suspicious)."
        )

    # First cue viral hook check
    first_cue = min(cues, key=lambda c: c.start_sec)
    if first_cue.start_sec > 0.25:
        errors.append(f"Cue 1 starts at {first_cue.start_sec:.2f}s; must start at 0.0s for instant viral hook.")

    # Freeze-frame, silent-beat, pacing gap & estimated presence checks on full-length chapters
    if chapter_duration_sec is not None and chapter_duration_sec >= 35.0:
        freeze_cues = [c for c in cues if c.freeze_frame]
        if require_freeze_frames and len(freeze_cues) < 2:
            errors.append(
                f"Expected 2-3 freeze_frame=true roast cues, got {len(freeze_cues)}."
            )
        if require_silent_beats:
            s_beats = [b for b in (getattr(script, "beats", []) or []) if b.type == "silence"]
            if len(s_beats) < 2:
                errors.append(
                    f"Expected 3-4 explicit silent reaction beats (1.5-2.5s each) in silent_beats, got {len(s_beats)}."
                )
            else:
                bad_durs = [b.duration for b in s_beats if not (1.40 <= float(b.duration or 0.0) <= 2.65)]
                if bad_durs:
                    errors.append(
                        f"Silent reaction beat durations {bad_durs} outside 1.5-2.5s target window."
                    )
        min_cues = max(5, min(8, int(chapter_duration_sec // 10.5)))
        if len(cues) < min_cues:
            errors.append(
                f"Too few cues ({len(cues)}) for a {chapter_duration_sec:.0f}s chapter (need >= {min_cues}); "
                f"add punchy 5-8 word reaction cues so silent gaps stay <= {max_silent_gap_sec:.1f}s!"
            )

        max_gap, gap_at = _estimate_max_silent_gap(cues, chapter_duration_sec)
        if max_gap > max_silent_gap_sec:
            mid_t = round(gap_at + max_gap * 0.5, 1)
            errors.append(
                f"Max silent gap between cues is {max_gap:.1f}s (> {max_silent_gap_sec:.1f}s) from {gap_at:.1f}s to {gap_at + max_gap:.1f}s; "
                f"ADD a crisp 5-8 word reaction cue around {mid_t:.1f}s (strictly AFTER the visual moment appears)!"
            )

        total_words = sum(len(c.text.split()) for c in cues)
        est_talk = sum(max(1.0, len(c.text.split()) / 3.45) for c in cues)
        est_freeze = sum(min(3.5, max(1.5, c.freeze_duration_sec)) for c in freeze_cues)
        est_total = max(1.0, chapter_duration_sec + est_freeze)
        est_share = est_talk / est_total
        if est_share < min_commentary_share:
            mid_share = min(max_commentary_share - 0.04, max(min_commentary_share + 0.08, 0.28))
            needed_words = round(mid_share * est_total * 3.45)
            deficit = max(10, needed_words - total_words)
            errors.append(
                f"Estimated commentary share {est_share:.0%} ({total_words} words) is too low (<{min_commentary_share:.0%}); "
                f"ADD ~{deficit} MORE WORDS across 1-2 crisp 5-8 word reaction cues."
            )
        elif est_share > max_commentary_share:
            tgt_words = max(45, round((max_commentary_share - 0.08) * est_total * 3.45))
            errors.append(
                f"Estimated commentary share {est_share:.0%} ({total_words} words, {len(cues)} cues) is TOO HIGH (>{max_commentary_share:.0%}); "
                f"DROP the weakest filler cues and tighten lines to 5-8 words (~{tgt_words} total words) so 65%-75% of the cartoon breathes cleanly!"
            )

    return errors


def _pick_emphasis_word(text: str, given: str) -> str:
    tokens = [w.strip(".,!?;:\"'—–-") for w in text.split() if w.strip(".,!?;:\"'—–-")]
    if not tokens:
        return ""
    given_norm = re.sub(r"[^a-z0-9]", "", given.lower())
    if given_norm:
        for tok in tokens:
            if re.sub(r"[^a-z0-9]", "", tok.lower()) == given_norm:
                return tok.upper()
    candidates = [t for t in tokens if t.lower() not in _STOPWORDS and len(t) >= 4]
    chosen = max(candidates or tokens, key=len)
    return chosen.upper()


def _mock_commentary_script(
    chapter_slice: ChapterSlice,
    work_title: str,
    *,
    genre_hint: str = "comedy",
    top_headline: str = "",
) -> ChapterCommentaryScript:
    """Deterministic valid non-placeholder script used ONLY when mock_llm=True in unit tests."""
    dur = chapter_slice.duration_sec
    templates = [
        ("Hold up, nobody brings a heavy cricket bat on a quiet camp hike!", "BAT", "smug", "suspicious", False, 0.0),
        ("Wait a second, those tiny glowing spores are literally plotting behind his boots.", "PLOTTING", "suspicious", "shocked", False, 0.0),
        ("Freeze right there—that smirk screams zero survival instincts!", "SURVIVAL", "laughing", "smug", True, 2.2),
        ("Ew, why did he wipe gross forest slime straight onto his jacket sleeve?", "SLIME", "disgusted", "facepalm", False, 0.0),
        ("Oh no, the cute forest critters just flipped into full ambush formation!", "AMBUSH", "horrified", "shocked", True, 2.2),
        ("Wait till you see what erupts next—Part 2 is live right now!", "ERUPTS", "hyped", "shocked", True, 2.4),
    ]
    n_cues = min(len(templates), max(5, int(dur // 2.5)))
    chosen = templates[:n_cues]
    step = max(1.8, (dur - 1.5) / max(1, len(chosen)))
    cues: list[CommentaryCue] = []
    for i, (txt, emp, em, pem, is_frz, fdur) in enumerate(chosen):
        if i == 0:
            st = 0.0
        elif i == len(chosen) - 1 and chapter_slice.part_number < chapter_slice.total_parts and dur >= 15.0:
            st = round(dur - 0.12, 2)
        else:
            st = round(min(dur - 0.8, i * step), 2)
        allow_frz = is_frz and dur >= 10.0 and (st >= 1.5 or st == 0.05)
        cues.append(
            CommentaryCue(
                cue_id=i + 1,
                start_sec=st,
                max_duration_sec=round(max(1.5, step - 0.3), 2),
                text=txt,
                emphasis_word=emp,
                emotion=em,  # type: ignore[arg-type]
                pause_emotion=pem,  # type: ignore[arg-type]
                freeze_frame=allow_frz,
                freeze_duration_sec=fdur if allow_frz else 0.0,
            )
        )
    genre = genre_hint if genre_hint in _GENRE_VOICES else "comedy"
    v_name, v_rate = _GENRE_VOICES[genre]
    default_end_cta = (
        f"FOLLOW FOR PART {chapter_slice.part_number + 1} • DROPS TOMORROW"
        if chapter_slice.part_number < chapter_slice.total_parts
        else "RATE THAT ENDING 1-10"
    )
    mock_beats = build_structured_beats(cues, None, dur, min_silent_beats=0)
    return ChapterCommentaryScript(
        part_number=chapter_slice.part_number,
        genre=genre,  # type: ignore[arg-type]
        voice_name=v_name,
        voice_rate=v_rate,
        chapter_title=f"{work_title} (Part {chapter_slice.part_number}/{chapter_slice.total_parts})",
        top_headline=top_headline or chapter_slice.top_headline or "CRICKET BAT IN HAUNTED WOODS",
        mid_cta="WOULD YOU CAMP IN THESE WOODS?",
        end_cta=default_end_cta,
        cliffhanger_summary=(
            "The forest creatures turn menacing right as night falls."
            if chapter_slice.part_number < chapter_slice.total_parts
            else ""
        ),
        cues=cues,
        beats=mock_beats,
    )


def generate_chapter_commentary(
    contact_sheet_path: Path | list[Path] | None,
    chapter_slice: ChapterSlice,
    work_title: str,
    config: dict[str, Any],
    *,
    video_proxy_path: Path | None = None,
    subtitles_text: str = "",
    dialogue_timeline: str = "",
    busy_intervals: list[tuple[float, float]] | list[list[float]] | None = None,
    open_gaps: list[dict[str, float]] | None = None,
    scene_cuts: list[float] | None = None,
    last_movie_word_end: float = 0.0,
    previous_cliffhanger: str = "",
    next_cliffhanger_goal: str = "",
    genre_hint: str = "",
    top_headline: str = "",
    story_blueprint: Any = None,
    part_plan: Any = None,
    ordered_clips: list[dict[str, Any]] | None = None,
    mock_llm: bool = False,
    extra_feedback: str = "",
    previous_script_json: str = "",
) -> ChapterCommentaryScript:
    """Generate a Story-First grounded ChapterCommentaryScript by watching the MP4 proxy alongside StoryBlueprint.

    Fail-fast: when mock_llm=False, NEVER silently falls back to mock/placeholder lines.
    """
    dur = chapter_slice.duration_sec
    if mock_llm:
        script = _mock_commentary_script(
            chapter_slice, work_title, genre_hint=genre_hint or "comedy", top_headline=top_headline
        )
        if part_plan is not None and script.cues:
            hk = part_plan.kiko_viral_hook
            script.cues[0].start_sec = 0.0
            script.cues[0].text = hk.hook_text
            script.cues[0].emotion = hk.kiko_emotion_state
            script.cues[0].max_duration_sec = min(3.0, max(1.8, float(hk.hook_duration_sec)))
        errs = validate_chapter_commentary(script, chapter_duration_sec=None, min_emotions=5)
        if errs:
            raise RuntimeError(f"Mock commentary script failed validation: {errs}")
        return script

    sheets: list[Path] = []
    if video_proxy_path is None and contact_sheet_path is not None:
        sheets = [contact_sheet_path] if isinstance(contact_sheet_path, Path) else list(contact_sheet_path)

    sys_prompt = _PROMPT_PATH.read_text(encoding="utf-8") if _PROMPT_PATH.exists() else ""

    gaps_str = ""
    if open_gaps:
        gap_lines = [
            f"  - {g['start_sec']:.1f}s to {g['end_sec']:.1f}s ({g['duration_sec']:.1f}s OPEN_GAP)"
            for g in open_gaps
            if g.get("duration_sec", 0.0) >= 0.85
        ]
        gaps_str = "\n".join(gap_lines[:45])

    cc_cfg = config.get("chapter_commentary", {})
    max_gap_cfg = float(cc_cfg.get("max_silent_gap_sec", 10.5))
    max_imp_cfg = float(cc_cfg.get("max_impact_gap_sec", 13.0))
    reaction_lag_sec = float(cc_cfg.get("reaction_lag_sec", 0.65))
    min_share_cfg = float(cc_cfg.get("min_commentary_share", 0.18))
    max_share_cfg = float(cc_cfg.get("max_commentary_share", 0.38))
    tgt_rng = cc_cfg.get("target_commentary_share_range", [0.24, 0.34])
    if isinstance(tgt_rng, (list, tuple)) and len(tgt_rng) >= 2:
        target_lo = float(tgt_rng[0])
        target_hi = float(tgt_rng[1])
    else:
        target_lo = max(min_share_cfg, 0.24)
        target_hi = min(max_share_cfg, 0.34)
    target_mid = 0.5 * (target_lo + target_hi)
    min_sb_cfg = int(cc_cfg.get("min_silent_reaction_beats", 3))
    max_sb_cfg = int(cc_cfg.get("max_silent_reaction_beats", 4))
    sb_dur_rng = cc_cfg.get("silent_beat_duration_sec", [1.5, 2.5])
    sb_lo = float(sb_dur_rng[0]) if isinstance(sb_dur_rng, (list, tuple)) and len(sb_dur_rng) >= 2 else 1.5
    sb_hi = float(sb_dur_rng[1]) if isinstance(sb_dur_rng, (list, tuple)) and len(sb_dur_rng) >= 2 else 2.5
    sfx_max_cfg = int(cc_cfg.get("meme_sfx_max_per_part", 5))

    blueprint_block = ""
    if story_blueprint is not None:
        bp_lines = [
            "GROUNDED FULL-MOVIE STORY_BLUEPRINT (true plot & character facts — do NOT invent fake subplots!):",
            f"- LOGLINE: {story_blueprint.logline}",
        ]
        full_plot = getattr(story_blueprint, "complete_plot_summary", "") or ""
        if full_plot:
            bp_lines.append(f"- COMPLETE_PLOT_SUMMARY: {full_plot}")
        bp_lines.extend(
            [
                f"- CHARACTERS: {', '.join(story_blueprint.characters)}",
                f"- SETUP: {story_blueprint.setup.description}",
                f"- INCITING_INCIDENT: {story_blueprint.inciting_incident.description}",
                f"- TURNING_POINT: {story_blueprint.turning_point_cliffhanger.description}",
                f"- CLIMAX: {story_blueprint.climax.description}",
                f"- RESOLUTION_PAYOFF: {story_blueprint.resolution_payoff.description}",
            ]
        )
        chain = list(getattr(story_blueprint, "causal_chain", []) or [])
        if chain:
            bp_lines.append("- CAUSAL_CHAIN (so first-time viewers NEVER ask 'why did that happen?'):")
            for step in chain[:12]:
                bp_lines.append(f"    * {step}")
        if part_plan is not None:
            hk = part_plan.kiko_viral_hook
            bp_lines.extend(
                [
                    "",
                    "MANDATORY CUE 1 (t = 0.0s KIKO_VIRAL_HOOK — USE THIS EXACT HOOK & EMOTION!):",
                    f"- hook_text: \"{hk.hook_text}\"",
                    f"- kiko_emotion_state: \"{hk.kiko_emotion_state}\"",
                    f"- hook_duration_sec: {float(hk.hook_duration_sec):.2f}s (plays over Clip 0 flash-forward at 0.0s..{float(hk.hook_duration_sec):.2f}s!)",
                ]
            )
        if ordered_clips:
            bp_lines.append("")
            bp_lines.append(
                "ORDERED_CLIPS TIMELINE (ON_SCREEN = verified from real frames of THIS video — trust it over any plot text!). "
                "EVERY cue MUST react to the clip that is ON SCREEN at that cue's start_sec (never to a previous/next clip), "
                f"use the correct character for that clip, and for every peak gag/hit START AT OR AFTER PEAK@XX.Xs + {reaction_lag_sec:.2f}s:"
            )
            for cl in ordered_clips:
                imp_tag = " [ALLOW_IMPACT_PAUSE]" if cl.get("allow_impact_pause") else ""
                pk_ch = cl.get("peak_chapter_sec")
                pk_tag = (
                    f" PEAK@{float(pk_ch):.1f}s (react >= {float(pk_ch) + reaction_lag_sec:.1f}s!)"
                    if pk_ch is not None
                    else ""
                )
                fun_s = float(cl.get("funny_score", 0.0) or 0.0)
                act_s = float(cl.get("action_score", 0.0) or 0.0)
                score_tag = f" fun={fun_s:.0f}/10 act={act_s:.0f}/10" if (fun_s >= 5.0 or act_s >= 5.0) else ""
                desc_tag = "ON_SCREEN" if cl.get("visual_verified") else "hint"
                bp_lines.append(
                    f"  - CLIP {cl.get('clip_id', '?')} [{float(cl['chapter_start_sec']):05.1f}s-{float(cl['chapter_end_sec']):05.1f}s] "
                    f"ROLE={cl.get('role', 'story')}{pk_tag}{score_tag}{imp_tag}: {desc_tag}=\"{cl.get('visual_description', '')}\" "
                    f"(Why it matters: {cl.get('story_purpose', '')})"
                )
        blueprint_block = "\n".join(bp_lines) + "\n\n"

    timeline_block = (
        dialogue_timeline.strip()
        or subtitles_text.strip()
        or f"(Dialogue-free / visual storytelling — act as a SPARSE funny MOVIE REVIEWER reacting AFTER the funniest gags only, gaps <= {max_gap_cfg:.1f}s, up to {max_imp_cfg:.1f}s on impact build-ups!)"
    )
    headline_str = top_headline or chapter_slice.top_headline or ""
    is_tight_short = story_blueprint is not None or dur <= 82.0
    # Sparse sniper commentary (~50% reduction): target 24%-34% speech density so 65%-76% of the cartoon breathes.
    target_words = max(48, round(target_mid * dur * 3.15)) if is_tight_short else max(55, round(target_mid * (dur + 6.0) * 3.15))
    min_cue_tgt = max(6, round(dur / 10.5))
    max_cue_tgt = max(min_cue_tgt + 3, round(dur / 7.2))
    max_gap_note = (
        f"max silent gap <= {max_gap_cfg:.1f}s (up to {max_imp_cfg:.1f}s on impact build-ups), PLUS {min_sb_cfg}-{max_sb_cfg} explicit {sb_lo:.1f}-{sb_hi:.1f}s silent_beats on peak physical gags!"
        if is_tight_short
        else f"max silent gap <= {max(12.0, max_gap_cfg):.1f}s!"
    )
    cta_anchor = round(min(dur, max(dur - 0.12, last_movie_word_end + 0.30)), 2) if last_movie_word_end > 0.0 else round(dur - 0.12, 2)
    cta_rule = (
        f"MANDATORY ENDING CTA TIMESTAMP: {cta_anchor:.2f}s (freeze_frame=true, freeze_duration_sec=2.2, sfx='none') — strictly AFTER final movie action! Say 'tomorrow' ONLY (NEVER mention any clock time)."
        if chapter_slice.part_number < chapter_slice.total_parts
        else "FINAL PART: react to the RESOLUTION_PAYOFF punchline right before credits, then match `end_cta` & ask viewers to follow for tomorrow's film (NEVER mention any clock time)."
    )
    has_twist_in_story = bool(
        isinstance(story_blueprint, dict) and bool(story_blueprint.get("main_twists"))
    ) or (chapter_slice.part_number == chapter_slice.total_parts and not isinstance(story_blueprint, dict))
    meta = (
        f"WORK_TITLE: {work_title}\n"
        f"GENRE_HINT: {genre_hint or 'auto-detect'}\n"
        f"PART_NUMBER: {chapter_slice.part_number}/{chapter_slice.total_parts}\n"
        f"TOP_HEADLINE_HINT (replace if >5 words or vague!): {headline_str}\n"
        f"CHAPTER_DURATION_SEC: {dur:.2f}s\n"
        f"HAS_GENUINE_TWIST: {'yes' if has_twist_in_story else 'no (NEVER write RATE THIS TWIST!)'}\n"
        f"{cta_rule}\n"
        f"TARGET_SPEECH_DENSITY: {target_lo:.0%}-{target_hi:.0%} of runtime (HARD MAX {max_share_cfg:.0%}, ~{target_words} total words across {min_cue_tgt}-{max_cue_tgt} crisp 5-8 word reactions; SKIP filler transitions! {max_gap_note})\n"
        f"MANDATORY_SILENT_BEATS: output {min_sb_cfg} to {max_sb_cfg} entries in `silent_beats` (each {sb_lo:.1f}-{sb_hi:.1f}s right on peak physical comedy/crashes, zero overlapping spoken cues)\n"
        f"MEME_SFX_BUDGET: pick tasteful `sfx` from {['none', 'pop', *meme_sfx.MEME_SFX_NAMES[1:]]} on 3-{sfx_max_cfg} peak moments only (use 'none' elsewhere!)\n"
        f"PREVIOUS_CLIFFHANGER: {previous_cliffhanger or 'None (Part 1 opening)'}\n"
        f"NEXT_CLIFFHANGER_GOAL: {next_cliffhanger_goal or 'Deliver the true final payoff'}\n\n"
        f"{blueprint_block}"
        f"OPEN_GAPS (best windows for freeze_frame=false cues):\n{gaps_str or '  (see timeline below)'}\n\n"
        f"DIALOGUE_TIMELINE:\n{timeline_block[:7000]}"
    )

    min_emotions = int(cc_cfg.get("min_distinct_emotions", 5))
    last_errors: list[str] = [extra_feedback] if extra_feedback else []
    prev_json = previous_script_json
    best_borderline: tuple[tuple[int, int], ChapterCommentaryScript] | None = None

    for attempt in range(1, 6):
        feedback = ""
        if last_errors:
            feedback = (
                "\n\nYOUR PREVIOUS JSON FAILED QUALITY VALIDATION. FIX EVERY ERROR BELOW:\n- "
                + "\n- ".join(last_errors)
            )
            if prev_json:
                feedback += f"\n\nPREVIOUS JSON TO FIX:\n{prev_json[:5000]}"

        data = call_gemini_structured(
            f"{sys_prompt}\n\n{meta}{feedback}",
            sheets,
            _GeminiChapterCommentaryScript,
            config,
            video_path=video_proxy_path,
            label=f"chapter_commentary_part{chapter_slice.part_number}_attempt{attempt}",
        )
        prev_json = json.dumps(data, indent=2)

        raw_silent_beats = list(data.pop("silent_beats", []) or [])
        raw_cues = sorted(data.get("cues", []), key=lambda x: float(x.get("start_sec", 0.0)))
        norm_cues: list[dict[str, Any]] = []
        for idx, c in enumerate(raw_cues, start=1):
            st = max(0.0, min(dur, float(c.get("start_sec", 0.0))))
            if idx == 1:
                st = 0.0
            ev_s_raw = c.get("visual_event_sec")
            ev_e_raw = c.get("visual_event_end_sec")
            ev_s = round(max(0.0, min(dur, float(ev_s_raw))), 2) if ev_s_raw is not None else None
            ev_e = round(max(0.0, min(dur, float(ev_e_raw))), 2) if ev_e_raw is not None else None
            if ev_s is not None and ev_e is not None and ev_e < ev_s:
                ev_e = ev_s
            max_d = max(1.0, float(c.get("max_duration_sec", 3.2)))
            is_frz = bool(c.get("freeze_frame", False))
            fdur = float(c.get("freeze_duration_sec", 0.0)) if is_frz else 0.0
            if is_frz:
                fdur = round(min(2.6 if is_tight_short else 4.0, max(1.4, fdur or 2.0)), 2)
            txt = strip_release_clock_time(str(c.get("text", "")).strip())
            emo = str(c.get("emotion", "neutral")).strip().lower()
            sfx_val = meme_sfx.normalize_sfx_name(c.get("sfx"))
            # Enforce locked 0.0s Kiko viral hook timing/energy on Cue 1 when part_plan is provided
            if idx == 1 and part_plan is not None:
                hk = part_plan.kiko_viral_hook
                if emo in ("neutral", "idle", "sad", "facepalm"):
                    emo = str(hk.kiko_emotion_state)
                if len(txt.split()) < 5 or len(txt.split()) > 14 or any(
                    txt.lower().startswith(b)
                    for b in ("hey guys", "welcome back", "today we", "in this movie", "let's check")
                ):
                    txt = str(hk.hook_text)
                max_d = min(2.8, max(1.8, float(hk.hook_duration_sec)))
                is_frz = False
                fdur = 0.0
                ev_s = 0.0
                ev_e = round(float(hk.hook_duration_sec), 2)
            norm_cues.append(
                {
                    "cue_id": idx,
                    "start_sec": round(st, 2),
                    "max_duration_sec": round(max_d, 2),
                    "text": txt,
                    "emphasis_word": _pick_emphasis_word(txt, str(c.get("emphasis_word", ""))),
                    "emotion": emo,
                    "pause_emotion": c.get("pause_emotion", "suspicious" if idx == 1 else "neutral"),
                    "freeze_frame": is_frz,
                    "freeze_duration_sec": fdur,
                    "visual_event_sec": ev_s,
                    "visual_event_end_sec": ev_e,
                    "sfx": sfx_val,
                }
            )

        data["part_number"] = int(chapter_slice.part_number)
        data["cues"] = norm_cues

        # Prefer Gemini's ultra-specific <=5 word ALL CAPS headline over generic/banned blueprint hints.
        cand_head = " ".join(str(data.get("top_headline") or "").strip().upper().split())
        hint_head = " ".join(str(headline_str or "").strip().upper().split())

        def _is_good_headline(h: str) -> bool:
            if not h:
                return False
            if find_banned_phrase(h):
                return False
            norm_h = " ".join(re.sub(r"[^\w\s'-]", " ", h.lower()).split())
            if norm_h in BANNED_GENERIC_HEADLINES:
                return False
            words_h = [w for w in h.split() if re.search(r"[A-Za-z0-9]", w)]
            return 2 <= len(words_h) <= 5

        if _is_good_headline(cand_head):
            data["top_headline"] = cand_head
        elif _is_good_headline(hint_head):
            data["top_headline"] = hint_head
        elif cand_head:
            data["top_headline"] = cand_head
        else:
            data["top_headline"] = hint_head or f"{work_title.upper()[:28]} PART {chapter_slice.part_number}"

        # Normalize mid_cta and end_cta (strip clock times, enforce ALL CAPS, truthful defaults).
        mid_cta_raw = strip_release_clock_time(" ".join(str(data.get("mid_cta") or "").strip().upper().split()))
        end_cta_raw = strip_release_clock_time(" ".join(str(data.get("end_cta") or "").strip().upper().split()))
        if not end_cta_raw:
            end_cta_raw = (
                f"FOLLOW FOR PART {chapter_slice.part_number + 1} • DROPS TOMORROW"
                if chapter_slice.part_number < chapter_slice.total_parts
                else "RATE THAT ENDING 1-10"
            )
        data["mid_cta"] = mid_cta_raw[:54]
        data["end_cta"] = end_cta_raw[:54]

        script = ChapterCommentaryScript(**data)
        if genre_hint in _GENRE_VOICES:
            script.genre = genre_hint  # type: ignore[assignment]
        v_name, v_rate = _GENRE_VOICES.get(script.genre, ("en-US-ChristopherNeural", "+8%"))
        script.voice_name = v_name
        script.voice_rate = v_rate

        # Deterministic post-generation scene-cut alignment, forward-only collision resolver & ending CTA placement
        pre_drop_cues = [(c.start_sec, c.text[:45]) for c in script.cues]
        script = resolve_dialogue_collisions_and_cta(
            script,
            chapter_duration=dur,
            busy_intervals=busy_intervals,
            open_gaps=open_gaps,
            part_number=chapter_slice.part_number,
            total_parts=chapter_slice.total_parts,
            last_movie_word_end=last_movie_word_end,
            scene_cuts=scene_cuts,
            reaction_lag_sec=reaction_lag_sec,
        )
        # Hard guard: NEVER let freeze roasts or impact reactions fire 3-6s BEFORE the clip's visual peak!
        if ordered_clips:
            script = enforce_post_peak_reaction_timing(
                script,
                ordered_clips,
                chapter_duration=dur,
                reaction_lag_sec=reaction_lag_sec,
                busy_intervals=busy_intervals,
                max_gap_sec=max_imp_cfg,
            )
        kept_texts = {c.text[:45] for c in script.cues}
        dropped_ts = [f"{t:.1f}s" for t, snip in pre_drop_cues if snip not in kept_texts]

        cc_cfg_v = config.get("chapter_commentary", {})
        eff_min_share = float(cc_cfg_v.get("min_commentary_share", min_share_cfg))
        eff_max_share = float(cc_cfg_v.get("max_commentary_share", max_share_cfg))
        min_sb = int(cc_cfg_v.get("min_silent_reaction_beats", min_sb_cfg))
        max_sb = int(cc_cfg_v.get("max_silent_reaction_beats", max_sb_cfg))
        script.beats = build_structured_beats(
            script.cues,
            raw_silent_beats,
            dur,
            min_silent_beats=min_sb if dur >= 35.0 else 0,
            max_silent_beats=max_sb,
        )

        eff_max_gap = (
            float(cc_cfg_v.get("max_silent_gap_sec", 10.5))
            if (story_blueprint is not None or part_plan is not None)
            else float(cc_cfg_v.get("max_silent_gap_sec", 18.0))
        )
        errs = validate_chapter_commentary(
            script,
            chapter_duration_sec=dur,
            min_emotions=min_emotions,
            require_freeze_frames=(dur >= 35.0),
            min_commentary_share=eff_min_share,
            max_commentary_share=eff_max_share,
            max_silent_gap_sec=eff_max_gap,
            strict_virality=True,
            require_silent_beats=(dur >= 35.0),
            has_twist=has_twist_in_story,
        )
        if not errs:
            return script

        # Preserve cleanest script with ZERO hard content errors (placeholder / cliche / repetition / <2 freezes)
        hard_err = any(
            tok in e.lower()
            for e in errs
            for tok in ("placeholder", "banned cliche", "70% token overlap", "empty text", "zero commentary", "freeze_frame=true roast")
        )
        if not hard_err:
            wc = sum(len(c.text.split()) for c in script.cues)
            rank_score = (-len(errs), -abs(wc - target_words))
            if best_borderline is None or rank_score > best_borderline[0]:
                best_borderline = (rank_score, script)

        # Show Gemini the POST-resolver surviving JSON & exact dropped timestamps so it places new cues cleanly!
        prev_json = script.model_dump_json(indent=2)
        if dropped_ts:
            errs.append(
                f"{len(dropped_ts)} of your cues were DROPPED for colliding with BUSY_DIALOGUE at {', '.join(dropped_ts[:8])}. "
                "DO NOT place non-freeze cues inside BUSY_DIALOGUE! Place sparse 5-8 word cues inside OPEN_GAP windows "
                "(spaced ~6-9s apart) OR set freeze_frame=true right after a spoken line."
            )
        last_errors = errs
        log.warning(
            "Chapter commentary attempt %d/5 failed validation: %s",
            attempt,
            errs,
        )

    if best_borderline is not None:
        best_wc = sum(len(c.text.split()) for c in best_borderline[1].cues)
        log.warning(
            "Proceeding with cleanest zero-cliche script (%d words, target=%d, %d minor warnings) to real edge-tts & QA gate.",
            best_wc,
            target_words,
            -best_borderline[0][0],
        )
        return best_borderline[1]

    raise RuntimeError(
        f"Chapter commentary failed quality validation after 5 attempts: {last_errors}"
    )


class _GeminiGapFillCueWire(BaseModel):
    slot_index: int
    text: str
    emphasis_word: str = ""
    emotion: str = "smug"


class _GeminiGapFillWire(BaseModel):
    cues: list[_GeminiGapFillCueWire]


_VALID_KIKO_EMOTIONS: frozenset[str] = frozenset(EMOTION_VOICE_PROSODY.keys())
_GAP_FILL_FORBIDDEN_SUBSTRS: tuple[str, ...] = (
    "end credits",
    "rolling credits",
    "closing credits",
    "cast list",
    "follow for part",
    "hit follow",
    "subscribe",
)


def _expanded_to_raw_sec(t_exp: float, freeze_events: list[dict[str, Any]]) -> float:
    """Invert freeze-frame timeline expansion: map expanded timestamp back to raw chapter seconds."""
    shift = 0.0
    for fe in sorted(freeze_events or [], key=lambda e: float(e.get("expanded_start_sec", 0.0))):
        es = float(fe.get("expanded_start_sec", 0.0))
        ee = float(fe.get("expanded_end_sec", es))
        fd = float(fe.get("freeze_dur_sec", 0.0))
        if t_exp >= ee - 1e-4:
            shift += fd
        elif t_exp > es:
            return max(0.0, float(fe.get("raw_time_sec", es - shift)))
    return max(0.0, t_exp - shift)


def _extract_gap_slot_frames(
    video_path: Path,
    slots: list[dict[str, Any]],
    out_dir: Path,
    *,
    prefix: str = "gap_slot",
) -> list[Path]:
    """Extract one labeled 480x270 JPEG frame at each gap slot timestamp for visual grounding."""
    if not video_path.exists() or not slots:
        return []
    try:
        import cv2
    except Exception:
        return []
    frames_dir = out_dir / "gap_fill_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    try:
        for sl in slots[:8]:
            t_raw = max(0.0, float(sl["start_raw"]))
            cap.set(cv2.CAP_PROP_POS_MSEC, t_raw * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            resized = cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA)
            badge = f"SLOT {sl['slot_index']} @ {t_raw:.1f}s"
            cv2.rectangle(resized, (6, 6), (220, 34), (0, 0, 0), -1)
            cv2.putText(
                resized,
                badge,
                (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (0, 235, 255),
                2,
                cv2.LINE_AA,
            )
            img_path = frames_dir / f"{prefix}_{sl['slot_index']:02d}.jpg"
            if cv2.imwrite(str(img_path), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 82]):
                saved.append(img_path)
    finally:
        cap.release()
    return saved


def fill_dead_air_gaps_surgically(
    script: ChapterCommentaryScript,
    timings: list[dict[str, Any]],
    freeze_events: list[dict[str, Any]],
    raw_chapter_duration: float,
    expanded_duration: float,
    ordered_clips_meta: list[dict[str, Any]],
    expanded_clips_meta: list[dict[str, Any]],
    work_title: str,
    story_logline: str,
    config: dict[str, Any],
    *,
    busy_intervals: list[tuple[float, float]] | list[list[float]] | None = None,
    scene_cuts: list[float] | None = None,
    chapter_video_path: Path | None = None,
    work_dir: Path | None = None,
    max_gap_sec: float = 3.8,
    max_impact_gap_sec: float = 4.8,
    mock_llm: bool = False,
    label: str = "gap_fill",
) -> tuple[ChapterCommentaryScript, int]:
    """Surgically insert visually grounded Kiko reaction cues into >max_gap_sec gaps without full regeneration."""
    if not timings or raw_chapter_duration <= 6.0:
        return script, 0

    busy = normalize_busy_intervals(busy_intervals)
    sorted_cuts = sorted(float(c) for c in (scene_cuts or []) if 0.25 < float(c) < raw_chapter_duration - 0.3)
    impact_windows = [
        (float(c.get("chapter_start_sec", 0.0)), float(c.get("chapter_end_sec", 0.0)))
        for c in (expanded_clips_meta or [])
        if bool(c.get("allow_impact_pause", False))
    ]

    def _overlaps_impact(gs: float, ge: float) -> bool:
        return any(min(ge, ie) - max(gs, is_) >= 0.4 for is_, ie in impact_windows)

    def _clip_for_raw_time(t_raw: float) -> dict[str, Any]:
        for cm in ordered_clips_meta or []:
            cs = float(cm.get("chapter_start_sec", 0.0))
            ce = float(cm.get("chapter_end_sec", 0.0))
            if cs - 0.05 <= t_raw <= ce + 0.05:
                return cm
        return (ordered_clips_meta[-1] if ordered_clips_meta else {})

    def _nudge_past_precut(t_raw: float, lo: float, hi: float) -> float:
        out = t_raw
        for ct in sorted_cuts:
            if (ct - 0.55) <= out < (ct + 0.15):
                cand = round(ct + 0.22, 2)
                if cand <= hi:
                    out = cand
                elif ct - 0.60 >= lo:
                    out = round(ct - 0.60, 2)
                break
        return round(max(lo, min(hi, out)), 2)

    ordered_t = sorted(timings, key=lambda x: float(x.get("start_sec", 0.0)))
    raw_gaps: list[tuple[float, float, str, str]] = []
    for idx in range(len(ordered_t) - 1):
        gs_exp = float(ordered_t[idx].get("end_sec", 0.0))
        ge_exp = float(ordered_t[idx + 1].get("start_sec", gs_exp))
        gap_exp = ge_exp - gs_exp
        cap = max_impact_gap_sec if _overlaps_impact(gs_exp, ge_exp) else max_gap_sec
        if gap_exp > cap + 0.02:
            raw_gaps.append(
                (
                    gs_exp,
                    ge_exp,
                    str(ordered_t[idx].get("text", "")),
                    str(ordered_t[idx + 1].get("text", "")),
                )
            )
    tail_gs = float(ordered_t[-1].get("end_sec", 0.0))
    if (expanded_duration - tail_gs) > max_gap_sec + 0.30:
        raw_gaps.append((tail_gs, expanded_duration - 0.45, str(ordered_t[-1].get("text", "")), "[END OF SHORT]"))

    if not raw_gaps:
        return script, 0

    slots: list[dict[str, Any]] = []
    split_thresh = max(6.4, max_gap_sec * 1.85)
    for gs_exp, ge_exp, prev_txt, next_txt in raw_gaps:
        gap_exp = ge_exp - gs_exp
        raw_gs = _expanded_to_raw_sec(gs_exp, freeze_events)
        raw_ge = _expanded_to_raw_sec(ge_exp, freeze_events)
        raw_span = raw_ge - raw_gs
        if raw_span < 0.95:
            log.info("gap_fill skipping exp [%.1f-%.1f]s (gap=%.2fs): raw_span=%.2fs < 0.95s (inside freeze).", gs_exp, ge_exp, gap_exp, raw_span)
            continue

        # Split huge gaps into 2 evenly spaced slots; moderate gaps get 1 centered slot
        sub_count = 2 if gap_exp > split_thresh and raw_span >= 4.8 else 1
        for s_i in range(sub_count):
            sub_lo = raw_gs + (raw_span * s_i / sub_count)
            sub_hi = raw_gs + (raw_span * (s_i + 1) / sub_count)
            sub_span = sub_hi - sub_lo
            target_words = "5-7" if (gap_exp / sub_count) <= 4.4 else "7-10"
            est_dur = 1.45 if (gap_exp / sub_count) <= 4.4 else 2.10
            lo_bound = max(0.30, sub_lo + 0.12)
            hi_bound = min(raw_chapter_duration - 0.85, sub_hi - 0.45)
            if hi_bound <= lo_bound + 0.08:
                log.info("gap_fill skipping sub-gap raw [%.2f-%.2f]s: hi_bound=%.2f <= lo_bound=%.2f.", sub_lo, sub_hi, hi_bound, lo_bound)
                continue
            ideal_t = sub_lo + max(0.14, (sub_span - est_dur) * 0.42)
            start_raw = _nudge_past_precut(ideal_t, lo_bound, hi_bound)
            cm = _clip_for_raw_time(start_raw)
            pk_raw = cm.get("peak_chapter_sec")
            # Avoid injecting a spoiler cue right BEFORE an impact peak when the gap stays inside max_impact_gap_sec!
            if (
                pk_raw is not None
                and gap_exp <= max_impact_gap_sec
                and (float(pk_raw) - 2.6) <= start_raw <= (float(pk_raw) + 0.15)
            ):
                log.info(
                    "gap_fill skipping pre-peak wind-up at raw %.2fs (peak=%.2fs, gap=%.2fs <= %.2fs).",
                    start_raw,
                    float(pk_raw),
                    gap_exp,
                    max_impact_gap_sec,
                )
                continue
            if busy and compute_busy_overlap(start_raw, start_raw + min(1.5, est_dur), busy) > 0.35:
                log.info("gap_fill skipping sub-gap raw [%.2f-%.2f]s: overlaps BUSY_DIALOGUE at %.2fs.", sub_lo, sub_hi, start_raw)
                continue
            clip_s = float(cm.get("chapter_start_sec", sub_lo))
            clip_e = float(cm.get("chapter_end_sec", sub_hi))
            slots.append(
                {
                    "slot_index": len(slots) + 1,
                    "start_raw": start_raw,
                    "visual_event_sec": round(min(start_raw, max(0.0, clip_s)), 2),
                    "visual_event_end_sec": round(max(sub_hi, clip_e), 2),
                    "gap_exp_sec": round(gap_exp / sub_count, 2),
                    "target_words": target_words,
                    "role": str(cm.get("role", "rising_action")),
                    "visual_description": str(cm.get("visual_description", "Continuation of current scene")),
                    "prev_line": prev_txt,
                    "next_line": next_txt,
                }
            )

    if not slots:
        return script, 0

    existing_tokens = [_tokenize_words(c.text) for c in script.cues if c.text.strip()]
    generated_items: list[_GeminiGapFillCueWire] = []

    if mock_llm:
        mock_emos = ("smug", "shocked", "laughing", "suspicious", "hyped")
        mock_lines = (
            "That calm stare definitely promises serious trouble ahead.",
            "Nobody warned these troublemakers about giant bunny stamina.",
            "Every single wooden stake just got sharpened properly.",
            "You can practically hear the orchestral alarm bells ringing.",
            "Hold everything because his revenge plan looks immaculate.",
        )
        for sl in slots:
            idx_s = int(sl["slot_index"])
            txt_m = mock_lines[(idx_s - 1) % len(mock_lines)]
            generated_items.append(
                _GeminiGapFillCueWire(
                    slot_index=idx_s,
                    text=txt_m,
                    emphasis_word=txt_m.split()[1].upper(),
                    emotion=mock_emos[idx_s % len(mock_emos)],
                )
            )
    else:
        slot_images: list[Path] = []
        if chapter_video_path is not None and work_dir is not None:
            slot_images = _extract_gap_slot_frames(chapter_video_path, slots, work_dir, prefix=label)
        frame_note = (
            f"ATTACHED: {len(slot_images)} real video frame(s) labeled `SLOT N @ XX.Xs` — LOOK AT EACH ACTUAL FRAME FIRST! "
            "Do NOT claim any action from PLOT_HINT that is NOT visibly happening in the attached frame (NEVER spoil upcoming hits!).\n"
            if slot_images
            else "NOTE: Only make brief tension/reaction quips that NEVER spoil NEXT_LINE or claim unshown actions.\n"
        )
        slots_desc = "\n".join(
            f"- Slot {sl['slot_index']} (raw {sl['start_raw']:.1f}s, gap={sl['gap_exp_sec']:.1f}s, "
            f"target={sl['target_words']} words, role={sl['role']}): "
            f"PLOT_HINT=\"{sl['visual_description']}\" | "
            f"PREV_LINE=\"{sl['prev_line']}\" | NEXT_LINE=\"{sl['next_line']}\""
            for sl in slots
        )
        prompt = (
            "You are Kiko, a sharp, hilarious Pixar-style 3D cat MOVIE REVIEWER & COUCH REACTOR (NOT a scene narrator!). "
            f"Film: '{work_title}'. Story summary: {story_logline}\n\n"
            f"{frame_note}"
            "Write ONE crisp, funny movie-reviewer reaction quip for EACH gap slot below:\n"
            f"{slots_desc}\n\n"
            "STRICT RULES:\n"
            "1. Stay STRICTLY within each slot's exact `target` word count (short and punchy!).\n"
            "2. REACT ONLY to what is visibly in that slot's frame — NEVER spoil an upcoming hit/gag in NEXT_LINE!\n"
            "3. Be a FUNNY REVIEWER (deadpan burn, inner monologue, suspense joke, OSHA/HR humor) — NEVER write robotic "
            "play-by-play narration like 'Testing jungle vines...', 'Snapping heavy branches...', 'Walking across the field...', "
            "or 'Peeking out from behind trees...'.\n"
            "4. ZERO ECHO: Do NOT repeat words, jokes, or ideas from PREV_LINE or NEXT_LINE!\n"
            "5. NEVER mention credits, follow, subscribe, comments, or 'Part 2'.\n"
            "6. NEVER use cliches: big mistake, bad idea, plot twist, buckle up, pure chaos, pure madness, "
            "unbelievable, little did, instant karma, wild ride, absolute cinema, you can't make this up.\n"
            "7. Pick `emotion` from: smug, shocked, laughing, horrified, hyped, disgusted, suspicious, facepalm, sad.\n"
            "Return ONLY valid JSON matching the schema."
        )
        try:
            raw_resp = call_gemini_structured(
                prompt,
                slot_images,
                _GeminiGapFillWire,
                config,
                label=label,
            )
            wire = _GeminiGapFillWire(**raw_resp)
            generated_items = list(wire.cues)
        except Exception as exc:
            log.warning("Surgical dead-air gap-fill LLM call failed (%s); skipping surgical patch.", exc)
            return script, 0

    by_slot = {int(item.slot_index): item for item in generated_items}
    new_cues = [c.model_copy(deep=True) for c in script.cues]
    added = 0
    for sl in slots:
        item = by_slot.get(int(sl["slot_index"]))
        if item is None:
            log.info("gap_fill slot %d (raw %.2fs) omitted by LLM response.", sl["slot_index"], sl["start_raw"])
            continue
        txt = re.sub(r"\s+", " ", str(item.text or "")).strip()
        if len(txt.split()) < 3:
            log.info("gap_fill slot %d rejected (too short): %r", sl["slot_index"], txt)
            continue
        low = txt.lower()
        if PLACEHOLDER_REGEX.search(txt):
            log.info("gap_fill slot %d rejected (placeholder): %r", sl["slot_index"], txt)
            continue
        if find_banned_phrase(txt):
            log.info("gap_fill slot %d rejected (banned cliche): %r", sl["slot_index"], txt)
            continue
        if _SCREEN_NARRATION_RE.search(txt):
            log.info("gap_fill slot %d rejected (screen narration): %r", sl["slot_index"], txt)
            continue
        if any(fb in low for fb in _GAP_FILL_FORBIDDEN_SUBSTRS):
            log.info("gap_fill slot %d rejected (forbidden token): %r", sl["slot_index"], txt)
            continue
        if _PLAY_BY_PLAY_OPENER_RE.match(txt):
            log.info("gap_fill slot %d rejected (play-by-play narration): %r", sl["slot_index"], txt)
            continue
        toks = _tokenize_words(txt)
        # Strict anti-echo check: <=50% overlap vs immediate neighbors (prev/next), <=70% vs entire script
        prev_toks = _tokenize_words(str(sl.get("prev_line", "")))
        next_toks = _tokenize_words(str(sl.get("next_line", "")))
        if len(toks) >= 3 and any(
            (len(toks & nb) / max(1, min(len(toks), len(nb)))) > 0.50
            for nb in (prev_toks, next_toks)
            if len(nb) >= 3
        ):
            log.info("gap_fill slot %d rejected (>50%% echo with adjacent cue): %r", sl["slot_index"], txt)
            continue
        if len(toks) >= 3 and any(
            (len(toks & et) / max(1, max(len(toks), len(et)))) > 0.70 for et in existing_tokens if len(et) >= 3
        ):
            log.info("gap_fill slot %d rejected (>70%% overlap with existing cue): %r", sl["slot_index"], txt)
            continue

        em = str(item.emotion or "smug").strip().lower()
        if em not in _VALID_KIKO_EMOTIONS:
            em = "smug"
        emph = _pick_emphasis_word(txt, str(item.emphasis_word or ""))
        new_cues.append(
            CommentaryCue(
                cue_id=len(new_cues) + 1,
                visual_event_sec=float(sl["visual_event_sec"]),
                visual_event_end_sec=float(sl["visual_event_end_sec"]),
                start_sec=float(sl["start_raw"]),
                max_duration_sec=min(3.0, max(1.6, float(sl["gap_exp_sec"]) - 0.35)),
                text=txt,
                emphasis_word=emph,
                emotion=em,  # type: ignore[arg-type]
                pause_emotion="suspicious" if em != "suspicious" else "smug",
                freeze_frame=False,
                freeze_duration_sec=0.0,
            )
        )
        existing_tokens.append(toks)
        added += 1

    if added == 0:
        return script, 0

    new_cues.sort(key=lambda c: float(c.start_sec))
    for new_id, c in enumerate(new_cues, start=1):
        c.cue_id = new_id
    patched = script.model_copy(deep=True)
    patched.cues = new_cues
    log.info("Surgically inserted %d grounded bridge cue(s) to close %d dead-air gap(s).", added, len(raw_gaps))
    return patched, added


class _GeminiClipVisualWire(BaseModel):
    clip_id: int
    on_screen: str


class _GeminiClipVisualReport(BaseModel):
    clips: list[_GeminiClipVisualWire]


class _GeminiCueRelevanceWire(BaseModel):
    cue_id: int
    timing_status: Literal["ON_TIME", "TOO_EARLY", "TOO_LATE", "NOT_VISIBLE"] = "ON_TIME"
    visible_at_sec: float = 0.0
    matches: bool
    is_caption: bool
    reason: str
    rewrite: str


class _GeminiCueRelevanceReport(BaseModel):
    verdicts: list[_GeminiCueRelevanceWire]


def _extract_labeled_frames(
    video_path: Path,
    items: list[tuple[str, float]],
    out_dir: Path,
    *,
    prefix: str,
    width: int = 426,
    height: int = 240,
) -> list[Path]:
    """Extract one labeled JPEG per (label, timestamp) item from video_path using OpenCV."""
    if not video_path.exists() or not items:
        return []
    try:
        import cv2
    except Exception:
        return []
    frames_dir = out_dir / "verify_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    try:
        for idx, (lbl, t_sec) in enumerate(items):
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(t_sec)) * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            img = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            text_w = min(width - 8, 12 + 9 * len(lbl))
            cv2.rectangle(img, (4, 4), (text_w, 28), (0, 0, 0), -1)
            cv2.putText(img, lbl, (9, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 235, 255), 1, cv2.LINE_AA)
            safe_prefix = re.sub(r"[^A-Za-z0-9_]+", "_", prefix)[:40]
            img_path = frames_dir / f"{safe_prefix}_{idx:03d}.jpg"
            if cv2.imwrite(str(img_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 80]):
                saved.append(img_path)
    finally:
        cap.release()
    return saved


def verify_clip_visuals(
    chapter_video_path: Path | None,
    ordered_clips: list[dict[str, Any]],
    characters: list[str],
    work_title: str,
    config: dict[str, Any],
    work_dir: Path,
    *,
    mock_llm: bool = False,
    label: str = "clip_visual_verify",
) -> list[dict[str, Any]]:
    """Replace text-only clip descriptions with literal descriptions verified from REAL frames of the assembled chapter.

    Story analysis notes can mislabel characters (e.g. calling the flying squirrel the rabbit), which makes
    the commentary writer talk about the wrong thing. This grounds every clip in what is visibly on screen.
    """
    if mock_llm or chapter_video_path is None or not chapter_video_path.exists() or not ordered_clips:
        return ordered_clips

    frames_per_clip = 3 if len(ordered_clips) <= 10 else 2
    items: list[tuple[str, float]] = []
    for cl in ordered_clips:
        cid = int(cl.get("clip_id", 0))
        cs = float(cl.get("chapter_start_sec", 0.0))
        ce = float(cl.get("chapter_end_sec", cs))
        if ce - cs < 0.6:
            continue
        pk = cl.get("peak_chapter_sec")
        mid = float(pk) if pk is not None and cs < float(pk) < ce else 0.5 * (cs + ce)
        ts = [cs + min(0.5, 0.2 * (ce - cs)), mid, ce - min(0.6, 0.2 * (ce - cs))]
        if frames_per_clip == 2:
            ts = [cs + min(0.5, 0.2 * (ce - cs)), mid]
        for k, t in enumerate(ts, start=1):
            items.append((f"CLIP {cid} frame {k}/{len(ts)} @ {t:.1f}s", t))
    images = _extract_labeled_frames(chapter_video_path, items, work_dir, prefix=label)
    if not images:
        return ordered_clips

    clip_lines = "\n".join(
        f"- CLIP {int(cl.get('clip_id', 0))} [{float(cl.get('chapter_start_sec', 0.0)):.1f}s-{float(cl.get('chapter_end_sec', 0.0)):.1f}s] "
        f"PLOT_HINT (may be WRONG about who does what): \"{cl.get('visual_description', '')}\""
        for cl in ordered_clips
    )
    prompt = (
        "You are a strict, literal visual describer for the film "
        f"'{work_title}'. The attached frames are labeled `CLIP N frame k/K @ XX.Xs`.\n"
        f"KNOWN CHARACTERS: {', '.join(characters) if characters else '(unknown)'}\n\n"
        f"{clip_lines}\n\n"
        "For EACH clip, write ONE sentence (max 24 words) in `on_screen` describing ONLY what is visibly happening "
        "across that clip's frames: WHO (identify by appearance, e.g. 'the giant white rabbit', 'the flying squirrel', "
        "'the red squirrel', 'the grey chinchilla'; add a name ONLY if the appearance clearly matches the character list), "
        "WHAT physical action happens, and the visible RESULT.\n"
        "RULES: The PLOT_HINT may confuse characters or actions — CORRECT it using the frames. NEVER describe events "
        "that are not visible. No jokes, no opinions. Return one entry per clip_id."
    )
    try:
        raw = call_gemini_structured(prompt, images, _GeminiClipVisualReport, config, label=label)
        report = _GeminiClipVisualReport(**raw)
    except Exception as exc:
        log.warning("Clip visual verification failed (%s); keeping original clip descriptions.", exc)
        return ordered_clips

    by_id = {int(c.clip_id): re.sub(r"\s+", " ", c.on_screen or "").strip() for c in report.clips}
    verified: list[dict[str, Any]] = []
    n_ok = 0
    for cl in ordered_clips:
        new_cl = dict(cl)
        txt = by_id.get(int(cl.get("clip_id", 0)), "")
        if len(txt.split()) >= 4:
            new_cl["plot_hint"] = str(cl.get("visual_description", ""))
            new_cl["visual_description"] = txt[:300]
            new_cl["visual_verified"] = True
            n_ok += 1
            log.info(
                "Clip %s verified on-screen: %r (hint was: %r)",
                cl.get("clip_id"),
                txt[:140],
                str(cl.get("visual_description", ""))[:100],
            )
        verified.append(new_cl)
    log.info("Verified %d/%d clip descriptions from real frames.", n_ok, len(ordered_clips))
    return verified


def audit_and_repair_cue_relevance(
    chapter_video_path: Path | None,
    script: ChapterCommentaryScript,
    timings: list[dict[str, Any]],
    ordered_clips: list[dict[str, Any]],
    raw_chapter_duration: float,
    work_title: str,
    config: dict[str, Any],
    work_dir: Path,
    *,
    mock_llm: bool = False,
    reaction_lag_sec: float = 0.65,
    busy_intervals: list[tuple[float, float]] | list[list[float]] | None = None,
    drop_unfixable: bool = True,
    min_keep_cues: int = 5,
    label: str = "cue_relevance_audit",
) -> tuple[ChapterCommentaryScript, dict[str, Any]]:
    """Verify every mid-chapter cue against real BEFORE/START/AFTER frames; shift early cues, rewrite, or drop unfixables.

    Sampling the exact START frame (not +0.7s) plus forward AFTER frames (+2.5s, +5.0s) lets the auditor catch
    cues that spoil an upcoming gag several seconds early and snap them forward to right after the visual lands.
    """
    report: dict[str, Any] = {
        "audited": False,
        "checked": 0,
        "mismatches": 0,
        "too_early": 0,
        "shifted": 0,
        "rewritten": 0,
        "dropped": 0,
        "details": [],
    }
    if mock_llm or chapter_video_path is None or not chapter_video_path.exists() or len(timings) < 3:
        return script, report

    ordered_t = sorted(timings, key=lambda t: float(t.get("start_sec", 0.0)))
    mid = ordered_t[1:-1]
    mid = [t for t in mid if not any(h in str(t.get("text", "")).lower() for h in _CTA_HINTS)][:20]
    if not mid:
        return script, report

    def _clip_at(t_raw: float) -> dict[str, Any]:
        for cl in ordered_clips:
            if float(cl.get("chapter_start_sec", 0.0)) - 0.05 <= t_raw <= float(cl.get("chapter_end_sec", 0.0)) + 0.05:
                return cl
        return {}

    include_after2 = len(mid) <= 12
    raw_by_cid: dict[int, float] = {}
    items: list[tuple[str, float]] = []
    cue_lines: list[str] = []
    for t in mid:
        cid = int(t.get("cue_id", 0))
        raw_s = max(0.0, min(max(0.0, raw_chapter_duration - 0.1), float(t.get("placed_raw_sec", t.get("raw_start_sec", 0.0)))))
        raw_by_cid[cid] = raw_s
        is_frz = bool(t.get("freeze_frame", False))
        before_t = max(0.0, raw_s - 1.2)
        items.append((f"CUE {cid} BEFORE @ {before_t:.1f}s", before_t))
        items.append((f"CUE {cid} START @ {raw_s:.1f}s", raw_s))
        after_tags: list[str] = []
        if raw_s + 2.5 < raw_chapter_duration - 0.15:
            a1 = round(raw_s + 2.5, 1)
            items.append((f"CUE {cid} AFTER1 @ {a1:.1f}s", a1))
            after_tags.append(f"AFTER1={a1:.1f}s")
        if include_after2 and raw_s + 5.0 < raw_chapter_duration - 0.15:
            a2 = round(raw_s + 5.0, 1)
            items.append((f"CUE {cid} AFTER2 @ {a2:.1f}s", a2))
            after_tags.append(f"AFTER2={a2:.1f}s")
        cl = _clip_at(raw_s)
        after_hint = f" | future frames: {', '.join(after_tags)}" if after_tags else ""
        cue_lines.append(
            f"- CUE {cid} @ START={raw_s:.1f}s ({'freeze-frame' if is_frz else 'live'}): \"{t.get('text', '')}\""
            f"{after_hint} | scene context: \"{cl.get('visual_description', '')}\""
        )
    images = _extract_labeled_frames(chapter_video_path, items, work_dir, prefix=label, width=384, height=216)
    if len(images) < 2:
        return script, report

    prompt = (
        f"You are a strict TIMING & QA editor for a SPARSE COMEDY MOVIE-REVIEWER Short of '{work_title}'.\n"
        "The narrator is a funny critic reacting AFTER visual gags — NEVER spoiling future frames and NEVER narrating.\n"
        "Each cue has labeled frames: `BEFORE` (~1.2s earlier), `START` (the EXACT frame when the narrator begins "
        "speaking), and optional `AFTER1` (+2.5s) / `AFTER2` (+5.0s) showing what happens LATER.\n\n"
        + "\n".join(cue_lines)
        + "\n\nFor EACH cue decide:\n"
        "`timing_status` and `visible_at_sec`:\n"
        "- `ON_TIME`: the specific character/prop/action the line reacts to is ALREADY clearly visible in `BEFORE` or `START`! "
        "Set `visible_at_sec` to the label timestamp where it is shown.\n"
        "- `TOO_EARLY`: the prop, character, hit, or reaction the line talks about is NOT YET visible in `BEFORE` or `START`, "
        "OR it only appears later in `AFTER1` / `AFTER2`! Set `matches=false` and set `visible_at_sec` to the exact float "
        "timestamp from the `AFTER1`/`AFTER2` label where that action FIRST becomes clearly visible (or `0.0` if still not shown).\n"
        "- `NOT_VISIBLE`: the referenced action/prop/character does not appear in ANY of the cue's frames. Set `matches=false`, `visible_at_sec=0.0`.\n"
        "- `TOO_LATE`: the referenced scene already ended long before `BEFORE`.\n"
        "`matches`:\n"
        "- true ONLY if the line clearly reacts to something ALREADY visible in `BEFORE` or `START` (jokes, metaphors, "
        "pop-culture callbacks, and exaggeration are FINE if grounded in `BEFORE`/`START`).\n"
        "- false if `timing_status` is `TOO_EARLY` or `NOT_VISIBLE`, contradicts `BEFORE`/`START`, or is too generic.\n"
        "`is_caption`:\n"
        "- true if the line merely DESCRIBES or NARRATES what is on screen with no joke, opinion, roast, or emotional "
        "reaction (alt-text test). false otherwise.\n"
        "For every cue with `matches=false` OR `is_caption=true`, write `rewrite`: a crisp 5-9 word funny critic reaction "
        "grounded STRICTLY in what IS ALREADY visible in `BEFORE`/`START` — roast, deadpan judgment, or inner thought. "
        "NEVER describe the scene ('Look at...', 'Walking...'), no cliches, no CTAs, no credits. Otherwise set `rewrite` to \"\". "
        "Return one verdict per cue_id."
    )
    try:
        raw = call_gemini_structured(prompt, images, _GeminiCueRelevanceReport, config, label=label)
        verdicts = _GeminiCueRelevanceReport(**raw).verdicts
    except Exception as exc:
        log.warning("Cue relevance audit unavailable (%s); keeping script.", exc)
        return script, report

    report["audited"] = True
    report["checked"] = len(mid)
    report["captions"] = 0
    busy = normalize_busy_intervals(busy_intervals)
    cues = [c.model_copy(deep=True) for c in sorted(script.cues, key=lambda c: float(c.start_sec))]
    idx_by_id = {int(c.cue_id): i for i, c in enumerate(cues)}
    drop_indices: set[int] = set()

    # Walk in reverse chronological order so shifting a later TOO_EARLY cue frees clearance for an earlier one.
    ordered_verdicts = sorted(
        (v for v in verdicts if int(v.cue_id) in idx_by_id),
        key=lambda v: idx_by_id[int(v.cue_id)],
        reverse=True,
    )
    for v in ordered_verdicts:
        cid = int(v.cue_id)
        i = idx_by_id[cid]
        raw_s = raw_by_cid.get(cid, float(cues[i].start_sec))
        status = str(getattr(v, "timing_status", "ON_TIME") or "ON_TIME").strip().upper()
        vis_t = float(getattr(v, "visible_at_sec", 0.0) or 0.0)
        if vis_t > raw_chapter_duration + 1.0 and 100.0 <= vis_t < 600.0:
            mins = int(vis_t // 100)
            cand_mmss = mins * 60.0 + (vis_t - mins * 100.0)
            if cand_mmss <= raw_chapter_duration + 1.0:
                vis_t = round(cand_mmss, 2)
        if status == "ON_TIME" and vis_t > raw_s + 0.45 and vis_t <= raw_chapter_duration + 0.5:
            status = "TOO_EARLY"

        is_early = status == "TOO_EARLY"
        is_mismatch = (not v.matches) or is_early or (status == "NOT_VISIBLE")
        if not is_mismatch and not v.is_caption:
            continue
        if is_early:
            report["too_early"] += 1
        if is_mismatch:
            report["mismatches"] += 1
        else:
            report["captions"] += 1

        old = cues[i].text
        new = re.sub(r"\s+", " ", str(v.rewrite or "")).strip().strip('"')
        kind = "too_early" if is_early else ("mismatch" if is_mismatch else "caption")
        detail: dict[str, Any] = {
            "cue_id": cid,
            "kind": kind,
            "timing_status": status,
            "visible_at_sec": round(vis_t, 2),
            "old": old,
            "new": new,
            "reason": str(v.reason)[:200],
            "applied": False,
            "action": "none",
        }

        # 1. For TOO_EARLY (or future-sighted mismatch), snap cue forward to RIGHT AFTER visible_at_sec!
        if (is_early or is_mismatch) and (0 < i < len(cues) - 1) and (raw_s + 0.30 < vis_t <= min(raw_chapter_duration - 0.3, raw_s + 8.5)):
            new_t = round(min(raw_chapter_duration - 0.85, vis_t + max(0.35, reaction_lag_sec)), 2)
            nxt_idx = next((j for j in range(i + 1, len(cues)) if j not in drop_indices), None)
            nxt_start = float(cues[nxt_idx].start_sec) if nxt_idx is not None else raw_chapter_duration
            est_dur = 0.0 if cues[i].freeze_frame else max(1.0, len(old.split()) / 3.5)
            clearance = 0.25 if cues[i].freeze_frame else est_dur + 0.20
            busy_ok = (
                bool(cues[i].freeze_frame)
                or not busy
                or compute_busy_overlap(new_t, new_t + max(1.0, est_dur), busy) <= 0.35
            )
            if new_t > raw_s + 0.25 and (new_t + clearance <= nxt_start) and busy_ok:
                cues[i].start_sec = new_t
                cues[i].visual_event_sec = round(vis_t, 2)
                if cues[i].visual_event_end_sec is not None and float(cues[i].visual_event_end_sec) < new_t + 0.6:
                    cues[i].visual_event_end_sec = round(min(raw_chapter_duration, new_t + max(1.2, est_dur) + 1.0), 2)
                detail["applied"] = True
                detail["action"] = "shifted"
                detail["shifted_to_sec"] = new_t
                report["shifted"] += 1
                log.info(
                    "Cue relevance timing shift: cue %d %.2fs -> %.2fs (action visible @ %.2fs; %s)",
                    cid,
                    raw_s,
                    new_t,
                    vis_t,
                    str(v.reason)[:120],
                )
                report["details"].append(detail)
                continue

        # 2. Otherwise try rewriting into a sharp reaction grounded in BEFORE/START frames.
        low = new.lower()
        n_words = len(new.split())
        prev_idx = next((j for j in range(i - 1, -1, -1) if j not in drop_indices), None)
        next_idx = next((j for j in range(i + 1, len(cues)) if j not in drop_indices), None)
        neighbors = [
            _tokenize_words(cues[j].text) for j in (prev_idx, next_idx) if j is not None
        ]
        toks = _tokenize_words(new)
        ok = (
            3 <= n_words <= max(10, len(old.split()) + 2)
            and not PLACEHOLDER_REGEX.search(new)
            and find_banned_phrase(new) is None
            and not _SCREEN_NARRATION_RE.search(new)
            and not any(fb in low for fb in _GAP_FILL_FORBIDDEN_SUBSTRS)
            and not any(h in low for h in _CTA_HINTS)
            and not _PLAY_BY_PLAY_OPENER_RE.match(new)
            and not any(
                len(nb) >= 3 and len(toks) >= 3 and len(toks & nb) / max(1, min(len(toks), len(nb))) > 0.5
                for nb in neighbors
            )
        )
        if ok:
            cues[i].text = new
            cues[i].emphasis_word = _pick_emphasis_word(new, "")
            cues[i].sfx = "none"
            detail["applied"] = True
            detail["action"] = "rewritten"
            report["rewritten"] += 1
            log.info("Cue relevance repair: cue %d %r -> %r (%s)", cid, old, new, str(v.reason)[:120])
        elif is_mismatch and drop_unfixable and (0 < i < len(cues) - 1) and (len(cues) - len(drop_indices)) > min_keep_cues:
            # 3. Never leave an unfixable early/mismatched spoiler cue sitting at the wrong timestamp!
            drop_indices.add(i)
            detail["applied"] = True
            detail["action"] = "dropped"
            report["dropped"] += 1
            log.info(
                "Cue relevance repair DROPPED unfixable %s cue %d @ %.2fs %r (%s)",
                kind,
                cid,
                raw_s,
                old,
                str(v.reason)[:120],
            )
        else:
            log.info("Cue relevance repair skipped for cue %d (rewrite %r failed checks).", cid, new)
        report["details"].append(detail)

    report["details"].reverse()
    total_changes = report["rewritten"] + report["shifted"] + report["dropped"]
    if total_changes == 0:
        return script, report

    surviving = [c for idx, c in enumerate(cues) if idx not in drop_indices]
    if report["shifted"] > 0 or report["dropped"] > 0:
        surviving.sort(key=lambda c: float(c.start_sec))
        for new_id, c in enumerate(surviving, start=1):
            c.cue_id = new_id
    patched = script.model_copy(deep=True)
    patched.cues = surviving
    return patched, report


def apply_too_early_shifts(
    script: ChapterCommentaryScript,
    timings: list[dict[str, Any]],
    sync_audit: dict[str, Any],
    chapter_duration: float,
    *,
    reaction_lag_sec: float = 0.65,
    max_shift_sec: float = 10.0,
) -> tuple[ChapterCommentaryScript, list[int]]:
    """Shift cues the sync audit flagged TOO_EARLY so they start right AFTER the observed visual moment."""
    verdicts = list(sync_audit.get("verdicts", []) or [])
    if not verdicts or len(script.cues) < 3:
        return script, []
    raw_by_cid = {
        int(t.get("cue_id", 0)): float(t.get("placed_raw_sec", t.get("raw_start_sec", 0.0))) for t in timings
    }
    cues = [c.model_copy(deep=True) for c in sorted(script.cues, key=lambda c: float(c.start_sec))]
    first_id, last_id = int(cues[0].cue_id), int(cues[-1].cue_id)
    idx_by_id = {int(c.cue_id): i for i, c in enumerate(cues)}
    shifted: list[int] = []
    ordered_v = sorted(
        (v for v in verdicts if int(v.get("cue_id", 0)) in idx_by_id),
        key=lambda v: idx_by_id[int(v.get("cue_id", 0))],
        reverse=True,
    )
    for v in ordered_v:
        if str(v.get("status", "")).upper() != "TOO_EARLY":
            continue
        cid = int(v.get("cue_id", 0))
        if cid in (first_id, last_id) or cid not in idx_by_id:
            continue
        obs = float(v.get("observed_event_sec", 0.0) or 0.0)
        if obs > chapter_duration + 1.0 and 100.0 <= obs < 600.0:
            mins = int(obs // 100)
            obs = mins * 60.0 + (obs - mins * 100.0)
        old_raw = raw_by_cid.get(cid, float(cues[idx_by_id[cid]].start_sec))
        new_t = round(min(chapter_duration - 1.0, obs + reaction_lag_sec), 2)
        if new_t <= old_raw + 0.2 or new_t - old_raw > max_shift_sec:
            continue
        i = idx_by_id[cid]
        nxt_start = float(cues[i + 1].start_sec) if i + 1 < len(cues) else chapter_duration
        est = 0.0 if cues[i].freeze_frame else max(1.0, len(cues[i].text.split()) / 3.6)
        if new_t + est > nxt_start - 0.25 and not cues[i].freeze_frame:
            continue
        cues[i].start_sec = new_t
        cues[i].visual_event_sec = round(obs, 2)
        if cues[i].visual_event_end_sec is not None and float(cues[i].visual_event_end_sec) < new_t + 0.5:
            cues[i].visual_event_end_sec = round(min(chapter_duration, new_t + est + 1.0), 2)
        shifted.append(cid)
        log.info("Sync fix: moved TOO_EARLY cue %d from %.2fs -> %.2fs (visual at %.2fs).", cid, old_raw, new_t, obs)
    if not shifted:
        return script, []
    shifted.reverse()
    out = script.model_copy(deep=True)
    out.cues = sorted(cues, key=lambda c: float(c.start_sec))
    for new_id, c in enumerate(out.cues, start=1):
        c.cue_id = new_id
    return out, shifted


def audit_narration_scene_alignment(
    video_proxy_path: Path | None,
    timings: list[dict[str, Any]],
    chapter_duration: float,
    config: dict[str, Any],
    *,
    mock_llm: bool = False,
    label: str = "narration_sync_audit",
) -> dict[str, Any]:
    """Independent multimodal QA audit verifying no cue narrates BEFORE or AFTER the actual on-screen moment."""
    if mock_llm or video_proxy_path is None or not video_proxy_path.exists() or not timings:
        return {
            "audited": False,
            "passed": True,
            "too_early_count": 0,
            "too_late_count": 0,
            "not_visible_count": 0,
            "parroted_timestamps": False,
            "issues": [],
            "verdicts": [],
        }

    def _fmt_mmss_sec(sec: float) -> str:
        s_clamped = max(0.0, float(sec))
        mm, ss = divmod(int(s_clamped), 60)
        return f"{mm:02d}:{ss:02d} ({s_clamped:.1f}s)"

    raw_start_by_cid: dict[int, float] = {}
    cue_lines: list[str] = []
    for idx, t in enumerate(timings):
        cid = int(t.get("cue_id", idx + 1))
        raw_s = float(t.get("placed_raw_sec", t.get("raw_start_sec", t.get("start_sec", 0.0))))
        is_frz = bool(t.get("freeze_frame", False))
        raw_e = raw_s if is_frz else float(t.get("raw_end_sec", raw_s + max(0.0, float(t.get("end_sec", 0.0)) - float(t.get("start_sec", 0.0)))))
        raw_start_by_cid[cid] = raw_s
        role = "OPENING_HOOK (exempt from pre-event rule)" if idx == 0 and raw_s <= 0.5 else (
            "ENDING_CTA" if idx == len(timings) - 1 else (
                f"FREEZE_FRAME_ROAST (video freezes ON frame {_fmt_mmss_sec(raw_s)} while Kiko speaks)"
                if is_frz
                else f"LIVE_OVERLAY (video plays from {_fmt_mmss_sec(raw_s)} to {_fmt_mmss_sec(raw_e)} while Kiko speaks)"
            )
        )
        cue_lines.append(
            f"- Cue {cid} [{role}] raw={raw_s:.2f}s..{raw_e:.2f}s | text: \"{t.get('text', '')}\""
        )

    lag_cfg = float(config.get("chapter_commentary", {}).get("reaction_lag_sec", 0.65))
    prompt = (
        "You are a strict Video-Audio Sync & Visual Grounding QA Auditor.\n"
        "You are watching the assembled chapter MP4 (duration "
        f"{_fmt_mmss_sec(chapter_duration)}) with a burned-in `MM:SS (XX.Xs)` timecode badge in the bottom-right corner.\n"
        "ALWAYS read the TOTAL DECIMAL SECONDS inside parentheses `(XX.Xs)` — NEVER turn `01:24` into `124.0` (01:24 = 84.0s!).\n"
        "CRITICAL ANTI-RUBBER-STAMP RULE: NEVER blindly copy `raw_start_sec` into `observed_event_sec`! "
        "Independently watch the actual frames and report the real burned-in timecode (rounded to ~0.5s) where each cue's "
        "referenced prop, character face, hit, or prank FIRST becomes visibly drawn on screen.\n\n"
        + "\n".join(cue_lines)
        + "\n\nGRADING RULES (BE STRICT ABOUT SPOILING EARLY OR INVENTING UNSHOWN ACTIONS!):\n"
        "1. Cue 1 (OPENING_HOOK at ~0.0s) and the final ENDING_CTA are always ON_TIME unless they blatantly contradict the video.\n"
        "2. Reacting slightly AFTER a moment happens is GOOD and natural; commenting BEFORE a moment appears is STRICTLY BAD!\n"
        "3. For FREEZE_FRAME_ROAST cues: the movie freezes at `raw_start_sec` for the entire spoken line.\n"
        "   - Mark TOO_EARLY if the prop/face/action Kiko reacts to has NOT happened yet at `raw_start_sec` (>0.40s early).\n"
        "   - Mark NOT_VISIBLE if Kiko names a specific physical action/prop (e.g. 'karate chop', 'axe', 'explosion', 'log hitting') that NEVER visibly happens anywhere in the video frames near `raw_start_sec` (+-3.0s).\n"
        "   - Mark TOO_LATE ONLY if that moment ended >2.2s BEFORE `raw_start_sec` and the freeze frame is an unrelated scene.\n"
        "   - Otherwise mark ON_TIME.\n"
        "4. For LIVE_OVERLAY cues (`raw_start_sec..raw_end_sec`):\n"
        "   - Mark TOO_EARLY if Kiko starts reacting to a hit/gag/prop/action >0.40s BEFORE it appears on screen!\n"
        "   - Mark NOT_VISIBLE if Kiko names a specific concrete physical move/prop (e.g. 'karate chop', 'slapped with a pan', 'throwing spears') that NEVER visibly appears within +-3.0s of `raw_start_sec` (allow metaphorical jokes/hyperbole like 'Home Alone', 'John Wick', 'speedrunning', 'boss fight'!).\n"
        "   - Mark TOO_LATE ONLY if Kiko starts talking >2.2s AFTER that visual/scene already ended and moved to a completely different beat.\n"
        "   - Otherwise mark ON_TIME.\n"
        f"5. For EVERY cue (especially TOO_EARLY or TOO_LATE), set `observed_event_sec` to the exact TOTAL SECONDS float in [0.0, {chapter_duration:.1f}] where that visual moment ACTUALLY begins (e.g., 01:24 -> 84.0, NOT 124.0!). For NOT_VISIBLE, set `observed_event_sec` to 0.0.\n"
        "Return ONLY valid JSON matching _GeminiTimingAuditReport with one verdict per cue_id."
    )

    try:
        raw = call_gemini_structured(
            prompt,
            [],
            _GeminiTimingAuditReport,
            config,
            video_path=video_proxy_path,
            label=label,
        )
    except Exception as exc:
        log.warning("Multimodal narration sync audit unavailable (%s); continuing with deterministic sync gate.", exc)
        return {
            "audited": False,
            "passed": True,
            "too_early_count": 0,
            "too_late_count": 0,
            "not_visible_count": 0,
            "parroted_timestamps": False,
            "issues": [],
            "verdicts": [],
            "error": str(exc)[:200],
        }

    def _normalize_mmss_misread(val: float) -> float:
        """Convert accidental MM:SS digit concatenation (e.g. 01:24 -> 124.0s) back to true seconds (84.0s)."""
        if val > chapter_duration + 1.0 and 100.0 <= val < 600.0:
            mins = int(val // 100)
            secs = val - mins * 100.0
            if 0.0 <= secs < 60.0:
                converted = mins * 60.0 + secs
                if converted <= chapter_duration + 1.5:
                    log.info(
                        "Sync audit auto-corrected MM:SS misread %.2fs -> %.2fs (chapter_dur=%.2fs).",
                        val,
                        converted,
                        chapter_duration,
                    )
                    return round(converted, 2)
        return val

    verdicts = list(raw.get("verdicts", []))
    issues: list[str] = []
    too_early = 0
    too_late = 0
    not_visible = 0
    mid_checked = 0
    parroted_hits = 0
    first_cid = int(timings[0].get("cue_id", 1))
    last_cid = int(timings[-1].get("cue_id", len(timings)))
    for v in verdicts:
        cid = int(v.get("cue_id", 0))
        status = str(v.get("status", "ON_TIME")).upper()
        obs = _normalize_mmss_misread(float(v.get("observed_event_sec", 0.0)))
        reason = str(v.get("reason", "")).strip()
        if cid in (first_cid, last_cid):
            continue
        cue_s = raw_start_by_cid.get(cid)
        if cue_s is not None:
            mid_checked += 1
            if abs(obs - cue_s) < 0.02 and status == "ON_TIME":
                parroted_hits += 1
            # Deterministic guard: if auditor reported observed_event_sec > cue_s + 0.45s yet labeled ON_TIME, promote!
            if status == "ON_TIME" and obs > cue_s + 0.45 and obs <= chapter_duration + 0.5:
                status = "TOO_EARLY"
                v["status"] = "TOO_EARLY"
                v["observed_event_sec"] = obs
                log.info(
                    "Sync audit promoted Cue %d from ON_TIME -> TOO_EARLY (cue=%.2fs, observed_event=%.2fs).",
                    cid,
                    cue_s,
                    obs,
                )
        if status == "TOO_EARLY":
            if cue_s is not None and obs > 0.0 and obs <= cue_s + 0.35:
                log.info(
                    "Sync audit ignoring self-contradictory TOO_EARLY on Cue %d (cue=%.2fs, obs=%.2fs).",
                    cid,
                    cue_s,
                    obs,
                )
                continue
            too_early += 1
            issues.append(
                f"Cue {cid} is TOO_EARLY (reacts BEFORE actual visual at {obs:.2f}s — move start_sec >= {min(chapter_duration - 0.5, obs + lag_cfg):.2f}s!): {reason}"
            )
        elif status == "NOT_VISIBLE":
            not_visible += 1
            issues.append(
                f"Cue {cid} is NOT_VISIBLE (claims an action/prop NOT actually shown in the video frames — rewrite to react ONLY to what is visibly on screen!): {reason}"
            )
        elif status == "TOO_LATE":
            if cue_s is not None and obs > 0.0 and cue_s <= obs + 2.0:
                log.info(
                    "Sync audit ignoring benign post-action reaction lag on Cue %d (cue=%.2fs, obs=%.2fs).",
                    cid,
                    cue_s,
                    obs,
                )
                continue
            too_late += 1
            issues.append(
                f"Cue {cid} is TOO_LATE (reacts long AFTER actual visual at {obs:.2f}s): {reason}"
            )

    parroted_flag = mid_checked >= 4 and (parroted_hits / max(1, mid_checked)) >= 0.75
    if parroted_flag:
        log.warning(
            "Sync audit copied raw_start_sec verbatim on %d/%d mid-chapter cues (frame-level cue_relevance remains authoritative).",
            parroted_hits,
            mid_checked,
        )

    return {
        "audited": True,
        "passed": len(issues) == 0,
        "too_early_count": too_early,
        "too_late_count": too_late,
        "not_visible_count": not_visible,
        "parroted_timestamps": parroted_flag,
        "issues": issues,
        "verdicts": verdicts,
    }


async def _list_edge_voices() -> set[str]:
    import edge_tts

    voices = await edge_tts.list_voices()
    return {str(v.get("ShortName", "")) for v in voices if v.get("ShortName")}


def resolve_expressive_voice(
    preferred: str | None = None,
    *,
    mock_tts: bool = False,
) -> str:
    """Resolve best available expressive edge-tts voice from fallback chain (cached per run)."""
    global _RESOLVED_VOICE_CACHE
    if mock_tts:
        return preferred or VOICE_FALLBACK_CHAIN[0]
    if _RESOLVED_VOICE_CACHE is not None:
        return _RESOLVED_VOICE_CACHE

    chain: list[str] = []
    for v in (preferred, *VOICE_FALLBACK_CHAIN):
        if v and v not in chain:
            chain.append(v)

    try:
        available = asyncio.run(_list_edge_voices())
        for candidate in chain:
            if candidate in available:
                log.info("Selected expressive TTS voice: %s", candidate)
                _RESOLVED_VOICE_CACHE = candidate
                return candidate
    except Exception as exc:
        log.warning("edge-tts list_voices failed (%s); defaulting to %s", exc, chain[0])

    _RESOLVED_VOICE_CACHE = chain[0]
    return _RESOLVED_VOICE_CACHE


def get_emotion_prosody(emotion: str) -> tuple[str, str]:
    """Return consistent (rate, pitch) for edge-tts based on cue emotion (locked +0Hz pitch)."""
    return EMOTION_VOICE_PROSODY.get(emotion, EMOTION_VOICE_PROSODY["neutral"])


async def _edge_tts_to_mp3(text: str, voice: str, rate: str, pitch: str, out_mp3: Path) -> None:
    import edge_tts

    comm = edge_tts.Communicate(text, voice=voice, rate=rate, pitch=pitch)
    await comm.save(str(out_mp3))


def _synth_cue_wav(
    text: str,
    voice: str,
    rate: str,
    out_wav: Path,
    *,
    pitch: str = "+0Hz",
    mock_tts: bool = False,
    sr: int = 48000,
    allow_voice_fallback: bool = False,
) -> float:
    """Synthesize a single cue to 48kHz mono WAV with a strictly locked voice (no mid-video voice swap)."""
    if mock_tts:
        dur = max(0.9, min(3.0, len(text.split()) * 0.26))
        n = round(dur * sr)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        tone = 0.25 * np.sin(2.0 * np.pi * 280.0 * t)
        pcm = np.clip(tone * 32767.0, -32768, 32767).astype(np.int16)
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
        return dur

    tmp_mp3 = out_wav.with_suffix(".mp3")
    last_exc: Exception | None = None
    # Strictly retry the SAME locked voice across all attempts unless chapter-level fallback explicitly opted in
    voice_candidates = (
        [voice, *[v for v in VOICE_FALLBACK_CHAIN if v != voice]]
        if allow_voice_fallback
        else [voice]
    )
    for attempt in range(4):
        cur_voice = voice_candidates[min(attempt // 2, len(voice_candidates) - 1)]
        eff_pitch = "+0Hz" if "Multilingual" in cur_voice else pitch
        try:
            asyncio.run(asyncio.wait_for(_edge_tts_to_mp3(text, cur_voice, rate, eff_pitch, tmp_mp3), timeout=45.0))
            if tmp_mp3.exists() and tmp_mp3.stat().st_size > 200:
                break
            raise RuntimeError("edge-tts produced empty MP3 output")
        except Exception as exc:
            last_exc = exc
            if attempt < 3:
                delay = 1.5 * (2**attempt)
                log.warning("edge-tts attempt %d/4 (%s) failed (%s); retrying in %.1fs", attempt + 1, cur_voice, exc, delay)
                time.sleep(delay)
    else:
        raise RuntimeError(f"edge-tts failed after 4 retries on locked voice '{voice}' for cue '{text[:40]}': {last_exc}")

    ffutil.run(
        [
            "ffmpeg", "-y", "-i", str(tmp_mp3),
            "-af",
            (
                "silenceremove=start_periods=1:start_silence=0.02:start_threshold=-45dB,"
                "areverse,silenceremove=start_periods=1:start_silence=0.02:start_threshold=-45dB,areverse,"
                "loudnorm=I=-16:TP=-1.5:LRA=9"
            ),
            "-ar", str(sr), "-ac", "1", "-c:a", "pcm_s16le",
            str(out_wav),
        ]
    )
    return ffutil.duration(out_wav)


def _synth_freeze_sfx_track(
    freeze_events: list[dict[str, Any]],
    total_duration: float,
    out_wav: Path,
    sr: int = 48000,
) -> Path:
    """Synthesize a subtle 115ms cinematic low-pass sub-thump (-19 dBFS) on freeze beats (no harsh cartoon SFX)."""
    total_samples = max(sr, round(total_duration * sr))
    track = np.zeros(total_samples, dtype=np.float32)

    pop_dur = 0.115
    n_pop = round(pop_dur * sr)
    t = np.linspace(0.0, pop_dur, n_pop, endpoint=False, dtype=np.float32)
    # Warm gentle downward sub-bass pulse (210Hz -> 62Hz) with smooth Hann-style envelope (zero harsh treble click!)
    freq = 148.0 * np.exp(-24.0 * t) + 62.0
    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    fade_in = np.minimum(t / 0.008, 1.0)
    fade_out = np.clip((pop_dur - t) / 0.045, 0.0, 1.0)
    raw_sfx = (np.sin(phase) * np.exp(-14.0 * t) * fade_in * fade_out).astype(np.float32)

    peak = float(np.max(np.abs(raw_sfx))) or 1.0
    target_peak = 10.0 ** (-19.0 / 20.0)  # Subtle -19 dBFS cinematic pulse (never jarring!)
    pop = (raw_sfx / peak) * target_peak

    for ev in freeze_events:
        s_idx = round(float(ev["expanded_start_sec"]) * sr)
        if 0 <= s_idx < total_samples:
            e_idx = min(total_samples, s_idx + n_pop)
            track[s_idx:e_idx] += pop[: e_idx - s_idx]

    track = np.clip(track, -0.95, 0.95)
    stereo = np.stack([track, track], axis=1)
    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return out_wav


def _speed_up_wav(
    wav_path: Path,
    speed: float,
    out_wav: Path,
    *,
    sr: int = 48000,
    mock_tts: bool = False,
) -> tuple[Path, float]:
    """Speed up a mono WAV via NumPy (when mock_tts=True) or FFmpeg atempo (live mode)."""
    if mock_tts:
        with wave.open(str(wav_path), "rb") as wf:
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32)
        new_len = max(1, round(len(pcm) / max(0.5, speed)))
        idx = np.linspace(0, max(0, len(pcm) - 1), new_len)
        resampled = np.interp(idx, np.arange(len(pcm)), pcm).astype(np.int16)
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(resampled.tobytes())
        return out_wav, new_len / float(sr)

    ffutil.run(
        [
            "ffmpeg", "-y", "-i", str(wav_path),
            "-af", f"atempo={speed:.3f}",
            "-ar", str(sr), "-ac", "1", "-c:a", "pcm_s16le",
            str(out_wav),
        ]
    )
    return out_wav, ffutil.duration(out_wav)


def _parse_prosody_int(val: str) -> int:
    """Parse integer value from edge-tts prosody strings like '+8%' or '+0Hz'."""
    m = re.search(r"([+-]?\d+)", str(val or "0"))
    return int(m.group(1)) if m else 0


def synthesize_timed_commentary(
    script: ChapterCommentaryScript,
    chapter_duration: float,
    out_dir: Path,
    config: dict[str, Any],
    mock_tts: bool = False,
    *,
    busy_intervals: list[tuple[float, float]] | list[list[float]] | None = None,
    scene_cuts: list[float] | None = None,
    ordered_clips: list[dict[str, Any]] | None = None,
    seam_y: int | None = None,
) -> tuple[Path, Path, Path]:
    """Synthesize consistent-voice cues onto freeze-expanded timeline -> (full_wav, timings_json, ass_path).

    Locks a single TTS voice + +0Hz pitch across every cue, prevents both pre-scene spoilers and
    post-scene spillover, enforces bounded collision resolution (zero cue cascade), verifies actual
    waveform onset/offset alignment, and writes ``03_timeline_expansion.json``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    cc_cfg = config.get("chapter_commentary", {})
    fps = int(config.get("runtime", {}).get("fps", 30))
    min_gap = float(cc_cfg.get("min_gap_between_lines_sec", 0.30))
    max_speed = float(cc_cfg.get("max_line_speedup", 1.15))
    sr = 48000

    busy = normalize_busy_intervals(busy_intervals)
    sorted_scene_cuts = sorted(float(c) for c in (scene_cuts or []) if 0.25 < float(c) < chapter_duration - 0.3)
    voice_pref = str(config.get("tts", {}).get("voice") or script.voice_name or VOICE_FALLBACK_CHAIN[0])
    chosen_voice = resolve_expressive_voice(voice_pref, mock_tts=mock_tts)
    cues = sorted(script.cues, key=lambda c: c.start_sec)

    # 1. Synthesize ALL cues with ONE strictly locked voice (if voice fails, restart whole chapter on fallback)
    voice_chain = [chosen_voice, *[v for v in VOICE_FALLBACK_CHAIN if v != chosen_voice]]
    synth_cues: list[tuple[CommentaryCue, Path, float, str, str]] = []
    active_voice = chosen_voice
    for candidate_voice in (voice_chain if not mock_tts else [chosen_voice]):
        synth_cues = []
        try:
            for cue in cues:
                rate_str, pitch_str = get_emotion_prosody(cue.emotion)
                raw_wav = out_dir / f"cue_{cue.cue_id:03d}.wav"
                dur = _synth_cue_wav(
                    cue.text,
                    candidate_voice,
                    rate_str,
                    raw_wav,
                    pitch=pitch_str,
                    mock_tts=mock_tts,
                    sr=sr,
                    allow_voice_fallback=False,
                )
                synth_cues.append((cue, raw_wav, dur, rate_str, pitch_str))
            active_voice = candidate_voice
            break
        except Exception as exc:
            if candidate_voice == voice_chain[-1] or mock_tts:
                raise
            log.warning(
                "Locked voice %s failed (%s); restarting ALL %d cues on next fallback voice to preserve 100%% voice consistency.",
                candidate_voice,
                exc,
                len(cues),
            )
    chosen_voice = active_voice

    # 2. Compute freeze-frame timeline expansion & bounded drift-safe exact placement (ZERO cascade!)
    cumulative_shift = 0.0
    cursor_exp = 0.0
    last_freeze_raw = -999.0
    last_placed_raw_end = 0.0
    placed_entries: list[tuple[dict[str, Any], Path]] = []
    freeze_events: list[dict[str, Any]] = []
    max_dialogue_overlap = 0.0

    soft_max_freezes = 4
    last_is_freeze = bool(synth_cues and synth_cues[-1][0].freeze_frame)
    busy_total_rt = sum(max(0.0, be - bs) for bs, be in busy)
    open_gap_ratio_rt = max(0.0, chapter_duration - busy_total_rt) / max(1.0, chapter_duration)
    max_wall_rt = _longest_dialogue_wall_sec(busy, chapter_duration)
    dialogue_walled_rt = bool(busy and chapter_duration >= 40.0 and (open_gap_ratio_rt < 0.40 or max_wall_rt >= 22.0))
    has_dialogue_wall_rt = max_wall_rt >= 12.0
    preapproved_mid_freezes = sum(1 for c, *_ in synth_cues[:-1] if c.freeze_frame)
    base_mid_freezes = (
        5
        if dialogue_walled_rt
        else min(3, max(1, soft_max_freezes - (1 if last_is_freeze else 0)))
    )
    max_mid_freezes = (
        min(6, max(base_mid_freezes, preapproved_mid_freezes))
        if (dialogue_walled_rt or has_dialogue_wall_rt)
        else base_mid_freezes
    )

    for idx, (cue, wav_path, dur, rate_str, pitch_str) in enumerate(synth_cues):
        is_last = idx == len(synth_cues) - 1
        max_raw_pos = chapter_duration if (is_last and cue.freeze_frame) else (chapter_duration - 0.5)
        orig_start_sec = round(max(0.0, min(max(0.0, max_raw_pos), float(cue.start_sec))), 3)
        t_raw = orig_start_sec
        ev_start = (
            round(max(0.0, min(chapter_duration, float(cue.visual_event_sec))), 3)
            if cue.visual_event_sec is not None
            else None
        )
        ev_end = (
            round(max(0.0, min(chapter_duration, float(cue.visual_event_end_sec))), 3)
            if cue.visual_event_end_sec is not None
            else None
        )

        want_freeze = (
            cue.freeze_frame
            and chapter_duration >= 10.0
            and (is_last or (len(freeze_events) < max_mid_freezes and (t_raw - last_freeze_raw) >= 4.0))
        )
        skip_cue = False
        is_instant_hook = idx == 0 and orig_start_sec <= 0.15

        if is_instant_hook:
            # Lock Kiko's 0.0s viral hook strictly at t=0.00s over the flash-forward visual (movie ducks smoothly)
            t_raw = 0.0
            orig_start_sec = 0.0

        if not want_freeze and busy and not is_instant_hook:
            t_exp_tent = max(cursor_exp, t_raw + cumulative_shift)
            raw_eff_start = max(0.0, t_exp_tent - cumulative_shift)
            ov = compute_busy_overlap(raw_eff_start, raw_eff_start + dur, busy)
            if ov > 0.35:
                # 1. Try slight speedup <= max_speed at current timestamp (zero start drift!)
                fixed = False
                for test_spd in (1.08, max_speed):
                    if compute_busy_overlap(raw_eff_start, raw_eff_start + (dur / test_spd), busy) <= 0.35:
                        sped_wav = out_dir / f"cue_{cue.cue_id:03d}_fit.wav"
                        wav_path, dur = _speed_up_wav(wav_path, test_spd, sped_wav, sr=sr, mock_tts=mock_tts)
                        fixed = True
                        break

                # 2. Forward-only bounded post-dialogue wait strictly within <= orig_start_sec + 1.8s (NEVER pull early!)
                if not fixed:
                    search_t = raw_eff_start
                    for bs, be in busy:
                        if be <= search_t:
                            continue
                        if bs >= search_t + dur:
                            break
                        cand_t = be + 0.05
                        if (cand_t - orig_start_sec) > 1.8 or cand_t + (dur / max_speed) > chapter_duration - 0.5:
                            break
                        if ev_end is not None and cand_t >= ev_end - 0.15:
                            break
                        if compute_busy_overlap(cand_t, cand_t + dur, busy) <= 0.35:
                            t_raw = round(cand_t, 3)
                            fixed = True
                            break
                        if compute_busy_overlap(cand_t, cand_t + (dur / max_speed), busy) <= 0.35:
                            sped_wav = out_dir / f"cue_{cue.cue_id:03d}_waitfit.wav"
                            wav_path, dur = _speed_up_wav(wav_path, max_speed, sped_wav, sr=sr, mock_tts=mock_tts)
                            t_raw = round(cand_t, 3)
                            fixed = True
                            break
                        search_t = cand_t

                # 3. Else promote to bounded freeze roast (<= orig_start_sec + 2.45s) OR DROP!
                if not fixed:
                    containing_end: float | None = None
                    for bs, be in busy:
                        if bs <= raw_eff_start < be:
                            containing_end = be
                            break
                    frz_target = (
                        round(min(chapter_duration - 0.5, containing_end + 0.05), 3)
                        if containing_end is not None
                        else round(min(chapter_duration - 0.5, raw_eff_start), 3)
                    )
                    next_t_rt = float(synth_cues[idx + 1][0].start_sec) if (idx + 1 < len(synth_cues)) else chapter_duration
                    is_gap_breaker_rt = has_dialogue_wall_rt and (
                        (frz_target - last_placed_raw_end) >= 10.5 or (next_t_rt - last_placed_raw_end) >= 12.5
                    )
                    eff_mid_cap_rt = min(6, max_mid_freezes + 1) if is_gap_breaker_rt else max_mid_freezes
                    if (
                        chapter_duration >= 10.0
                        and (frz_target - orig_start_sec) <= 2.45
                        and (ev_end is None or frz_target < ev_end - 0.10)
                        and len(freeze_events) < eff_mid_cap_rt
                        and (frz_target - last_freeze_raw) >= 4.0
                    ):
                        want_freeze = True
                        t_raw = frz_target
                    else:
                        log.warning(
                            "Dropping colliding cue %d at orig=%.2fs (eff=%.2fs, overlap=%.2fs, freeze budget %d/%d) "
                            "to keep zero cue-cascade drift.",
                            cue.cue_id,
                            orig_start_sec,
                            raw_eff_start,
                            ov,
                            len(freeze_events),
                            eff_mid_cap_rt,
                        )
                        skip_cue = True

        if skip_cue:
            continue

        # Prevent post-scene spillover on non-freeze mid-chapter cues when visual_event_end_sec is known
        if not want_freeze and not is_last and idx > 0 and ev_end is not None:
            ev_s_eff = ev_start if ev_start is not None else orig_start_sec
            if ev_end > ev_s_eff + 0.30:
                tent_raw_chk = round(max(0.0, max(cursor_exp, t_raw + cumulative_shift) - cumulative_shift), 3)
                if tent_raw_chk >= ev_end - 0.12:
                    log.warning(
                        "Dropping cue %d (raw=%.2fs >= visual_event_end=%.2fs) to prevent narrating AFTER the scene ended.",
                        cue.cue_id,
                        tent_raw_chk,
                        ev_end,
                    )
                    continue
                spill = (tent_raw_chk + dur) - ev_end
                if spill > 1.25:
                    if (tent_raw_chk + (dur / max_speed)) - ev_end <= 1.25:
                        sped_wav = out_dir / f"cue_{cue.cue_id:03d}_scenefit.wav"
                        wav_path, dur = _speed_up_wav(wav_path, max_speed, sped_wav, sr=sr, mock_tts=mock_tts)
                    elif (
                        chapter_duration >= 10.0
                        and len(freeze_events) < max_mid_freezes
                        and (tent_raw_chk - last_freeze_raw) >= 4.0
                    ):
                        want_freeze = True
                        t_raw = round(min(tent_raw_chk, ev_end - 0.22), 3)

        # Protect the FINAL non-freeze cue from EVER overflowing the video end (zero chopped-off endings!)
        if is_last and not want_freeze:
            tent_exp = max(cursor_exp, t_raw + cumulative_shift)
            max_end_allowed = chapter_duration + cumulative_shift - 0.45
            if tent_exp + dur > max_end_allowed:
                avail_end = max(0.5, max_end_allowed - tent_exp)
                if dur / max_speed <= avail_end:
                    spd = min(max_speed, dur / avail_end)
                    sped_wav = out_dir / f"cue_{cue.cue_id:03d}_endfit.wav"
                    wav_path, dur = _speed_up_wav(wav_path, spd, sped_wav, sr=sr, mock_tts=mock_tts)
                else:
                    # Promote final cue to a clean ending hold freeze so it NEVER clips at EOF
                    want_freeze = True
                    t_raw = round(min(chapter_duration, max(t_raw, chapter_duration - 0.12)), 3)

        if want_freeze:
            t_exp = t_raw + cumulative_shift
            if t_exp < cursor_exp:
                push = cursor_exp - t_exp
                if t_raw + push <= (chapter_duration if is_last else chapter_duration - 0.3):
                    t_raw = round(t_raw + push, 3)
                    t_exp = t_raw + cumulative_shift
                elif not is_last:
                    want_freeze = False

            # Pre-cut zone guard: if cursor_exp pushed a mid-chapter freeze into [ct - 0.55, ct + 0.15), step to ct + 0.18
            if want_freeze and idx > 0 and not is_last and sorted_scene_cuts:
                for ct in sorted_scene_cuts:
                    if (ct - 0.55) <= t_raw < (ct + 0.15):
                        if ev_start is not None and ev_start <= ct - 0.55:
                            break
                        step_raw = round(ct + 0.18, 3)
                        if (ev_end is None or step_raw < ev_end - 0.10) and step_raw <= chapter_duration - 0.35:
                            t_raw = step_raw
                            t_exp = round(t_raw + cumulative_shift, 3)
                        break

            # Hard drift guard for non-CTA freezes (<= 2.5s from orig_start_sec)
            if want_freeze and not is_last and abs(t_raw - orig_start_sec) > 2.5:
                log.warning(
                    "Dropping late freeze cue %d (orig=%.2fs -> t_raw=%.2fs, drift=%.2fs > 2.5s).",
                    cue.cue_id,
                    orig_start_sec,
                    t_raw,
                    abs(t_raw - orig_start_sec),
                )
                continue

        if want_freeze:
            # Gentle tempo cap (<=1.18x) preserves consistent vocal timbre while fitting freeze hold cleanly
            pre_target = 3.90 if is_last else 2.85
            if dur > pre_target:
                pre_spd = min(1.18, dur / max(1.0, pre_target - 0.10))
                if pre_spd > 1.01:
                    sped_wav = out_dir / f"cue_{cue.cue_id:03d}_sped.wav"
                    wav_path, dur = _speed_up_wav(wav_path, pre_spd, sped_wav, sr=sr, mock_tts=mock_tts)

            # Dynamic freeze hold: guarantees >=0.45s tail pad without unnatural chipmunk speedup
            max_hold = 4.6 if is_last else 3.6
            min_hold = 1.8 if is_last else 1.5
            raw_hold = min(max_hold, max(min_hold, dur + 0.60))
            freeze_frames = max(int(round(min_hold * fps)), min(int(round(max_hold * fps)), round(raw_hold * fps)))
            freeze_dur = round(freeze_frames / fps, 6)

            usable_window = max(0.9, freeze_dur - 0.55)
            if dur > usable_window:
                needed_speed = min(1.22, dur / usable_window)
                if needed_speed > 1.01:
                    sped_wav = out_dir / f"cue_{cue.cue_id:03d}_sped2.wav"
                    wav_path, dur = _speed_up_wav(wav_path, needed_speed, sped_wav, sr=sr, mock_tts=mock_tts)

            t_exp = round(t_raw + cumulative_shift, 3)
            placed_raw_sec = round(t_raw, 3)
            raw_drift_sec = round(abs(placed_raw_sec - orig_start_sec), 3)
            voice_start = round(t_exp + 0.12, 3)
            voice_end = round(min(t_exp + freeze_dur - 0.05, voice_start + dur), 3)
            pre_early = round(max(0.0, ev_start - placed_raw_sec), 3) if (ev_start is not None and idx > 0) else 0.0
            late_start = (
                round(max(0.0, placed_raw_sec - ev_end), 3)
                if (ev_end is not None and idx > 0 and not is_last)
                else 0.0
            )

            freeze_events.append(
                {
                    "cue_id": cue.cue_id,
                    "raw_time_sec": placed_raw_sec,
                    "expanded_start_sec": t_exp,
                    "expanded_end_sec": round(t_exp + freeze_dur, 3),
                    "freeze_dur_sec": round(freeze_dur, 3),
                    "freeze_frames": freeze_frames,
                }
            )
            cumulative_shift = round(cumulative_shift + freeze_dur, 6)
            last_freeze_raw = t_raw
            last_placed_raw_end = max(last_placed_raw_end, placed_raw_sec)
            cursor_exp = t_exp + freeze_dur + min_gap

            placed_entries.append(
                (
                    {
                        "cue_id": cue.cue_id,
                        "orig_start_sec": orig_start_sec,
                        "placed_raw_sec": placed_raw_sec,
                        "raw_drift_sec": raw_drift_sec,
                        "raw_start_sec": placed_raw_sec,
                        "raw_end_sec": placed_raw_sec,
                        "visual_event_sec": ev_start,
                        "visual_event_end_sec": ev_end,
                        "pre_event_early_sec": pre_early,
                        "late_start_after_event_end_sec": late_start,
                        "post_event_spill_sec": 0.0,
                        "start_sec": voice_start,
                        "end_sec": voice_end,
                        "text": cue.text,
                        "emphasis_word": cue.emphasis_word,
                        "emotion": cue.emotion,
                        "pause_emotion": cue.pause_emotion,
                        "voice_name": chosen_voice,
                        "voice_rate": rate_str,
                        "voice_pitch": pitch_str,
                        "freeze_frame": True,
                        "freeze_duration_sec": round(freeze_dur, 3),
                        "dialogue_overlap_sec": 0.0,
                        "sfx": meme_sfx.normalize_sfx_name(getattr(cue, "sfx", "none")),
                    },
                    wav_path,
                )
            )
        else:
            t_exp = max(cursor_exp, t_raw + cumulative_shift)
            placed_raw_sec = round(max(0.0, t_exp - cumulative_shift), 3)
            # Pre-cut zone guard: if cursor_exp pushed a mid-chapter cue into [ct - 0.55, ct + 0.15), step to ct + 0.18
            if idx > 0 and not is_last and sorted_scene_cuts:
                for ct in sorted_scene_cuts:
                    if (ct - 0.55) <= placed_raw_sec < (ct + 0.15):
                        if ev_start is not None and ev_start <= ct - 0.55:
                            break
                        step_raw = round(ct + 0.18, 3)
                        if (ev_end is None or step_raw < ev_end - 0.10) and step_raw < chapter_duration - 0.50:
                            placed_raw_sec = step_raw
                            t_exp = round(placed_raw_sec + cumulative_shift, 3)
                        break
            raw_drift_sec = round(abs(placed_raw_sec - orig_start_sec), 3)

            # HARD DRIFT GUARD: NEVER allow any non-freeze cue to drift > 2.5s from its visual moment!
            if raw_drift_sec > 2.5:
                log.warning(
                    "Dropping drifted non-freeze cue %d (orig=%.2fs -> placed_raw=%.2fs, drift=%.2fs > 2.5s) "
                    "to kill cue cascade.",
                    cue.cue_id,
                    orig_start_sec,
                    placed_raw_sec,
                    raw_drift_sec,
                )
                continue

            hard_end_cap = (chapter_duration - 0.45) + cumulative_shift
            if t_exp + (dur / max_speed) > hard_end_cap:
                log.warning(
                    "Skipping late overflowing non-freeze cue %d at %.2fs (cap=%.2fs) to protect clean ending.",
                    cue.cue_id,
                    t_exp,
                    hard_end_cap,
                )
                continue

            if idx + 1 < len(synth_cues):
                next_raw = float(synth_cues[idx + 1][0].start_sec)
                next_exp = min(hard_end_cap + min_gap, next_raw + cumulative_shift)
            else:
                next_exp = hard_end_cap + min_gap
            avail = max(0.5, (next_exp - t_exp) - min_gap)

            if dur > avail:
                needed_speed = min(max_speed, dur / avail)
                if needed_speed > 1.01:
                    sped_wav = out_dir / f"cue_{cue.cue_id:03d}_sped.wav"
                    wav_path, dur = _speed_up_wav(wav_path, needed_speed, sped_wav, sr=sr, mock_tts=mock_tts)

            voice_start = round(t_exp, 3)
            voice_end = round(voice_start + dur, 3)
            raw_end_sec = round(min(chapter_duration, placed_raw_sec + dur), 3)
            cursor_exp = voice_end + min_gap
            last_placed_raw_end = max(last_placed_raw_end, raw_end_sec)

            ov = 0.0 if is_instant_hook else compute_busy_overlap(placed_raw_sec, placed_raw_sec + dur, busy)
            max_dialogue_overlap = max(max_dialogue_overlap, ov)
            pre_early = round(max(0.0, ev_start - placed_raw_sec), 3) if (ev_start is not None and idx > 0) else 0.0
            late_start = (
                round(max(0.0, placed_raw_sec - ev_end), 3)
                if (ev_end is not None and idx > 0 and not is_last)
                else 0.0
            )
            post_spill = (
                round(max(0.0, raw_end_sec - ev_end), 3)
                if (ev_end is not None and idx > 0 and not is_last)
                else 0.0
            )

            placed_entries.append(
                (
                    {
                        "cue_id": cue.cue_id,
                        "orig_start_sec": orig_start_sec,
                        "placed_raw_sec": placed_raw_sec,
                        "raw_drift_sec": raw_drift_sec,
                        "raw_start_sec": placed_raw_sec,
                        "raw_end_sec": raw_end_sec,
                        "visual_event_sec": ev_start,
                        "visual_event_end_sec": ev_end,
                        "pre_event_early_sec": pre_early,
                        "late_start_after_event_end_sec": late_start,
                        "post_event_spill_sec": post_spill,
                        "start_sec": voice_start,
                        "end_sec": voice_end,
                        "text": cue.text,
                        "emphasis_word": cue.emphasis_word,
                        "emotion": cue.emotion,
                        "pause_emotion": cue.pause_emotion,
                        "voice_name": chosen_voice,
                        "voice_rate": rate_str,
                        "voice_pitch": pitch_str,
                        "freeze_frame": False,
                        "freeze_duration_sec": 0.0,
                        "dialogue_overlap_sec": ov,
                        "sfx": meme_sfx.normalize_sfx_name(getattr(cue, "sfx", "none")),
                    },
                    wav_path,
                )
            )

    expanded_duration = round(chapter_duration + cumulative_shift, 3)
    total_samples = max(sr, round(expanded_duration * sr))
    timeline_audio = np.zeros(total_samples, dtype=np.float32)

    placed_timings: list[dict[str, Any]] = []
    active_commentary_sec = 0.0
    max_audio_sync_drift = 0.0

    for entry, wav_path in placed_entries:
        if entry["start_sec"] >= expanded_duration - 0.10:
            continue
        with wave.open(str(wav_path), "rb") as wf:
            pcm = (
                np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32)
                / 32768.0
            )
        s_idx = min(total_samples - 1, max(0, round(entry["start_sec"] * sr)))
        e_idx = min(total_samples, s_idx + len(pcm))
        if e_idx > s_idx:
            timeline_audio[s_idx:e_idx] += pcm[: e_idx - s_idx]
        actual_end = round(min(expanded_duration, entry["start_sec"] + (e_idx - s_idx) / sr), 3)
        entry["end_sec"] = actual_end
        if not entry["freeze_frame"]:
            entry["raw_end_sec"] = round(
                min(chapter_duration, float(entry["placed_raw_sec"]) + max(0.0, actual_end - entry["start_sec"])),
                3,
            )
            if entry.get("visual_event_end_sec") is not None and entry["cue_id"] > 1:
                entry["post_event_spill_sec"] = round(
                    max(0.0, float(entry["raw_end_sec"]) - float(entry["visual_event_end_sec"])),
                    3,
                )
        # Verify placed waveform energy starts/ends tightly inside [start_sec, end_sec]
        seg_slice = timeline_audio[s_idx:e_idx]
        if len(seg_slice) > 0:
            active_idx = np.flatnonzero(np.abs(seg_slice) > 0.008)
            if len(active_idx) > 0:
                onset_drift = float(active_idx[0]) / float(sr)
                offset_drift = float((len(seg_slice) - 1) - active_idx[-1]) / float(sr)
                cue_audio_drift = round(max(onset_drift, offset_drift), 3)
                entry["audio_sync_drift_sec"] = cue_audio_drift
                max_audio_sync_drift = max(max_audio_sync_drift, cue_audio_drift)
        active_commentary_sec += max(0.0, actual_end - entry["start_sec"])
        placed_timings.append(entry)

    raw_full_wav = out_dir / "03_commentary_raw.wav"
    full_wav = out_dir / "03_commentary_full.wav"
    out_pcm = np.clip(timeline_audio * 32767.0, -32768, 32767).astype(np.int16)
    target_wav = full_wav if mock_tts else raw_full_wav
    with wave.open(str(target_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(out_pcm.tobytes())

    # Warm broadcast vocal EQ + gentle compression on Kiko's master commentary track
    if not mock_tts:
        ffutil.run(
            [
                "ffmpeg", "-y", "-i", str(raw_full_wav),
                "-af", "highpass=f=85,equalizer=f=3000:t=q:w=1.2:g=2.5,acompressor=threshold=-18dB:ratio=3:attack=10:release=120",
                "-ar", str(sr), "-ac", "1", "-c:a", "pcm_s16le",
                str(full_wav),
            ]
        )

    # Apply explicit silent reaction windows ("Talk -> Reaction -> Silence"): switch Kiko's pause pose
    # right over the silent physical-comedy gag and queue optional micro-SFX (e.g. "pop", "bonk", "boing").
    silent_beat_records: list[dict[str, Any]] = []
    raw_silent_beats_list = [b for b in (getattr(script, "beats", []) or []) if b.type == "silence"]
    ordered_for_sb = sorted(placed_timings, key=lambda x: float(x.get("start_sec", 0.0)))
    for sb in raw_silent_beats_list:
        raw_sb_s = float(sb.clip_start)
        raw_sb_dur = float(sb.duration or max(1.5, float(sb.clip_end) - raw_sb_s))
        frz_shift = sum(
            float(fe.get("freeze_dur_sec", 0.0))
            for fe in freeze_events
            if float(fe.get("raw_time_sec", 0.0)) <= raw_sb_s + 1e-4
        )
        exp_sb_s = round(max(0.0, min(expanded_duration, raw_sb_s + frz_shift)), 3)
        exp_sb_e = round(min(expanded_duration, exp_sb_s + raw_sb_dur), 3)
        mapped_emo = normalize_kiko_pose_to_emotion(sb.kiko_pose)
        # Update the immediately preceding placed cue's pause_emotion so Kiko visibly reacts during the silence.
        prev_cue = None
        for pt in ordered_for_sb:
            if float(pt.get("end_sec", 0.0)) <= exp_sb_s + 0.65:
                prev_cue = pt
            else:
                break
        if prev_cue is not None:
            prev_cue["pause_emotion"] = mapped_emo
        sb_sfx_norm = meme_sfx.normalize_sfx_name(sb.sfx) if sb.sfx else "none"
        silent_beat_records.append(
            {
                "type": "silence",
                "raw_clip_start": round(raw_sb_s, 2),
                "expanded_start_sec": exp_sb_s,
                "expanded_end_sec": exp_sb_e,
                "duration": round(raw_sb_dur, 2),
                "kiko_pose": str(sb.kiko_pose),
                "kiko_emotion": mapped_emo,
                "sfx": None if sb_sfx_norm == "none" else sb_sfx_norm,
            }
        )

    sfx_enabled = bool(cc_cfg.get("meme_sfx_enabled", True))
    sfx_max = int(cc_cfg.get("meme_sfx_max_per_part", 7))
    sfx_min_spacing = float(cc_cfg.get("meme_sfx_min_spacing_sec", 4.5))
    sfx_events = meme_sfx.plan_sfx_events(
        placed_timings,
        freeze_events,
        ordered_clips=ordered_clips,
        max_sfx=sfx_max,
        min_spacing_sec=sfx_min_spacing,
        enabled=sfx_enabled,
    )
    if sfx_enabled and silent_beat_records:
        for sbr in silent_beat_records:
            sname = sbr.get("sfx")
            if not sname or len(sfx_events) >= sfx_max:
                continue
            ts_ev = float(sbr["expanded_start_sec"])
            if any(abs(ts_ev - float(ev.get("expanded_sec", -99.0))) < 2.2 for ev in sfx_events):
                continue
            sfx_events.append(
                {
                    "cue_id": 0,
                    "expanded_sec": round(ts_ev, 3),
                    "sfx": str(sname),
                    "source": "silent_beat",
                    "gain_db": 0.0,
                }
            )
        sfx_events.sort(key=lambda ev: float(ev.get("expanded_sec", 0.0)))
    sfx_wav_path = ""
    if freeze_events or sfx_events:
        sfx_wav = meme_sfx.render_master_sfx_track(
            freeze_events,
            sfx_events,
            expanded_duration,
            out_dir / "03_freeze_sfx.wav",
            sr=sr,
        )
        sfx_wav_path = str(sfx_wav)

    timings_json = out_dir / "03_cue_timings.json"
    timings_json.write_text(json.dumps(placed_timings, indent=2) + "\n", encoding="utf-8")

    last_cue_end = max((float(t["end_sec"]) for t in placed_timings), default=0.0)
    cta_end_offset = round(max(0.0, expanded_duration - last_cue_end), 3)
    max_raw_drift = round(max((float(t.get("raw_drift_sec", 0.0)) for t in placed_timings), default=0.0), 3)
    max_pre_event_early = round(max((float(t.get("pre_event_early_sec", 0.0)) for t in placed_timings), default=0.0), 3)
    max_late_start = round(
        max((float(t.get("late_start_after_event_end_sec", 0.0)) for t in placed_timings), default=0.0), 3
    )
    max_post_spill = round(max((float(t.get("post_event_spill_sec", 0.0)) for t in placed_timings), default=0.0), 3)
    distinct_voices = sorted({str(t.get("voice_name", chosen_voice)) for t in placed_timings}) or [chosen_voice]
    pitches_hz = [_parse_prosody_int(str(t.get("voice_pitch", "+0Hz"))) for t in placed_timings] or [0]
    rates_pct = [_parse_prosody_int(str(t.get("voice_rate", "+8%"))) for t in placed_timings] or [8]
    voice_pitch_spread_hz = max(pitches_hz) - min(pitches_hz)
    voice_rate_spread_pct = max(rates_pct) - min(rates_pct)

    # Measure actual max silent gap on the placed expanded timeline
    silent_gaps: list[float] = []
    if placed_timings:
        ordered_p = sorted(placed_timings, key=lambda x: float(x["start_sec"]))
        silent_gaps.append(max(0.0, float(ordered_p[0]["start_sec"])))
        prev_e = float(ordered_p[0]["end_sec"])
        for pt in ordered_p[1:]:
            silent_gaps.append(max(0.0, float(pt["start_sec"]) - prev_e))
            prev_e = max(prev_e, float(pt["end_sec"]))
        silent_gaps.append(max(0.0, expanded_duration - prev_e))
    else:
        silent_gaps.append(expanded_duration)
    max_silent_gap = round(max(silent_gaps, default=0.0), 3)
    freeze_ts_list = [round(float(e["expanded_start_sec"]), 2) for e in freeze_events]

    expansion_meta = {
        "raw_duration_sec": round(chapter_duration, 3),
        "expanded_duration_sec": expanded_duration,
        "voice_used": chosen_voice,
        "distinct_voices": distinct_voices,
        "voice_pitch_spread_hz": voice_pitch_spread_hz,
        "voice_rate_spread_pct": voice_rate_spread_pct,
        "scene_cuts": sorted_scene_cuts,
        "freeze_events": freeze_events,
        "freeze_timestamps": freeze_ts_list,
        "freeze_sfx_timestamps": freeze_ts_list,
        "freeze_count": len(freeze_events),
        "silent_beats": silent_beat_records,
        "silent_beat_count": len(silent_beat_records),
        "sfx_events": sfx_events,
        "meme_sfx_count": len(sfx_events),
        "active_commentary_sec": round(active_commentary_sec, 3),
        "commentary_share": round(active_commentary_sec / max(0.1, expanded_duration), 4),
        "max_dialogue_overlap_sec": round(max_dialogue_overlap, 3),
        "max_raw_drift_sec": max_raw_drift,
        "max_pre_event_early_sec": max_pre_event_early,
        "max_late_start_after_event_end_sec": max_late_start,
        "max_post_event_spill_sec": max_post_spill,
        "max_audio_sync_drift_sec": round(max_audio_sync_drift, 3),
        "max_silent_gap_sec": max_silent_gap,
        "cta_end_offset_sec": cta_end_offset,
        "cta_end_padding_sec": cta_end_offset,
        "distinct_emotions": sorted({t["emotion"] for t in placed_timings}),
        "sfx_wav": sfx_wav_path,
    }
    (out_dir / "03_timeline_expansion.json").write_text(
        json.dumps(expansion_meta, indent=2) + "\n", encoding="utf-8"
    )

    ass_path = out_dir / "05_captions.ass"
    if placed_timings:
        caption_engine.build_chapter_pop_captions(
            placed_timings, full_wav, ass_path, config, mock_tts=mock_tts, seam_y=seam_y
        )
    else:
        ass_path.write_text("", encoding="utf-8")

    return full_wav, timings_json, ass_path
