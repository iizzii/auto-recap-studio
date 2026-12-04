"""Viral Packaging & In-Video Retention Engine for YouTube Shorts and Instagram Reels.

Provides:
- AI-generated (with strong deterministic fallback) platform-specific viral titles, scroll-stopping
  hooks, debate-bait captions, YouTube SEO tags, pinned first-comment copy, mid-video comment prompts,
  and spoken Kiko outro CTAs ("Follow for Part 2!").
- Peak-CTR cover frame selector (scores sharpness, contrast, and saturation across the upper movie stage).
- Seamless in-video Viral Enhancer: appends a real animated lip-synced Kiko 2.0 spoken outro stinger
  over an ease-out cliffhanger freeze + glowing "FOLLOW FOR PART 2" CTA card, plus a continuous 5px
  neon completion progress bar and a mid-video comment-bait micro-badge.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
import wave
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel

from pipeline import chapter_commentator, ffutil, host_animator, video_composer

log = logging.getLogger(__name__)

_GENRE_ACCENTS: dict[str, tuple[int, int, int]] = {
    "comedy": (255, 216, 77),
    "horror_comedy": (46, 230, 197),
    "action_scifi": (44, 224, 255),
    "emotional_drama": (255, 184, 92),
}


class ViralPackage(BaseModel):
    """Platform-tailored viral metadata + in-video engagement prompts."""

    youtube_title: str
    youtube_description: str
    youtube_tags: list[str]
    instagram_hook_line: str
    instagram_caption: str
    instagram_hashtags: list[str]
    pinned_comment: str
    mid_video_prompt: str
    outro_spoken_cta: str


# Plain-type wire schema for google-genai constrained JSON output
class _GeminiViralWire(BaseModel):
    youtube_title: str
    instagram_hook_line: str
    debate_question: str
    seo_summary: str
    pinned_comment: str
    mid_video_prompt: str
    outro_spoken_cta: str
    youtube_tags: list[str]
    instagram_hashtags: list[str]


def _load_bold_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        video_composer._FONTS_DIR / "Montserrat-ExtraBold.ttf",
        Path("/usr/share/fonts/truetype/montserrat/Montserrat-ExtraBold.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
    ):
        if candidate.exists():
            try:
                return ImageFont.truetype(str(candidate), size)
            except OSError:
                continue
    return ImageFont.load_default()


def _clean_tag_word(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "", str(raw or "").lstrip("#"))


def _default_outro_cta(part: int, total_parts: int) -> str:
    if total_parts > 1 and part < total_parts:
        nxt = part + 1
        if nxt == total_parts:
            return f"Nah, the finale twist is actually insane! Hit follow for Part {nxt}, dropping tomorrow!"
        return f"Hold up — you HAVE to see what happens next! Hit follow for Part {nxt}, dropping tomorrow!"
    return "Wait — rate that crazy twist out of 10 in the comments and hit follow for tomorrow's film!"


def _build_fallback_viral_package(
    work_title: str,
    part: int,
    total_parts: int,
    headline: str,
    cliffhanger: str,
    attribution_text: str,
    genre: str,
) -> ViralPackage:
    """High-converting deterministic viral package when Gemini is unavailable or mocked."""
    clean_head = " ".join(str(headline or "").strip().split())
    title_case_head = clean_head.title() if clean_head.isupper() else clean_head
    if not title_case_head:
        title_case_head = f"They Made The Worst Mistake In {work_title}"

    part_badge = f" (Part {part}/{total_parts})" if total_parts > 1 else ""
    yt_title = f"{title_case_head[:58]} 😱{part_badge} #shorts"[:98]

    ig_hook = (
        f"{title_case_head}… wait till the final 5 seconds 💀🎬"
        if len(title_case_head) <= 55
        else f"{title_case_head[:68]}… 💀🎬"
    )
    debate_q = (
        "Be honest — would you run straight back or try to fight them? 👀👇"
        if genre in ("horror_comedy", "action_scifi")
        else "Be honest — what would YOU have done in that exact moment? 👀👇"
    )
    follow_line = (
        f"🔔 Follow @kikosreel — Part {part + 1}/{total_parts} drops TOMORROW!"
        if total_parts > 1 and part < total_parts
        else "🔔 Follow @kikosreel — a brand-new animated film commentary drops EVERY DAY!"
    )
    sub_line = (
        f"🔔 Subscribe to @kikosreel — Part {part + 1}/{total_parts} drops TOMORROW!"
        if total_parts > 1 and part < total_parts
        else "🔔 Subscribe to @kikosreel — new animated short film commentary EVERY DAY!"
    )
    save_line = "💾 Save this so you don't lose the series & send it to a friend who loves wild plot twists!"

    slug_tag = "#" + _clean_tag_word(work_title.title())
    ig_tags = [
        slug_tag if len(slug_tag) > 2 else "#ShortFilm",
        "#MovieRecap",
        "#AnimatedShort",
        "#PlotTwist",
        "#KikosReel",
    ]
    yt_tags = [
        work_title.lower(),
        f"{work_title.lower()} recap",
        "movie recap",
        "animated short film",
        "3d animation",
        "plot twist",
        "movie commentary",
        "short film explained",
        "kikos reel",
        "shorts",
        "viral shorts",
        genre.replace("_", " "),
    ]

    yt_desc_blocks = [
        ig_hook,
        debate_q,
        sub_line,
    ]
    if cliffhanger.strip():
        yt_desc_blocks.append(cliffhanger.strip())
    if attribution_text.strip():
        yt_desc_blocks.append(attribution_text.strip())
    yt_desc_blocks.append("Narration generated with text-to-speech.")

    ig_cap_blocks = [
        ig_hook,
        debate_q,
        f"{follow_line}\n{save_line}",
    ]
    if attribution_text.strip():
        ig_cap_blocks.append(f"🎬 Film: {attribution_text.strip()}")

    pinned = (
        f"{debate_q} "
        + (
            f"Part {part + 1}/{total_parts} drops tomorrow — hit follow/subscribe so it hits your feed! 🐱🔥"
            if total_parts > 1 and part < total_parts
            else "Drop your rating 1–10 below & follow for tomorrow's new film! 🐱🔥"
        )
    )
    mid_prompt = (
        "💬 WOULD YOU SURVIVE THIS?"
        if genre in ("horror_comedy", "action_scifi")
        else "💬 WOULD YOU DO THE SAME?"
    )
    return ViralPackage(
        youtube_title=yt_title,
        youtube_description="\n\n".join(yt_desc_blocks),
        youtube_tags=yt_tags,
        instagram_hook_line=ig_hook,
        instagram_caption="\n\n".join(ig_cap_blocks),
        instagram_hashtags=ig_tags,
        pinned_comment=pinned,
        mid_video_prompt=mid_prompt,
        outro_spoken_cta=_default_outro_cta(part, total_parts),
    )


def generate_viral_package(
    *,
    work_title: str,
    part: int,
    total_parts: int,
    headline: str,
    cliffhanger: str,
    cues_text: str,
    attribution_text: str,
    genre: str,
    config: dict[str, Any],
    mock_llm: bool = False,
) -> ViralPackage:
    """Generate high-CTR, high-engagement YouTube Shorts & Instagram Reels viral copy via Gemini."""
    fallback = _build_fallback_viral_package(
        work_title, part, total_parts, headline, cliffhanger, attribution_text, genre
    )
    if mock_llm:
        return fallback

    part_desc = f"Part {part} of {total_parts}" if total_parts > 1 else "Standalone 1-part short"
    next_note = (
        f"Part {part + 1}/{total_parts} drops tomorrow. NEVER mention any specific clock time or timezone (NO '7 PM', 'at 7', or 'IST')."
        if total_parts > 1 and part < total_parts
        else "This is the finale; a brand-new film drops tomorrow. NEVER mention any specific clock time or timezone."
    )
    prompt = f"""You are an elite viral growth strategist for YouTube Shorts and Instagram Reels (@kikosreel — a charismatic 3D orange cat host named Kiko reacting to indie 3D & classic animated short films).

Write MAXIMUM-ENGAGEMENT, HIGH-CTR viral packaging for this video:
- Film: {work_title} ({genre})
- Episode: {part_desc}
- Next Episode Rule: {next_note}
- On-Screen Headline: {headline}
- Cliffhanger: {cliffhanger}
- Kiko's Commentary Lines:
{cues_text[:1800]}

STRICT VIRALITY RULES:
1. youtube_title: 45-68 chars, intense CURIOSITY GAP (make viewers NEED to click/watch), 1-2 expressive emojis, include "(Part {part}/{total_parts})" if multi-part + "#shorts". NEVER start with a boring title like "{work_title} Part 1".
2. instagram_hook_line: <= 88 chars! Must sit ABOVE Instagram's "...more" fold and trigger immediate intrigue/shock about the EXACT plot twist in this episode.
3. debate_question: ONE razor-sharp, specific binary debate question tied directly to a character's dumb decision or wild moment in this episode so viewers flood the comments arguing! (Example: "Be honest — are you running back to the bus or fighting the mushroom grandpa? 👀🍄")
4. seo_summary: 1-2 natural-language searchable sentences describing the animated short film & Kiko's commentary (helps Instagram Search & YouTube Search index the video).
5. pinned_comment: Friendly, provocative 1-2 sentence first comment from Kiko asking the debate question + teasing tomorrow's drop (STRICTLY NO specific clock time or timezone — only say "tomorrow")!
6. mid_video_prompt: Ultra-short 3 to 5 ALL-CAPS words starting with "💬 " for a subtle on-screen comment badge (e.g. "💬 WOULD YOU RUN OR FIGHT?").
7. outro_spoken_cta: 12 to 18 punchy words for Kiko to SPEAK aloud at the very end!
   - If Part {part} < {total_parts}: MUST explicitly tell viewers to "hit follow for Part {part + 1}" and tease the cliffhanger + "dropping tomorrow" (NEVER mention any specific clock time or timezone like "7 PM", "at 7", or "IST")!
   - If final part: MUST ask viewers to rate the twist 1-10 in the comments AND hit follow for tomorrow's film (NEVER mention any clock time or timezone)!
8. youtube_tags: 10-14 high-volume search tags (no # symbols).
9. instagram_hashtags: EXACTLY 5 tight niche hashtags (NO generic spam like #fyp #viral #explorepage). Always include #KikosReel and #MovieRecap.

Return ONLY valid JSON matching the schema."""

    try:
        raw = chapter_commentator.call_gemini_structured(
            prompt=prompt,
            images=[],
            wire_schema=_GeminiViralWire,
            config=config,
            label=f"viral_packager_p{part}",
        )
        wire = _GeminiViralWire(**raw)

        yt_title = chapter_commentator.strip_release_clock_time(wire.youtube_title.strip())
        if "#shorts" not in yt_title.lower() and len(yt_title) <= 88:
            yt_title = f"{yt_title} #shorts"
        yt_title = yt_title[:98]

        hook = chapter_commentator.strip_release_clock_time(wire.instagram_hook_line.strip())[:120]
        debate = chapter_commentator.strip_release_clock_time(wire.debate_question.strip())
        seo = chapter_commentator.strip_release_clock_time(wire.seo_summary.strip())

        follow_line = (
            f"🔔 Follow @kikosreel — Part {part + 1}/{total_parts} drops TOMORROW!"
            if total_parts > 1 and part < total_parts
            else "🔔 Follow @kikosreel — a new animated film drops EVERY DAY!"
        )
        sub_line = (
            f"🔔 Subscribe to @kikosreel — Part {part + 1}/{total_parts} drops TOMORROW!"
            if total_parts > 1 and part < total_parts
            else "🔔 Subscribe to @kikosreel — new animated short film commentary EVERY DAY!"
        )
        save_line = "💾 Save this so you don't lose the series & send it to a friend who loves crazy twists!"

        yt_desc_blocks = [hook, debate, sub_line]
        if seo:
            yt_desc_blocks.append(seo)
        if attribution_text.strip():
            yt_desc_blocks.append(attribution_text.strip())
        yt_desc_blocks.append("Narration generated with text-to-speech.")

        ig_cap_blocks = [hook, debate, f"{follow_line}\n{save_line}"]
        if seo:
            ig_cap_blocks.append(seo)
        if attribution_text.strip():
            ig_cap_blocks.append(f"🎬 Film: {attribution_text.strip()}")

        ig_tags: list[str] = []
        seen: set[str] = set()
        for t in wire.instagram_hashtags:
            norm = "#" + _clean_tag_word(t)
            if len(norm) > 2 and norm.lower() not in seen and norm.lower() not in ("#fyp", "#viral", "#foryou"):
                seen.add(norm.lower())
                ig_tags.append(norm)
            if len(ig_tags) >= 5:
                break
        for fb_t in fallback.instagram_hashtags:
            if len(ig_tags) >= 5:
                break
            if fb_t.lower() not in seen:
                seen.add(fb_t.lower())
                ig_tags.append(fb_t)

        yt_tags = [str(t).lstrip("#").strip() for t in wire.youtube_tags if str(t).strip()][:15]
        if not yt_tags:
            yt_tags = fallback.youtube_tags

        outro_cta = chapter_commentator.strip_release_clock_time(wire.outro_spoken_cta.strip())
        if total_parts > 1 and part < total_parts and "follow" not in outro_cta.lower():
            outro_cta = f"{outro_cta.rstrip('.!')} — hit follow for Part {part + 1}!"
        if len(outro_cta.split()) < 6 or len(outro_cta.split()) > 26:
            outro_cta = fallback.outro_spoken_cta

        mid_prompt = wire.mid_video_prompt.strip().upper()[:38]
        if not mid_prompt:
            mid_prompt = fallback.mid_video_prompt

        pinned_clean = chapter_commentator.strip_release_clock_time(wire.pinned_comment.strip()) or fallback.pinned_comment
        return ViralPackage(
            youtube_title=yt_title,
            youtube_description="\n\n".join(yt_desc_blocks),
            youtube_tags=yt_tags,
            instagram_hook_line=hook,
            instagram_caption="\n\n".join(ig_cap_blocks),
            instagram_hashtags=ig_tags,
            pinned_comment=pinned_clean,
            mid_video_prompt=mid_prompt,
            outro_spoken_cta=outro_cta,
        )
    except Exception as exc:
        log.warning("Gemini viral packaging unavailable (%s); using high-CTR deterministic package.", exc)
        return fallback


def pick_peak_cover_offset_ms(
    video_path: Path,
    out_jpg: Path | None = None,
    sample_count: int = 20,
) -> int:
    """Pick the highest-CTR cover frame timestamp (ms) by scoring sharpness, contrast & saturation.

    Scans 12%..82% of the video inside the upper movie stage (y=200..1050), skipping dark/fade frames.
    """
    cap = cv2.VideoCapture(str(video_path))
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps <= 0 or n_frames <= 10:
            return 1500
        dur_sec = n_frames / fps
        start_s = max(1.5, dur_sec * 0.12)
        end_s = max(start_s + 1.0, dur_sec * 0.82)

        best_score = -1.0
        best_ms = 1500
        best_frame: np.ndarray | None = None

        for i in range(max(4, sample_count)):
            frac = i / max(1, sample_count - 1)
            t_sec = start_s + (end_s - start_s) * frac
            cap.set(cv2.CAP_PROP_POS_MSEC, t_sec * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]
            roi = frame[int(h * 0.12) : int(h * 0.56), int(w * 0.05) : int(w * 0.95)]
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            luma = float(gray.mean())
            if luma < 26.0 or luma > 235.0:
                continue
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            contrast = float(gray.std())
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            sat = float(hsv[:, :, 1].mean())
            score = math.log1p(max(0.0, sharpness)) * (0.5 + contrast / 64.0) * (0.6 + sat / 128.0)
            if score > best_score:
                best_score = score
                best_ms = int(round(t_sec * 1000.0))
                best_frame = frame

        if out_jpg is not None and best_frame is not None:
            out_jpg.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_jpg), best_frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        log.info("Selected peak-CTR cover frame at %dms (score=%.2f).", best_ms, best_score)
        return best_ms
    finally:
        cap.release()


def _synth_outro_voice_wav(
    text: str,
    out_wav: Path,
    work_dir: Path,
    *,
    voice_name: str | None = None,
    mock_tts: bool = False,
) -> tuple[Path, float]:
    """Synthesize Kiko's spoken Outro CTA WAV (48kHz stereo PCM) matching the video's locked voice & consistent timbre."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if mock_tts:
        dur = max(2.2, min(4.2, len(text.split()) / 3.6))
        sr = 48000
        n = int(round(dur * sr))
        t = np.arange(n, dtype=np.float32) / float(sr)
        sig = (0.18 * np.sin(2.0 * np.pi * 320.0 * t) * (0.5 + 0.5 * np.sin(2.0 * np.pi * 7.0 * t))).astype(np.float32)
        pcm = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)
        stereo = np.column_stack([pcm, pcm]).reshape(-1)
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(stereo.tobytes())
        return out_wav, dur

    import edge_tts

    raw_mp3 = work_dir / "outro_voice_raw.mp3"

    async def _gen(v_name: str) -> None:
        comm = edge_tts.Communicate(text, voice=v_name, rate="+9%", pitch="+0Hz")
        await comm.save(str(raw_mp3))

    candidates = [
        *( [voice_name] if voice_name else [] ),
        *[v for v in chapter_commentator.VOICE_FALLBACK_CHAIN if v != voice_name],
    ]
    last_err: Exception | None = None
    for voice in candidates:
        try:
            asyncio.run(_gen(voice))
            if raw_mp3.exists() and raw_mp3.stat().st_size > 1000:
                break
        except Exception as exc:
            last_err = exc
            log.warning("Outro edge-tts voice %s failed: %s", voice, exc)
    if not raw_mp3.exists() or raw_mp3.stat().st_size <= 1000:
        raise RuntimeError(f"Failed to synthesize Kiko outro CTA audio: {last_err}")

    # Trim leading/trailing silence, normalize to stereo 48kHz before adelay/apad, and loudnorm to -14 LUFS
    trimmed_wav = work_dir / "outro_voice_trimmed.wav"
    ffutil.run(
        [
            "ffmpeg", "-y",
            "-i", str(raw_mp3),
            "-af", (
                "aformat=sample_rates=48000:channel_layouts=stereo,"
                "silenceremove=start_periods=1:start_threshold=-42dB:start_silence=0.04,"
                "areverse,silenceremove=start_periods=1:start_threshold=-42dB:start_silence=0.04,areverse,"
                "adelay=160|160,apad=pad_dur=0.45,loudnorm=I=-14:TP=-1.0:LRA=7"
            ),
            "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
            str(trimmed_wav),
        ]
    )
    dur = max(1.8, ffutil.duration(trimmed_wav))
    trimmed_wav.replace(out_wav)
    return out_wav, dur


def _write_outro_pop_ass(text: str, total_dur: float, out_ass: Path) -> Path:
    """Generate dynamic 2-4 word phrase-chunk gold/white ASS captions synced across the outro clip."""
    words = [w.strip().rstrip(".,;") for w in text.split() if w.strip().rstrip(".,;")]
    if not words:
        out_ass.write_text("", encoding="utf-8")
        return out_ass

    start_t = 0.14
    usable_dur = max(0.8, total_dur - 0.54)
    weights = [max(2, len(re.sub(r"[^A-Za-z0-9]", "", w))) for w in words]
    w_sum = float(sum(weights))

    def _fmt(sec: float) -> str:
        cs = max(0, int(round(sec * 100.0)))
        hh, rem = divmod(cs, 360000)
        mm, rem = divmod(rem, 6000)
        ss, cc = divmod(rem, 100)
        return f"{hh}:{mm:02d}:{ss:02d}.{cc:02d}"

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        "PlayResX: 1080\n"
        "PlayResY: 1920\n"
        "WrapStyle: 2\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: Pop,Montserrat ExtraBold,76,&H00FFFFFF,&H00FFFFFF,&H000A0C12,&H80000000,"
        "-1,0,0,0,100,100,0,0,1,6,3,2,44,44,805,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    # Build word slots and pack into 2-4 word phrase chunks
    slots: list[tuple[str, float, float]] = []
    cur = start_t
    for w, wt in zip(words, weights, strict=True):
        dur_w = max(0.11, usable_dur * (wt / w_sum))
        end_w = min(total_dur - 0.10, cur + dur_w)
        disp = w.upper().replace("{", "").replace("}", "")
        slots.append((disp, cur, end_w))
        cur = end_w

    chunks: list[list[tuple[str, float, float]]] = []
    idx = 0
    while idx < len(slots):
        chunk: list[tuple[str, float, float]] = []
        chars = 0
        while idx < len(slots) and len(chunk) < 4:
            cand = slots[idx][0]
            add_len = len(cand) + (1 if chunk else 0)
            if chunk and chars + add_len > 22:
                break
            chunk.append(slots[idx])
            chars += add_len
            idx += 1
        chunks.append(chunk)

    events: list[str] = []
    for chunk in chunks:
        for active_i, (_w, ws, we) in enumerate(chunk):
            if we <= ws + 0.02:
                continue
            parts_txt: list[str] = []
            for j, (tok, _js, _je) in enumerate(chunk):
                if j == active_i:
                    parts_txt.append(f"{{\\c&H004DD8FF&\\fscx108\\fscy108}}{tok}{{\\c&H00FFFFFF&\\fscx100\\fscy100}}")
                else:
                    parts_txt.append(tok)
            events.append(f"Dialogue: 0,{_fmt(ws)},{_fmt(we)},Pop,,0,0,0,,{' '.join(parts_txt)}")

    out_ass.parent.mkdir(parents=True, exist_ok=True)
    out_ass.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return out_ass


def _render_outro_cta_card_png(
    part: int,
    total_parts: int,
    genre: str,
    out_png: Path,
    *,
    protect_kiko_headroom: bool = True,
    end_cta_label: str | None = None,
) -> Path:
    """Render a sleek dark-glass payoff-matched CTA card over the upper movie world."""
    w, h = 1080, 1920
    accent = _GENRE_ACCENTS.get(genre, _GENRE_ACCENTS["comedy"])
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Subtle cinematic dim over upper movie stage (faded out above captions & Kiko's pop-out headroom!)
    dim_end = 1020 if protect_kiko_headroom else 1220
    draw.rectangle([0, 0, w, dim_end], fill=(8, 10, 18, 125))
    if protect_kiko_headroom:
        for dy in range(60):
            a = int(round(125 * (1.0 - dy / 60.0)))
            draw.line([(0, dim_end + dy), (w, dim_end + dy)], fill=(8, 10, 18, a))

    custom_cta = " ".join(str(end_cta_label or "").strip().upper().split())
    if custom_cta:
        if "•" in custom_cta:
            head_p, tail_p = [seg.strip() for seg in custom_cta.split("•", 1)]
            main_txt = head_p[:42] or custom_cta[:42]
            sub_txt = f"@KIKOSREEL   •   {tail_p[:32]}" if tail_p else "@KIKOSREEL   •   NEW FILM DAILY"
        else:
            main_txt = custom_cta[:42]
            sub_txt = (
                "@KIKOSREEL   •   DROPS TOMORROW"
                if (total_parts > 1 and part < total_parts)
                else "FOLLOW @KIKOSREEL  •  NEW FILM DAILY"
            )
    elif total_parts > 1 and part < total_parts:
        nxt = part + 1
        main_txt = f"FOLLOW FOR PART {nxt}" + (" (FINALE)" if nxt == total_parts else "")
        sub_txt = "@KIKOSREEL   •   DROPS TOMORROW"
    else:
        main_txt = "RATE THIS ENDING 1–10"
        sub_txt = "FOLLOW @KIKOSREEL  •  NEW FILM DAILY"

    # Centered glowing dark-glass card at y=470..735 (well below top headline & well above Kiko's raised paws!)
    cx0, cy0, cx1, cy1 = 84, 470, w - 84, 735
    draw.rounded_rectangle(
        [cx0 - 6, cy0 - 6, cx1 + 6, cy1 + 6],
        radius=38,
        fill=(*accent, 55),
    )
    draw.rounded_rectangle(
        [cx0, cy0, cx1, cy1],
        radius=34,
        fill=(12, 15, 26, 236),
        outline=(*accent, 255),
        width=5,
    )

    # Primary headline inside card
    f_main = _load_bold_font(54)
    for sz in (56, 50, 44, 38):
        cand = _load_bold_font(sz)
        bb = draw.textbbox((0, 0), main_txt, font=cand)
        if (bb[2] - bb[0]) <= (cx1 - cx0 - 70):
            f_main = cand
            break
    mb = draw.textbbox((0, 0), main_txt, font=f_main)
    mx = (w - (mb[2] - mb[0])) // 2 - mb[0]
    my = cy0 + 54 - mb[1]
    draw.text((mx + 2, my + 3), main_txt, font=f_main, fill=(0, 0, 0, 210))
    draw.text((mx, my), main_txt, font=f_main, fill=(255, 255, 255, 255))

    # Accent subtitle pill inside card
    f_sub = _load_bold_font(26)
    for sz in (28, 25, 22):
        cand = _load_bold_font(sz)
        bb = draw.textbbox((0, 0), sub_txt, font=cand)
        if (bb[2] - bb[0]) <= (cx1 - cx0 - 80):
            f_sub = cand
            break
    sb = draw.textbbox((0, 0), sub_txt, font=f_sub)
    sw = (sb[2] - sb[0]) + 48
    sh = 52
    sx0 = (w - sw) // 2
    sy0 = cy1 - 86
    draw.rounded_rectangle(
        [sx0, sy0, sx0 + sw, sy0 + sh],
        radius=26,
        fill=(*accent, 245),
    )
    stx = (w - (sb[2] - sb[0])) // 2 - sb[0]
    sty = sy0 + (sh - (sb[3] - sb[1])) // 2 - sb[1]
    draw.text((stx, sty), sub_txt, font=f_sub, fill=(10, 12, 18, 255))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png, format="PNG")
    return out_png


def _render_top_pill_png(label: str, genre: str, out_png: Path, *, accent_fill: bool = False) -> Path:
    """Render a sleek 1080x1920 transparent overlay with a crisp pill positioned at y=204."""
    w, h = 1080, 1920
    accent = _GENRE_ACCENTS.get(genre, _GENRE_ACCENTS["comedy"])
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    clean = re.sub(r"[^\x20-\x7E]", "", str(label or "")).strip().upper()
    if not clean:
        clean = "WAIT FOR THE ENDING"

    fnt = _load_bold_font(26)
    for sz in (28, 24, 21):
        cand = _load_bold_font(sz)
        bb = draw.textbbox((0, 0), clean, font=cand)
        if (bb[2] - bb[0]) <= 860:
            fnt = cand
            break
    bb = draw.textbbox((0, 0), clean, font=fnt)
    pw = (bb[2] - bb[0]) + 56
    ph = 52
    px0 = (w - pw) // 2
    py0 = 204
    if accent_fill:
        draw.rounded_rectangle(
            [px0, py0, px0 + pw, py0 + ph],
            radius=26,
            fill=(*accent, 238),
            outline=(255, 255, 255, 240),
            width=3,
        )
        txt_fill = (10, 12, 18, 255)
    else:
        draw.rounded_rectangle(
            [px0, py0, px0 + pw, py0 + ph],
            radius=26,
            fill=(14, 17, 28, 224),
            outline=(*accent, 240),
            width=3,
        )
        txt_fill = (255, 255, 255, 255)
    tx = (w - (bb[2] - bb[0])) // 2 - bb[0]
    ty = py0 + (ph - (bb[3] - bb[1])) // 2 - bb[1]
    draw.text((tx, ty), clean, font=fnt, fill=txt_fill)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png, format="PNG")
    return out_png


def _render_mid_comment_badge_png(prompt_text: str, genre: str, out_png: Path) -> Path:
    """Render a subtle mid-video dark-glass comment-trigger badge positioned cleanly at y=204."""
    clean = re.sub(r"[^\x20-\x7E]", "", str(prompt_text or "")).strip().upper()
    if not clean:
        clean = "WOULD YOU SURVIVE THIS?"
    label = f"COMMENT: {clean}" if not clean.startswith("COMMENT") else clean
    return _render_top_pill_png(label, genre, out_png, accent_fill=False)


def enhance_reel_for_virality(
    input_mp4: Path,
    out_mp4: Path,
    work_dir: Path,
    *,
    part: int,
    total_parts: int,
    genre: str,
    viral_pkg: ViralPackage,
    config: dict[str, Any],
    append_spoken_outro: bool = True,
    voice_name: str | None = None,
    opening_pill_label: str | None = None,
    mid_badge_label: str | None = None,
    mid_badge_start_sec: float | None = None,
    end_cta_label: str | None = None,
    mock_tts: bool = False,
) -> Path:
    """Upgrade a 1080x1920 30fps Reel with truthful beat-synced comment badge & optional Kiko Follow-CTA Outro.

    NEVER injects misleading hardcoded 'WAIT FOR THE ENDING' / 'WAIT FOR THE TWIST' pills!
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    main_dur = max(1.0, ffutil.duration(input_mp4))
    enc_flags = video_composer.select_h264_encoder(config, intermediate=False)

    outro_mp4: Path | None = None
    outro_dur = 0.0
    if append_spoken_outro:
        locked_voice = voice_name or str(config.get("tts", {}).get("voice") or chapter_commentator.VOICE_FALLBACK_CHAIN[0])
        # 1. Synthesize Kiko's spoken "Hit follow for Part N!" outro WAV using the exact same locked voice
        outro_wav, outro_dur = _synth_outro_voice_wav(
            viral_pkg.outro_spoken_cta,
            work_dir / "outro_voice.wav",
            work_dir,
            voice_name=locked_voice,
            mock_tts=mock_tts,
        )
        # 2. Extract final cliffhanger frame of main MP4
        last_frame_png = work_dir / "outro_last_frame.png"
        ffutil.run(
            [
                "ffmpeg", "-y",
                "-sseof", "-0.10",
                "-i", str(input_mp4),
                "-frames:v", "1",
                str(last_frame_png),
            ]
        )
        # 3. Render REAL animated lip-synced Kiko 3.0 (hyped -> smug) with progress bar BEHIND Kiko
        switch_t = round(outro_dur * 0.62, 3)
        outro_timings = [
            {
                "cue_id": 901,
                "start_sec": 0.0,
                "end_sec": switch_t,
                "emotion": "hyped",
                "pause_emotion": "hyped",
                "freeze_frame": True,
                "text": viral_pkg.outro_spoken_cta,
            },
            {
                "cue_id": 902,
                "start_sec": switch_t,
                "end_sec": max(switch_t + 0.3, outro_dur - 0.12),
                "emotion": "smug",
                "pause_emotion": "smug",
                "freeze_frame": True,
                "text": viral_pkg.outro_spoken_cta,
            },
        ]
        outro_host_rgb = host_animator.render_host_booth_video(
            outro_wav,
            outro_timings,
            genre,
            outro_dur,
            work_dir / "outro_host_booth.mp4",
            config,
            booth_height=700,
            show_progress_bar=True,
            progress_start_sec=1.0,
            progress_total_sec=1.0,
        )
        outro_host_alpha = host_animator.host_alpha_path_for(outro_host_rgb)
        outro_card_png = _render_outro_cta_card_png(
            part, total_parts, genre, work_dir / "outro_cta_card.png", protect_kiko_headroom=True
        )
        outro_ass = _write_outro_pop_ass(viral_pkg.outro_spoken_cta, outro_dur, work_dir / "outro_pop.ass")

        # 4. Composite 1080x1920 30fps Kiko Outro Stinger (ease-out zoom freeze + CTA card + 3D pop-out Kiko + captions)
        outro_mp4 = work_dir / "outro_stinger.mp4"
        n_fr = max(30, int(round(outro_dur * 30)))
        denom = max(1, n_fr - 1)
        ass_esc = str(outro_ass).replace("\\", "/").replace(":", "\\:")
        fonts_dir = str(video_composer._FONTS_DIR).replace("\\", "/").replace(":", "\\:")
        ass_flt = f",ass='{ass_esc}':fontsdir='{fonts_dir}'" if outro_ass.exists() and outro_ass.stat().st_size > 10 else ""

        outro_fc = (
            f"[0:v]scale=1080:1920,crop=1080:1220:0:0,scale=1620:1830:flags=lanczos,"
            f"zoompan=z='1+0.08*(2*(on/{denom})-(on/{denom})*(on/{denom}))':"
            f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={n_fr}:s=1080x1220:fps=30,setsar=1[top_zoom];"
            f"color=c=0x0b0b10:s=1080x1920:d={outro_dur:.3f}:r=30[ob];"
            f"[ob][top_zoom]overlay=0:0[os1];"
            f"[os1][1:v]overlay=0:0:eof_action=repeat[os2];"
            f"[2:v]fps=30,scale=1080:810,format=rgba[oh_rgb];"
            f"[3:v]fps=30,scale=1080:810,format=gray,lut=c0='if(lt(val,12),0,if(gt(val,244),255,val))'[oh_a];"
            f"[oh_rgb][oh_a]alphamerge=shortest=1[oh_rgba];"
            f"[os2][oh_rgba]overlay=0:1110:shortest=1{ass_flt}[vout]"
        )
        ffutil.run(
            [
                "ffmpeg", "-y",
                "-i", str(last_frame_png),
                "-i", str(outro_card_png),
                "-i", str(outro_host_rgb),
                "-i", str(outro_host_alpha),
                "-i", str(outro_wav),
                "-filter_complex", outro_fc,
                "-map", "[vout]", "-map", "4:a:0",
                *enc_flags,
                "-pix_fmt", "yuv420p", "-r", "30",
                "-ar", "48000", "-ac", "2", "-c:a", "aac", "-b:a", "192k",
                "-shortest", "-movflags", "+faststart",
                str(outro_mp4),
            ]
        )
        outro_dur = max(1.0, ffutil.duration(outro_mp4))

    # 5. Assemble final Viral-Enhanced MP4: ONLY verified truthful badges synced AFTER the relevant story beat!
    total_dur = main_dur + outro_dur
    clean_open_pill = str(opening_pill_label or "").strip().upper()
    if part < total_parts and ("ENDING" in clean_open_pill or "FINALE" in clean_open_pill):
        clean_open_pill = ""
    show_open_pill = bool(clean_open_pill)
    hook_pill_png: Path | None = (
        _render_top_pill_png(clean_open_pill, genre, work_dir / "opening_hook_pill.png", accent_fill=True)
        if show_open_pill
        else None
    )

    eff_badge_text = (
        str(mid_badge_label).strip()
        if mid_badge_label is not None
        else str(viral_pkg.mid_video_prompt or "").strip()
    )
    if part < total_parts and ("ENDING" in eff_badge_text.upper() or "FINALE" in eff_badge_text.upper()):
        eff_badge_text = ""
    badge_start = (
        round(max(6.0, float(mid_badge_start_sec)), 2)
        if mid_badge_start_sec is not None
        else round(max(12.0, main_dur * 0.56), 2)
    )
    badge_end = round(min(main_dur - 3.5, badge_start + 4.2), 2)
    show_badge = bool(eff_badge_text) and (badge_end > badge_start + 1.0)
    badge_png: Path | None = (
        _render_mid_comment_badge_png(eff_badge_text, genre, work_dir / "mid_comment_badge.png")
        if show_badge
        else None
    )

    hook_end = round(min(2.8, max(1.5, main_dur * 0.20)), 2)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    cmd_final: list[str] = ["ffmpeg", "-y", "-i", str(input_mp4)]
    next_idx = 1
    fc_steps: list[str] = []

    if outro_mp4 is not None and outro_mp4.is_file():
        cmd_final.extend(["-i", str(outro_mp4)])
        outro_idx = next_idx
        next_idx += 1
        fc_steps.extend(
            [
                "[0:v]fps=30,scale=1080:1920,setsar=1,setpts=PTS-STARTPTS[v0]",
                "[0:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,asetpts=PTS-STARTPTS[a0]",
                f"[{outro_idx}:v]fps=30,scale=1080:1920,setsar=1,setpts=PTS-STARTPTS[v1]",
                f"[{outro_idx}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,asetpts=PTS-STARTPTS[a1]",
                "[v0][a0][v1][a1]concat=n=2:v=1:a=1[vcur][acat]",
            ]
        )
        cur_v = "[vcur]"
        map_a = "[acat]"
    else:
        cta_card_png = _render_outro_cta_card_png(
            part,
            total_parts,
            genre,
            work_dir / "end_cta_card.png",
            protect_kiko_headroom=True,
            end_cta_label=end_cta_label,
        )
        cmd_final.extend(["-loop", "1", "-framerate", "30", "-t", f"{main_dur + 1.0:.3f}", "-i", str(cta_card_png)])
        cta_idx = next_idx
        next_idx += 1
        cta_start = round(max(0.0, main_dur - 2.8), 2)
        fc_steps.append(f"[0:v][{cta_idx}:v]overlay=0:0:enable='gte(t,{cta_start:.2f})':shortest=1[vcta]")
        cur_v = "[vcta]"
        map_a = "0:a:0"

    if show_open_pill and hook_pill_png is not None:
        cmd_final.extend(["-loop", "1", "-framerate", "30", "-t", f"{total_dur + 1.0:.3f}", "-i", str(hook_pill_png)])
        p_idx = next_idx
        next_idx += 1
        fc_steps.append(f"{cur_v}[{p_idx}:v]overlay=0:0:enable='between(t,0.15,{hook_end:.2f})':shortest=1[vopen]")
        cur_v = "[vopen]"

    if show_badge and badge_png is not None:
        cmd_final.extend(["-loop", "1", "-framerate", "30", "-t", f"{total_dur + 1.0:.3f}", "-i", str(badge_png)])
        b_idx = next_idx
        next_idx += 1
        fc_steps.append(
            f"{cur_v}[{b_idx}:v]overlay=0:0:enable='between(t,{badge_start:.2f},{badge_end:.2f})':shortest=1[vfinal]"
        )
        cur_v = "[vfinal]"
    else:
        fc_steps.append(f"{cur_v}copy[vfinal]")

    cmd_final.extend(
        [
            "-filter_complex", ";".join(fc_steps),
            "-map", "[vfinal]", "-map", map_a,
            *enc_flags,
            "-pix_fmt", "yuv420p", "-r", "30",
            "-ar", "48000", "-ac", "2", "-c:a", "aac", "-b:a", "128k",
            "-use_editlist", "0", "-shortest", "-movflags", "+faststart",
            str(out_mp4),
        ]
    )

    ffutil.run(cmd_final)
    log.info(
        "Viral Engine 3.0 enhanced %s -> %s (%.1fs -> %.1fs, spoken_outro=%s, open_pill=%s, badge_at=%s).",
        input_mp4.name,
        out_mp4.name,
        main_dur,
        ffutil.duration(out_mp4),
        append_spoken_outro,
        bool(show_open_pill),
        badge_start if show_badge else None,
    )
    return out_mp4
