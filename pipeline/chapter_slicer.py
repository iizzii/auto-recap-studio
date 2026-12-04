"""3-Act Director's Cut scene condenser, speech-safe snapper, storyboard extractor, and chapter assembler."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Literal

import cv2
from PIL import Image, ImageDraw
from pydantic import BaseModel
from scenedetect import ContentDetector, SceneManager, open_video

from pipeline import chapter_commentator, ffutil, srt_parser, transcriber, video_composer
from pipeline.models import ActChapterPlan, ChapterSlice, SceneSegment, ThreeActSeriesPlan

log = logging.getLogger(__name__)

_DIRECTOR_PROMPT = Path(__file__).resolve().parent.parent / "prompts" / "three_act_director.txt"


# Plain-type wire schemas for google-genai==1.14.0 (no Field(gt=...) / exclusiveMinimum)
class _GeminiSceneSegment(BaseModel):
    start_sec: float
    end_sec: float
    why_kept: str


class _GeminiActChapterPlan(BaseModel):
    part_number: int
    total_parts: int
    top_headline: str
    act_goal: str
    segments: list[_GeminiSceneSegment]
    cliffhanger_summary: str


class _GeminiThreeActSeriesPlan(BaseModel):
    base_slug: str
    work_title: str
    genre: Literal["comedy", "horror_comedy", "action_scifi", "emotional_drama"]
    total_parts: int
    parts: list[_GeminiActChapterPlan]


def _detect_scene_cuts(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    cache_path: Path | None = None,
) -> list[float]:
    """Return sorted scene-cut timestamps (seconds) inside [start_sec, end_sec], caching if requested."""
    if cache_path is not None and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, list):
                return [float(t) for t in cached if start_sec < float(t) < end_sec]
        except Exception:
            pass

    cuts: list[float] = []
    try:
        video = open_video(str(video_path))
        sm = SceneManager()
        sm.add_detector(ContentDetector(threshold=27.0))
        sm.detect_scenes(video, show_progress=False)
        for s_time, _ in sm.get_scene_list():
            t = round(float(s_time.get_seconds()), 3)
            if t > 0.0:
                cuts.append(t)
    except Exception as exc:
        log.warning("Scene detection failed (%s); continuing without scene cuts.", exc)

    cuts = sorted(set(cuts))
    if cache_path is not None and cuts:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cuts, indent=2) + "\n", encoding="utf-8")
    return [t for t in cuts if start_sec < t < end_sec]


def _split_whisper_segment_by_word_gaps(
    seg_start: float,
    seg_end: float,
    text: str,
    words_list: list[dict[str, Any]],
    *,
    max_word_gap_sec: float = 2.2,
    max_word_dur_sec: float = 2.0,
) -> list[dict[str, Any]]:
    """Split a Whisper segment at long inter-word silences so VAD never creates 60-100s phantom BUSY_DIALOGUE walls.

    On mostly-musical vintage cartoons, ``faster-whisper(..., vad_filter=True)`` occasionally groups two
    distant vocal blips into one giant segment spanning 60-110s of empty music. Splitting on inter-word
    gaps > *max_word_gap_sec* and clamping stretched single words preserves true spoken dialogue bounds.
    """
    clean_txt = str(text or "").strip()
    if not clean_txt:
        return []
    if words_list:
        norm_words: list[dict[str, Any]] = []
        for w in words_list:
            wt = str(w.get("word", "")).strip()
            if not wt:
                continue
            ws = max(0.0, float(w.get("start", seg_start)))
            we = float(w.get("end", ws))
            if we <= ws:
                we = ws + 0.08
            elif (we - ws) > max_word_dur_sec:
                we = ws + 1.2
            norm_words.append({"word": wt, "start": round(ws, 3), "end": round(we, 3)})
        if not norm_words:
            return []
        norm_words.sort(key=lambda item: item["start"])
        clusters: list[list[dict[str, Any]]] = [[norm_words[0]]]
        for w in norm_words[1:]:
            if (w["start"] - clusters[-1][-1]["end"]) > max_word_gap_sec:
                clusters.append([w])
            else:
                clusters[-1].append(w)
        out: list[dict[str, Any]] = []
        for cl in clusters:
            cl_txt = " ".join(w["word"] for w in cl).strip()
            if not cl_txt:
                continue
            out.append(
                {
                    "start": round(float(cl[0]["start"]), 3),
                    "end": round(max(float(cl[0]["start"]) + 0.08, float(cl[-1]["end"])), 3),
                    "text": cl_txt,
                    "words": cl,
                }
            )
        return out

    # Zero word timestamps: reject obviously hallucinated mega-stretched VAD spans (e.g. 5 words over 90s).
    dur = max(0.0, float(seg_end) - float(seg_start))
    n_words = max(1, len(clean_txt.split()))
    if dur > max(14.0, n_words * 1.8):
        log.warning(
            "Dropping stretched zero-word Whisper segment [%.1f-%.1fs] (%.1fs for %d word(s)): %r",
            seg_start,
            seg_end,
            dur,
            n_words,
            clean_txt[:80],
        )
        return []
    return [
        {
            "start": round(float(seg_start), 3),
            "end": round(float(seg_end), 3),
            "text": clean_txt,
            "words": [],
        }
    ]


def _normalize_cached_dialogue_segments(raw_segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize previously cached dialogue.json segments by splitting wide inter-word VAD gaps."""
    out: list[dict[str, Any]] = []
    for seg in raw_segments:
        if not isinstance(seg, dict):
            continue
        words = seg.get("words") if isinstance(seg.get("words"), list) else []
        if words:
            out.extend(
                _split_whisper_segment_by_word_gaps(
                    float(seg.get("start", 0.0)),
                    float(seg.get("end", 0.0)),
                    str(seg.get("text", "")),
                    words,
                )
            )
        else:
            out.append(seg)
    return out


def extract_film_dialogue(
    source_path: Path,
    work_dir: Path,
    config: dict[str, Any],
    *,
    srt_source: str | None = None,
    mock_whisper: bool = False,
) -> list[dict[str, Any]]:
    """Extract & cache full-film timestamped dialogue (SRT/embedded first, else faster-whisper base.en)."""
    cache_path = work_dir / "dialogue.json"
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and isinstance(cached.get("segments"), list):
                return _normalize_cached_dialogue_segments(cached["segments"])
        except Exception:
            pass

    work_dir.mkdir(parents=True, exist_ok=True)
    segments_out: list[dict[str, Any]] = []

    # 1. Try explicit SRT/VTT source or embedded text subtitle stream
    srt_path: Path | None = None
    if srt_source:
        local = Path(srt_source)
        if local.exists():
            srt_path = local
        else:
            import requests

            resp = requests.get(srt_source, timeout=60)
            resp.raise_for_status()
            srt_path = work_dir / "source_dialogue.srt"
            srt_path.write_bytes(resp.content)
    else:
        lang = str(config.get("source", {}).get("subtitle_language", "en"))
        srt_path = transcriber._extract_embedded_subtitles(source_path, work_dir, lang)

    if srt_path is not None and srt_path.exists():
        for seg in srt_parser.parse_srt(srt_path):
            segments_out.append(
                {
                    "start": round(float(seg["start"]), 3),
                    "end": round(float(seg["end"]), 3),
                    "text": str(seg["text"]).strip(),
                    "words": [],
                }
            )
    elif not mock_whisper and ffutil.has_audio(source_path):
        # 2. Run faster-whisper base.en once on full film audio with VAD + word timestamps
        from faster_whisper import WhisperModel

        wav_16k = work_dir / "full_film_16k.wav"
        ffutil.run(
            [
                "ffmpeg", "-y", "-i", str(source_path),
                "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                str(wav_16k),
            ]
        )
        threads = int(config.get("runtime", {}).get("threads", 2))
        model_name = str(config.get("source", {}).get("whisper_model_fallback", "base.en"))
        log.info("Running faster-whisper (%s, VAD+word_timestamps) on %s", model_name, source_path.name)
        model = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=threads)
        raw_segs, _ = model.transcribe(str(wav_16k), vad_filter=True, word_timestamps=True)
        for seg in raw_segs:
            txt = seg.text.strip()
            if not txt:
                continue
            words_list = []
            for w in getattr(seg, "words", []) or []:
                wtxt = w.word.strip()
                if wtxt:
                    words_list.append(
                        {
                            "word": wtxt,
                            "start": round(float(w.start), 3),
                            "end": round(float(w.end), 3),
                        }
                    )
            segments_out.extend(
                _split_whisper_segment_by_word_gaps(
                    float(seg.start),
                    float(seg.end),
                    txt,
                    words_list,
                )
            )
        wav_16k.unlink(missing_ok=True)

    cache_path.write_text(
        json.dumps({"segments": segments_out}, indent=2) + "\n",
        encoding="utf-8",
    )
    return segments_out


def plan_chapters(
    video_path: Path,
    allowed_start: float,
    allowed_end: float,
    total_parts: int,
    config: dict[str, Any],
    ci_synthetic: bool = False,
) -> list[ChapterSlice]:
    """Legacy sequential scene-snapped slicer retained for unit-test compatibility."""
    cc_cfg = config.get("chapter_commentary", {})
    target_sec = float(cc_cfg.get("target_chapter_sec", 98.0))
    usable_dur = max(5.0, allowed_end - allowed_start)

    if total_parts <= 0:
        total_parts = 1 if usable_dur <= 135.0 else max(1, round(usable_dur / target_sec))

    if total_parts == 1:
        return [
            ChapterSlice(
                part_number=1,
                total_parts=1,
                start_sec=round(allowed_start, 2),
                end_sec=round(allowed_end, 2),
                duration_sec=round(usable_dur, 2),
            )
        ]

    cuts = [] if ci_synthetic else _detect_scene_cuts(video_path, allowed_start, allowed_end)
    boundaries: list[float] = [allowed_start]

    for k in range(1, total_parts):
        t_ideal = allowed_start + k * (usable_dur / total_parts)
        nearby = [c for c in cuts if abs(c - t_ideal) <= 12.0 and c > boundaries[-1] + 10.0]
        snapped = min(nearby, key=lambda c: abs(c - t_ideal)) if nearby else t_ideal
        boundaries.append(round(snapped, 2))
    boundaries.append(round(allowed_end, 2))

    slices: list[ChapterSlice] = []
    for k in range(total_parts):
        s_t = boundaries[k]
        e_t = boundaries[k + 1]
        slices.append(
            ChapterSlice(
                part_number=k + 1,
                total_parts=total_parts,
                start_sec=s_t,
                end_sec=e_t,
                duration_sec=round(max(1.0, e_t - s_t), 2),
            )
        )
    return slices


def extract_labeled_contact_sheet(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    interval_sec: float,
    out_path: Path,
) -> Path:
    """Extract 1 frame every interval_sec with MM:SS pills into a single 4-column JPEG grid."""
    pages = extract_storyboard_pages(
        video_path,
        start_sec,
        end_sec,
        interval_sec,
        out_path.parent,
        prefix=out_path.stem,
        max_pages=1,
        max_tiles_per_page=120,
        relative_labels=True,
        single_out_path=out_path,
    )
    return pages[0]


def extract_storyboard_pages(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    interval_sec: float,
    out_dir: Path,
    *,
    prefix: str = "storyboard",
    max_pages: int = 3,
    max_tiles_per_page: int = 48,
    relative_labels: bool = False,
    single_out_path: Path | None = None,
) -> list[Path]:
    """Extract timestamped 320x180 storyboard grids split cleanly into <= max_pages JPEGs."""
    cols = 4
    tile_w, tile_h = 320, 180
    span = max(1.0, end_sec - start_sec)
    max_total = max(1, max_pages * max_tiles_per_page)
    step = max(1.0, float(interval_sec))
    if span / step > max_total:
        step = span / max_total

    timestamps: list[float] = []
    t = start_sec
    while t < end_sec - 0.05 and len(timestamps) < max_total:
        timestamps.append(round(t, 2))
        t += step
    if not timestamps:
        timestamps = [round(start_sec, 2)]

    out_dir.mkdir(parents=True, exist_ok=True)
    pages_out: list[Path] = []
    cap = cv2.VideoCapture(str(video_path))
    try:
        for page_idx, offset in enumerate(range(0, len(timestamps), max_tiles_per_page), start=1):
            batch = timestamps[offset : offset + max_tiles_per_page]
            rows = max(1, (len(batch) + cols - 1) // cols)
            canvas = Image.new("RGB", (cols * tile_w, rows * tile_h), (12, 12, 12))
            draw = ImageDraw.Draw(canvas)

            for idx, ts in enumerate(batch):
                cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
                ret, frame = cap.read()
                r, c = divmod(idx, cols)
                x0, y0 = c * tile_w, r * tile_h
                if ret and frame is not None:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    tile = Image.fromarray(rgb).resize((tile_w, tile_h), Image.Resampling.LANCZOS)
                    canvas.paste(tile, (x0, y0))
                display_s = max(0, round(ts - start_sec)) if relative_labels else max(0, round(ts))
                lbl = f"{display_s // 60:02d}:{display_s % 60:02d}"
                draw.rectangle([x0 + 4, y0 + 4, x0 + 66, y0 + 24], fill=(0, 0, 0))
                draw.text((x0 + 9, y0 + 6), lbl, fill=(255, 224, 60))

            out_path = single_out_path if (single_out_path is not None and page_idx == 1) else (
                out_dir / f"{prefix}_page{page_idx}.jpg"
            )
            canvas.save(out_path, format="JPEG", quality=86)
            pages_out.append(out_path)
    finally:
        cap.release()

    return pages_out


def extract_chapter_contact_sheets(
    chapter_video: Path,
    duration_sec: float,
    interval_sec: float,
    out_dir: Path,
    *,
    prefix: str = "chapter_sheet",
) -> list[Path]:
    """Extract crisp 2.0s labeled contact sheets of an assembled chapter (up to 2 pages if >30 tiles)."""
    return extract_storyboard_pages(
        chapter_video,
        0.0,
        duration_sec,
        interval_sec,
        out_dir,
        prefix=prefix,
        max_pages=2,
        max_tiles_per_page=30,
        relative_labels=True,
    )


def _resolve_timecode_font() -> str | None:
    """Locate a crisp bold TTF font for burned-in Gemini proxy MM:SS timecodes."""
    candidates = [
        Path(__file__).resolve().parent.parent / "assets" / "fonts" / "Montserrat-ExtraBold.ttf",
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    return None


def build_gemini_proxy_vf(
    height: int = 480,
    fps: int = 5,
    *,
    burn_timecode: bool = True,
    fontfile: str | None = None,
    use_hms_fallback: bool = False,
) -> str:
    """Build the FFmpeg video filter for Gemini proxies with an optional burned-in MM:SS timecode badge."""
    base = f"scale=-2:{height},fps={fps}"
    if not burn_timecode:
        return base
    font = fontfile if fontfile is not None else _resolve_timecode_font()
    font_opt = ""
    if font:
        esc_font = str(font).replace("\\", "/").replace(":", "\\:")
        font_opt = f"fontfile='{esc_font}':"
    tc_expr = (
        "%{pts\\:hms}"
        if use_hms_fallback
        else "%{pts\\:gmtime\\:0\\:%M\\:%S} (%{eif\\:floor(t)\\:d}.%{eif\\:mod(floor(t*10),10)\\:d}s)"
    )
    font_sz = max(20, min(32, round(height * 0.058)))
    draw = (
        f"drawtext={font_opt}text='{tc_expr}':"
        f"x=w-tw-12:y=h-th-10:fontsize={font_sz}:"
        "fontcolor=white:box=1:boxcolor=black@0.75:boxborderw=6"
    )
    return f"{base},{draw}"


def build_gemini_video_proxy(
    src_mp4: Path,
    out_mp4: Path,
    *,
    height: int = 480,
    fps: int = 5,
    audio_bitrate: str = "64k",
    burn_timecode: bool = True,
) -> Path:
    """Encode a compact H.264 + mono AAC MP4 proxy with burned-in MM:SS timecode for Gemini Files API."""
    if out_mp4.exists() and out_mp4.stat().st_size > 50_000:
        log.info("Reusing cached Gemini video proxy %s (%.2f MB)", out_mp4.name, out_mp4.stat().st_size / (1024 * 1024))
        return out_mp4
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    has_audio = ffutil.has_audio(src_mp4)

    vf_attempts: list[str] = (
        [
            build_gemini_proxy_vf(height, fps, burn_timecode=True, use_hms_fallback=False),
            build_gemini_proxy_vf(height, fps, burn_timecode=True, use_hms_fallback=True),
            build_gemini_proxy_vf(height, fps, burn_timecode=False),
        ]
        if burn_timecode
        else [build_gemini_proxy_vf(height, fps, burn_timecode=False)]
    )

    last_exc: Exception | None = None
    for idx, vf_str in enumerate(vf_attempts):
        cmd = [
            "ffmpeg", "-y",
            "-i", str(src_mp4),
            "-vf", vf_str,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-pix_fmt", "yuv420p",
        ]
        if has_audio:
            cmd.extend(["-c:a", "aac", "-ac", "1", "-ar", "24000", "-b:a", audio_bitrate])
        else:
            cmd.append("-an")
        cmd.extend(["-movflags", "+faststart", str(out_mp4)])
        try:
            ffutil.run(cmd)
            break
        except Exception as exc:
            last_exc = exc
            if idx + 1 < len(vf_attempts):
                log.warning("Gemini proxy drawtext attempt %d failed (%s); falling back.", idx + 1, exc)
    else:
        raise RuntimeError(f"Failed to build Gemini video proxy {out_mp4.name}: {last_exc}")

    log.info(
        "Built Gemini video proxy %s (%dp @ %dfps, timecode=%s, %.2f MB)",
        out_mp4.name,
        height,
        fps,
        burn_timecode,
        out_mp4.stat().st_size / (1024 * 1024),
    )
    return out_mp4


def _speech_intervals(dialogue_segments: list[dict[str, Any]]) -> list[tuple[float, float]]:
    """Return sorted spoken word intervals (word-level when available, else segment-level)."""
    intervals: list[tuple[float, float]] = []
    for seg in dialogue_segments:
        words = seg.get("words") or []
        if words:
            for w in words:
                ws, we = float(w["start"]), float(w["end"])
                if we > ws:
                    intervals.append((ws, we))
        else:
            ss, se = float(seg["start"]), float(seg["end"])
            if se > ss:
                intervals.append((ss, se))
    intervals.sort()
    return intervals


def _merge_speech_phrases(
    word_intervals: list[tuple[float, float]],
    min_silent_gap: float = 0.28,
) -> list[tuple[float, float]]:
    """Merge consecutive spoken words separated by < min_silent_gap into unbreakable speech phrases."""
    if not word_intervals:
        return []
    phrases: list[tuple[float, float]] = [word_intervals[0]]
    for ws, we in word_intervals[1:]:
        ps, pe = phrases[-1]
        if ws - pe < min_silent_gap:
            phrases[-1] = (ps, max(pe, we))
        else:
            phrases.append((ws, we))
    return phrases


def _snap_to_silent_gap(
    ts: float,
    word_intervals: list[tuple[float, float]],
    *,
    prefer_earlier: bool,
    lo: float,
    hi: float,
    word_pad: float = 0.18,
    min_silent_gap: float = 0.28,
    max_expand: float = 4.5,
) -> float:
    """If ts falls inside [w.start - 0.18, w.end + 0.18] of any word, expand to nearest >=0.28s silent gap."""
    if not word_intervals:
        return round(ts, 3)

    # First check direct word/pad collision
    hits_word = any((ws - word_pad) < ts < (we + word_pad) for ws, we in word_intervals)
    if not hits_word:
        return round(ts, 3)

    phrases = _merge_speech_phrases(word_intervals, min_silent_gap=min_silent_gap)
    for ps, pe in phrases:
        if (ps - word_pad) < ts < (pe + word_pad):
            # Place boundary cleanly inside the >=0.28s silent gap on either side of the phrase
            cand_early = max(lo, ps - min(word_pad, min_silent_gap * 0.5))
            cand_late = min(hi, pe + min(word_pad, min_silent_gap * 0.5))
            early_ok = cand_early >= lo and not any((ws - 0.04) < cand_early < (we + 0.04) for ws, we in word_intervals)
            late_ok = cand_late <= hi and not any((ws - 0.04) < cand_late < (we + 0.04) for ws, we in word_intervals)
            d_early = abs(ts - cand_early)
            d_late = abs(cand_late - ts)

            if prefer_earlier:
                if early_ok and d_early <= max_expand:
                    return round(cand_early, 3)
                if late_ok and d_late <= max_expand:
                    return round(cand_late, 3)
            else:
                if late_ok and d_late <= max_expand:
                    return round(cand_late, 3)
                if early_ok and d_early <= max_expand:
                    return round(cand_early, 3)

            if early_ok and late_ok:
                return round(cand_early if d_early <= d_late else cand_late, 3)
            if early_ok:
                return round(cand_early, 3)
            if late_ok:
                return round(cand_late, 3)
            break
    return round(ts, 3)


def snap_scene_segments(
    segments: list[SceneSegment],
    scene_cuts: list[float],
    dialogue_segments: list[dict[str, Any]],
    allowed_start: float,
    allowed_end: float,
    *,
    cut_snap_sec: float = 2.5,
    word_pad_sec: float = 0.18,
    min_silent_gap_sec: float = 0.28,
    min_seg_sec: float = 6.0,
) -> list[SceneSegment]:
    """Snap segment boundaries to nearest scene cut (±2.5s) and word-level >=0.28s silent gaps."""
    speech = _speech_intervals(dialogue_segments)
    sorted_segs = sorted(segments, key=lambda s: s.start_sec)
    snapped: list[SceneSegment] = []
    prev_end = allowed_start

    for idx, seg in enumerate(sorted_segs):
        s_t = max(prev_end, min(allowed_end - min_seg_sec, seg.start_sec))
        next_start = sorted_segs[idx + 1].start_sec if idx + 1 < len(sorted_segs) else allowed_end
        e_t = min(allowed_end, max(s_t + min_seg_sec, seg.end_sec))

        # 1. Snap to nearest scene cut within ±cut_snap_sec (prefer cuts that are NOT mid-word)
        if scene_cuts:
            near_s = [c for c in scene_cuts if abs(c - s_t) <= cut_snap_sec and prev_end <= c <= e_t - min_seg_sec]
            if near_s:
                clean_s = [c for c in near_s if not any((ws - word_pad_sec) < c < (we + word_pad_sec) for ws, we in speech)]
                s_t = min(clean_s or near_s, key=lambda c: abs(c - s_t))
            near_e = [
                c
                for c in scene_cuts
                if abs(c - e_t) <= cut_snap_sec and s_t + min_seg_sec <= c <= min(allowed_end, next_start)
            ]
            if near_e:
                clean_e = [c for c in near_e if not any((ws - word_pad_sec) < c < (we + word_pad_sec) for ws, we in speech)]
                e_t = min(clean_e or near_e, key=lambda c: abs(c - e_t))

        # 2. Word-level speech-safe silent-gap snap (NEVER slice mid-word or mid-sentence!)
        s_t = _snap_to_silent_gap(
            s_t,
            speech,
            prefer_earlier=True,
            lo=prev_end,
            hi=e_t - min_seg_sec,
            word_pad=word_pad_sec,
            min_silent_gap=min_silent_gap_sec,
        )
        e_t = _snap_to_silent_gap(
            e_t,
            speech,
            prefer_earlier=False,
            lo=s_t + min_seg_sec,
            hi=min(allowed_end, next_start),
            word_pad=word_pad_sec,
            min_silent_gap=min_silent_gap_sec,
        )

        if e_t <= s_t + 1.0:
            e_t = min(allowed_end, s_t + min_seg_sec)
        if e_t <= s_t:
            continue

        snapped.append(
            SceneSegment(
                start_sec=round(s_t, 2),
                end_sec=round(e_t, 2),
                why_kept=seg.why_kept,
            )
        )
        prev_end = round(e_t, 2)

    return snapped


def _sanitize_headline(raw: str, part_number: int) -> str:
    clean = " ".join(str(raw or "").strip().upper().split())
    low = clean.lower()
    for cliche in chapter_commentator.BANNED_COMMENTARY_CLICHES:
        if cliche in low:
            clean = ""
            break
    words = clean.split()
    if len(words) < 3:
        defaults = {
            1: "THEY WOKE UP THE FOREST",
            2: "THE TRAP JUST SNAPPED SHUT",
            3: "CAN ANYONE SURVIVE THIS NIGHT?",
        }
        return defaults.get(part_number, f"ACT {part_number} CHANGES EVERYTHING")
    if len(words) > 6:
        clean = " ".join(words[:6])
    return clean


def required_final_end_sec(allowed_start: float, allowed_end: float) -> float:
    """Return the minimum timestamp that the final part's last segment must reach (final 8% of usable film)."""
    usable_dur = max(1.0, allowed_end - allowed_start)
    margin = max(25.0, 0.08 * usable_dur) if usable_dur >= 60.0 else (0.08 * usable_dur)
    return round(max(allowed_start + 1.0, allowed_end - margin), 2)


def compute_ending_coverage_pct(
    parts: list[ActChapterPlan],
    allowed_start: float,
    allowed_end: float,
) -> float:
    """Compute how far into the usable film [allowed_start, allowed_end] the final part reaches (0..100%)."""
    if not parts or not parts[-1].segments:
        return 0.0
    usable_dur = max(1.0, allowed_end - allowed_start)
    last_end = max(s.end_sec for s in parts[-1].segments)
    pct = ((last_end - allowed_start) / usable_dur) * 100.0
    return round(max(0.0, min(100.0, pct)), 2)


def sanitize_three_act_plan(
    plan: ThreeActSeriesPlan,
    allowed_start: float,
    allowed_end: float,
    total_parts: int,
    scene_cuts: list[float],
    dialogue_segments: list[dict[str, Any]],
) -> ThreeActSeriesPlan:
    """Validate, enforce strict cross-part chronology, final-8% ending coverage, and snap all scene boundaries."""
    parts = sorted(plan.parts, key=lambda p: p.part_number)[:total_parts]
    span = max(30.0, allowed_end - allowed_start)
    cursor = allowed_start
    clean_parts: list[ActChapterPlan] = []

    for idx in range(total_parts):
        p_num = idx + 1
        part_floor = cursor
        # Reserve reasonable room for remaining parts
        remaining_after = total_parts - p_num
        part_ceiling = allowed_end - remaining_after * min(45.0, span / (total_parts * 2.0))

        orig = parts[idx] if idx < len(parts) else None
        raw_segs = orig.segments if orig and orig.segments else []

        # Filter/repair segments strictly inside [part_floor, allowed_end]
        valid_segs: list[SceneSegment] = []
        seg_cursor = part_floor
        for seg in sorted(raw_segs, key=lambda s: s.start_sec):
            s_t = max(seg_cursor, seg.start_sec)
            e_t = min(allowed_end, seg.end_sec)
            if e_t - s_t >= 6.0 and s_t < part_ceiling:
                valid_segs.append(SceneSegment(start_sec=round(s_t, 2), end_sec=round(e_t, 2), why_kept=seg.why_kept))
                seg_cursor = e_t

        if not valid_segs:
            # Deterministic chronological fallback for a malformed single act
            act_span = (allowed_end - allowed_start) / total_parts
            act_s = max(part_floor, allowed_start + idx * act_span)
            act_e = min(allowed_end, allowed_start + (idx + 1) * act_span)
            target_total = min(84.0, max(20.0, act_e - act_s))
            n_blocks = 3 if target_total >= 36.0 else 1
            block_dur = target_total / n_blocks
            stride = (act_e - act_s) / n_blocks
            for b in range(n_blocks):
                bs = round(act_s + b * stride, 2)
                be = round(min(act_e, bs + block_dur), 2)
                if be > bs + 2.0:
                    valid_segs.append(SceneSegment(start_sec=bs, end_sec=be, why_kept=f"Act {p_num} key beat {b + 1}"))

        snapped = snap_scene_segments(
            valid_segs,
            scene_cuts,
            dialogue_segments,
            part_floor,
            allowed_end,
            min_seg_sec=min(6.0, max(2.0, (allowed_end - part_floor) / 4.0)),
        )
        if not snapped:
            snapped = valid_segs

        # Healthy Act Duration Lower Floor: on full-length films (>=240s), prevent cramped <76s dialogue-only acts
        if span >= 240.0 and snapped:
            cur_act_dur = sum(s.end_sec - s.start_sec for s in snapped)
            if cur_act_dur < 76.0:
                deficit = min(40.0, 82.0 - cur_act_dur)
                max_ext_end = min(allowed_end, part_ceiling)
                room_after = max(0.0, max_ext_end - snapped[-1].end_sec)
                if room_after >= 4.0:
                    new_end = round(min(max_ext_end, snapped[-1].end_sec + min(deficit, room_after)), 2)
                    ext_snapped = snap_scene_segments(
                        [SceneSegment(start_sec=snapped[-1].start_sec, end_sec=new_end, why_kept=snapped[-1].why_kept)],
                        scene_cuts,
                        dialogue_segments,
                        snapped[-2].end_sec if len(snapped) >= 2 else part_floor,
                        max_ext_end,
                        min_seg_sec=min(6.0, max(2.0, new_end - snapped[-1].start_sec)),
                    )
                    if ext_snapped:
                        snapped[-1] = ext_snapped[-1]
                # If still short (e.g. Part 3 already anchored near allowed_end), extend first segment backward!
                cur_after_fwd = sum(s.end_sec - s.start_sec for s in snapped)
                if cur_after_fwd < 76.0:
                    rem_def = 82.0 - cur_after_fwd
                    room_before = max(0.0, snapped[0].start_sec - part_floor)
                    if room_before >= 4.0:
                        new_start = round(max(part_floor, snapped[0].start_sec - min(rem_def, room_before)), 2)
                        ext_back = snap_scene_segments(
                            [SceneSegment(start_sec=new_start, end_sec=snapped[0].end_sec, why_kept=snapped[0].why_kept)],
                            scene_cuts,
                            dialogue_segments,
                            part_floor,
                            snapped[1].start_sec if len(snapped) >= 2 else allowed_end,
                            min_seg_sec=min(6.0, max(2.0, snapped[0].end_sec - new_start)),
                        )
                        if ext_back:
                            snapped[0] = ext_back[0]
                new_act_dur = sum(s.end_sec - s.start_sec for s in snapped)
                if new_act_dur > cur_act_dur + 0.5:
                    log.info(
                        "Extended short Part %d/%d from %.1fs to %.1fs for healthy pacing & OPEN_GAPs.",
                        p_num,
                        total_parts,
                        cur_act_dur,
                        new_act_dur,
                    )

        # Mandatory Final-Part Ending Coverage Guard: MUST reach within final 8% of allowed_end!
        if p_num == total_parts and snapped:
            min_final_end = required_final_end_sec(allowed_start, allowed_end)
            last_end = snapped[-1].end_sec
            if last_end < min_final_end:
                log.warning(
                    "Part %d/%d ended early at %.1fs (< required %.1fs for final 8%% of allowed_end=%.1fs); "
                    "appending speech-safe final ending/epilogue block.",
                    p_num,
                    total_parts,
                    last_end,
                    min_final_end,
                    allowed_end,
                )
                tail_start = round(max(last_end + 0.5, allowed_end - min(18.0, max(8.0, (allowed_end - last_end) * 0.45))), 2)
                tail_end = round(allowed_end, 2)
                if tail_end - tail_start < 4.0:
                    snapped[-1] = SceneSegment(
                        start_sec=snapped[-1].start_sec,
                        end_sec=tail_end,
                        why_kept=snapped[-1].why_kept + " (extended to complete final ending)",
                    )
                else:
                    tail_seg = SceneSegment(
                        start_sec=tail_start,
                        end_sec=tail_end,
                        why_kept="Final climax/epilogue ending resolution (auto-covered to reach end of story)",
                    )
                    snapped_tail = snap_scene_segments(
                        [tail_seg],
                        scene_cuts,
                        dialogue_segments,
                        last_end,
                        allowed_end,
                        min_seg_sec=min(6.0, max(2.0, tail_end - tail_start)),
                    )
                    if snapped_tail:
                        if snapped_tail[-1].end_sec < min_final_end:
                            snapped_tail[-1] = SceneSegment(
                                start_sec=snapped_tail[-1].start_sec,
                                end_sec=tail_end,
                                why_kept=snapped_tail[-1].why_kept,
                            )
                        snapped.extend(snapped_tail)
                    else:
                        snapped.append(tail_seg)

        # Universal Act Upper Cap (<= 94.0s raw -> <= ~112s with freezes, ALWAYS <= 140s Shorts QA limit!)
        if snapped:
            orig_total_dur = sum(s.end_sec - s.start_sec for s in snapped)
            if orig_total_dur > 94.0:
                target_cap = 90.0
                for _ in range(12):
                    cur_tot = sum(s.end_sec - s.start_sec for s in snapped)
                    if cur_tot <= 94.0:
                        break
                    excess = cur_tot - target_cap
                    # For final part, preserve final segment's end_sec (>= min_final_end); trim earlier segments first
                    cand_indices = (
                        list(range(len(snapped) - 1))
                        if (p_num == total_parts and len(snapped) >= 2)
                        else list(range(len(snapped)))
                    )
                    trimmable = [k for k in cand_indices if (snapped[k].end_sec - snapped[k].start_sec) > 12.0]
                    if trimmable:
                        longest_i = max(trimmable, key=lambda k: snapped[k].end_sec - snapped[k].start_sec)
                        seg_len = snapped[longest_i].end_sec - snapped[longest_i].start_sec
                        trim = min(excess, max(0.0, seg_len - 12.0))
                        if trim < 0.5:
                            break
                        if p_num == total_parts and longest_i == len(snapped) - 1:
                            new_s = round(snapped[longest_i].start_sec + trim, 2)
                            snapped[longest_i] = SceneSegment(
                                start_sec=new_s,
                                end_sec=snapped[longest_i].end_sec,
                                why_kept=snapped[longest_i].why_kept,
                            )
                        else:
                            new_e = round(snapped[longest_i].end_sec - trim, 2)
                            snapped[longest_i] = SceneSegment(
                                start_sec=snapped[longest_i].start_sec,
                                end_sec=new_e,
                                why_kept=snapped[longest_i].why_kept,
                            )
                    elif p_num == total_parts and len(snapped) == 1 and (snapped[0].end_sec - snapped[0].start_sec) > 94.0:
                        snapped[0] = SceneSegment(
                            start_sec=round(snapped[0].end_sec - target_cap, 2),
                            end_sec=snapped[0].end_sec,
                            why_kept=snapped[0].why_kept,
                        )
                        break
                    elif len(snapped) > 2:
                        # Drop shortest non-final segment if all segments are already <= 12s
                        drop_i = min(range(len(snapped) - 1), key=lambda k: snapped[k].end_sec - snapped[k].start_sec)
                        snapped.pop(drop_i)
                    else:
                        break

                # Re-snap trimmed boundaries speech-safely while preserving Part 3's ending anchor
                saved_final_end = snapped[-1].end_sec if p_num == total_parts else None
                resnapped = snap_scene_segments(
                    snapped,
                    scene_cuts,
                    dialogue_segments,
                    part_floor,
                    allowed_end,
                    min_seg_sec=6.0,
                )
                if resnapped:
                    if saved_final_end is not None and resnapped[-1].end_sec < required_final_end_sec(allowed_start, allowed_end):
                        resnapped[-1] = SceneSegment(
                            start_sec=resnapped[-1].start_sec,
                            end_sec=saved_final_end,
                            why_kept=resnapped[-1].why_kept,
                        )
                    snapped = resnapped
                log.info(
                    "Trimmed oversized Part %d/%d from %.1fs to %.1fs (<= 94s raw cap for Shorts QA compliance).",
                    p_num,
                    total_parts,
                    orig_total_dur,
                    sum(s.end_sec - s.start_sec for s in snapped),
                )

        cursor = snapped[-1].end_sec
        clean_parts.append(
            ActChapterPlan(
                part_number=p_num,
                total_parts=total_parts,
                top_headline=_sanitize_headline(orig.top_headline if orig else "", p_num),
                act_goal=(orig.act_goal if orig and orig.act_goal else f"Act {p_num} story progression"),
                segments=snapped,
                cliffhanger_summary=(orig.cliffhanger_summary if orig else ""),
            )
        )

    return ThreeActSeriesPlan(
        base_slug=plan.base_slug,
        work_title=plan.work_title,
        genre=plan.genre,
        total_parts=total_parts,
        parts=clean_parts,
    )


def _format_dialogue_for_director(
    dialogue_segments: list[dict[str, Any]],
    allowed_start: float,
    allowed_end: float,
) -> str:
    lines: list[str] = []
    for seg in dialogue_segments:
        s_t = float(seg["start"])
        e_t = float(seg["end"])
        if e_t < allowed_start or s_t > allowed_end:
            continue
        sm, ss = divmod(int(s_t), 60)
        em, es = divmod(int(e_t), 60)
        lines.append(f"[{sm:02d}:{ss:02d}-{em:02d}:{es:02d}] ({s_t:.1f}s-{e_t:.1f}s): {seg['text']}")
    return "\n".join(lines) if lines else "(Minimal spoken dialogue; rely primarily on the timestamped visual storyboard pages.)"


def _mock_three_act_plan(
    allowed_start: float,
    allowed_end: float,
    total_parts: int,
    base_slug: str,
    work_title: str,
) -> ThreeActSeriesPlan:
    span = max(15.0, allowed_end - allowed_start)
    act_span = span / max(1, total_parts)
    headlines = [
        "THESE TEENS WOKE UP THE FOREST",
        "THE CUTE MUSHROOMS JUST SNAPPED",
        "CAN ANYONE SURVIVE THIS NIGHT?",
    ]
    parts: list[ActChapterPlan] = []
    for k in range(total_parts):
        a_s = allowed_start + k * act_span
        a_e = min(allowed_end, allowed_start + (k + 1) * act_span)
        n_blocks = 3 if (a_e - a_s) >= 45.0 else 1
        target_dur = min(82.0, a_e - a_s)
        seg_dur = target_dur / n_blocks
        stride = (a_e - a_s) / n_blocks
        segs = [
            SceneSegment(
                start_sec=round(a_s + b * stride, 2),
                end_sec=round(min(a_e, a_s + b * stride + seg_dur), 2),
                why_kept=f"Act {k + 1} scene block {b + 1}",
            )
            for b in range(n_blocks)
        ]
        # Ensure final mock segment reaches allowed_end cleanly
        if k == total_parts - 1 and segs:
            segs[-1] = SceneSegment(
                start_sec=round(max(segs[-1].start_sec, allowed_end - seg_dur), 2),
                end_sec=round(allowed_end, 2),
                why_kept=segs[-1].why_kept,
            )
        parts.append(
            ActChapterPlan(
                part_number=k + 1,
                total_parts=total_parts,
                top_headline=headlines[k % len(headlines)],
                act_goal=f"Act {k + 1} narrative arc for {work_title}",
                segments=segs,
                cliffhanger_summary=f"Act {k + 1} ends right on the turning point." if k + 1 < total_parts else "Final twist payoff.",
            )
        )
    return ThreeActSeriesPlan(
        base_slug=base_slug,
        work_title=work_title,
        genre="horror_comedy",
        total_parts=total_parts,
        parts=parts,
    )


def plan_three_act_series(
    source_path: Path,
    allowed_start: float,
    allowed_end: float,
    total_parts: int,
    base_slug: str,
    work_title: str,
    project_dir: Path,
    work_dir: Path,
    config: dict[str, Any],
    *,
    dialogue_segments: list[dict[str, Any]] | None = None,
    mock_llm: bool = False,
    force: bool = False,
) -> ThreeActSeriesPlan:
    """Create or load the 3-Act Director's Cut plan with scene-cut, speech-safe, and final-8% ending guarantees."""
    plan_path = project_dir / "three_act_plan.json"
    if plan_path.exists() and not force:
        try:
            loaded = ThreeActSeriesPlan(**json.loads(plan_path.read_text(encoding="utf-8")))
            if loaded.total_parts == total_parts and len(loaded.parts) == total_parts:
                log.info("Loaded existing ThreeActSeriesPlan from %s", plan_path)
                return loaded
        except Exception as exc:
            log.warning("Existing %s invalid (%s); regenerating.", plan_path, exc)

    dialogue = dialogue_segments if dialogue_segments is not None else []
    cuts = [] if mock_llm else _detect_scene_cuts(
        source_path, allowed_start, allowed_end, cache_path=work_dir / "scene_cuts.json"
    )

    if mock_llm:
        raw_plan = _mock_three_act_plan(allowed_start, allowed_end, total_parts, base_slug, work_title)
        plan = sanitize_three_act_plan(raw_plan, allowed_start, allowed_end, total_parts, cuts, dialogue)
    else:
        proxy_mp4 = build_gemini_video_proxy(
            source_path,
            work_dir / "gemini_full_film_proxy.mp4",
            height=360,
            fps=2,
            audio_bitrate="48k",
        )
        prompt_tmpl = _DIRECTOR_PROMPT.read_text(encoding="utf-8") if _DIRECTOR_PROMPT.exists() else ""
        prompt_tmpl = prompt_tmpl.replace("{TOTAL_PARTS}", str(total_parts))
        transcript_text = _format_dialogue_for_director(dialogue, allowed_start, allowed_end)
        min_final_end = required_final_end_sec(allowed_start, allowed_end)
        meta = (
            f"WORK_TITLE: {work_title}\n"
            f"BASE_SLUG: {base_slug}\n"
            f"TOTAL_PARTS: {total_parts}\n"
            f"ALLOWED_START_SEC: {allowed_start:.1f}\n"
            f"ALLOWED_END_SEC: {allowed_end:.1f}\n"
            f"REQUIRED_FINAL_PART_END_SEC: >= {min_final_end:.1f} (MUST cover final 8% ending/epilogue!)\n"
            f"USABLE_FILM_DURATION_SEC: {allowed_end - allowed_start:.1f}\n\n"
            f"FULL_FILM_DIALOGUE_TRANSCRIPT:\n{transcript_text[:14000]}"
        )
        feedback = ""
        best_plan: ThreeActSeriesPlan | None = None
        for attempt in range(1, 3):
            data = chapter_commentator.call_gemini_structured(
                f"{prompt_tmpl}\n\n{meta}{feedback}",
                [],
                _GeminiThreeActSeriesPlan,
                config,
                video_path=proxy_mp4,
                label=f"three_act_director_{base_slug}_a{attempt}",
            )
            data["base_slug"] = base_slug
            data["work_title"] = work_title
            data["total_parts"] = total_parts
            # Pre-clean malformed LLM segments (e.g. start_sec > end_sec or > allowed_end) before Pydantic validation
            for p_dict in data.get("parts", []) or []:
                cleaned_segs = []
                for s_dict in p_dict.get("segments", []) or []:
                    ss = float(s_dict.get("start_sec", 0.0))
                    ee = float(s_dict.get("end_sec", 0.0))
                    if ss >= allowed_end:
                        continue
                    ee = min(allowed_end, ee)
                    ss = max(allowed_start, ss)
                    if ee > ss + 1.0:
                        cleaned_segs.append(
                            {"start_sec": round(ss, 2), "end_sec": round(ee, 2), "why_kept": str(s_dict.get("why_kept", ""))}
                        )
                p_dict["segments"] = cleaned_segs

            try:
                raw_plan = ThreeActSeriesPlan(**data)
            except Exception as val_exc:
                log.warning("Three-Act Director attempt %d/2 produced invalid schema (%s).", attempt, val_exc)
                if best_plan is not None:
                    break
                if attempt == 2:
                    raw_plan = _mock_three_act_plan(allowed_start, allowed_end, total_parts, base_slug, work_title)
                else:
                    feedback = (
                        "\n\nYOUR PREVIOUS JSON HAD INVALID TIMESTAMPS (end_sec <= start_sec or > ALLOWED_END_SEC). "
                        f"EVERY segment MUST satisfy {allowed_start:.1f} <= start_sec < end_sec <= {allowed_end:.1f}!"
                    )
                    continue

            best_plan = raw_plan

            # Validate Part 3 ending coverage, healthy act durations, & Part 1 real shock/conflict cliffhanger
            issues: list[str] = []
            sorted_raw = sorted(raw_plan.parts, key=lambda p: p.part_number)
            if (allowed_end - allowed_start) >= 240.0:
                for p in sorted_raw:
                    p_dur = sum(max(0.0, s.end_sec - s.start_sec) for s in p.segments)
                    if p_dur < 64.0:
                        issues.append(
                            f"Part {p.part_number}/{total_parts} total segment duration is only {p_dur:.1f}s (< 64s); "
                            "select 78-90s of intact visual+dialogue story beats per act!"
                        )
                    elif p_dur > 98.0:
                        issues.append(
                            f"Part {p.part_number}/{total_parts} total segment duration is {p_dur:.1f}s (> 98s limit); "
                            "keep each act to 78-90s so the rendered Short stays under 140s!"
                        )
            if sorted_raw and sorted_raw[-1].segments:
                raw_last_end = max(s.end_sec for s in sorted_raw[-1].segments)
                if raw_last_end < min_final_end:
                    issues.append(
                        f"Part {total_parts} stops too early at {raw_last_end:.1f}s (must reach >= {min_final_end:.1f}s "
                        f"within the final 8% of allowed_end={allowed_end:.1f}s so the true ending/epilogue is included!)."
                    )
            if total_parts >= 2 and sorted_raw and sorted_raw[0].segments:
                p1_end = max(s.end_sec for s in sorted_raw[0].segments)
                p1_tail_dlg = " ".join(
                    str(d.get("text", "")).lower()
                    for d in dialogue
                    if p1_end - 8.0 <= float(d.get("end", 0.0)) <= p1_end + 1.5
                )
                p1_cliff = (sorted_raw[0].cliffhanger_summary or "").lower()
                if ("welcome" in p1_tail_dlg or "friends" in p1_tail_dlg) and not any(
                    tok in p1_cliff for tok in ("attack", "snap", "scream", "blood", "monster", "betray", "shock", "horror", "threat", "swarm", "kill", "trap")
                ):
                    issues.append(
                        f"Part 1 ends too early/calmly around {p1_end:.1f}s on a friendly introduction ('{p1_tail_dlg[:80]}'); "
                        "extend Part 1 past the inciting transgression to the FIRST genuine shock turn or threat!"
                    )

            if not issues or attempt == 2:
                break
            log.warning("Three-Act Director attempt %d/2 failed story-arc check: %s", attempt, issues)
            feedback = (
                "\n\nYOUR PREVIOUS 3-ACT PLAN HAD STORY-ARC COVERAGE GAPS. FIX EVERY ISSUE BELOW:\n- "
                + "\n- ".join(issues)
            )

        assert best_plan is not None
        plan = sanitize_three_act_plan(best_plan, allowed_start, allowed_end, total_parts, cuts, dialogue)

    cov_pct = compute_ending_coverage_pct(plan.parts, allowed_start, allowed_end)
    log.info("ThreeActSeriesPlan finalized: %d parts, ending_coverage_pct=%.1f%%", len(plan.parts), cov_pct)
    project_dir.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(plan.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return plan


def remap_words_to_chapter(
    dialogue_segments: list[dict[str, Any]],
    segment_mappings: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Remap word-level film timestamps onto the assembled chapter timeline."""
    chapter_words: list[dict[str, Any]] = []
    for m in segment_mappings:
        src_s = float(m["src_start_sec"])
        src_e = float(m["src_end_sec"])
        ch_s = float(m["chapter_start_sec"])
        for d in dialogue_segments:
            words = d.get("words") or []
            for w in words:
                ws, we = float(w["start"]), float(w["end"])
                if we <= src_s or ws >= src_e:
                    continue
                ov_s = max(ws, src_s)
                ov_e = min(we, src_e)
                if ov_e - ov_s < 0.02:
                    continue
                chapter_words.append(
                    {
                        "word": str(w.get("word", "")).strip(),
                        "start": round(ch_s + (ov_s - src_s), 3),
                        "end": round(ch_s + (ov_e - src_s), 3),
                    }
                )
    chapter_words.sort(key=lambda x: x["start"])
    return chapter_words


def _transcribe_chapter_words(
    chapter_mp4: Path,
    work_dir: Path,
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fallback Whisper base.en word-level pass on chapter_raw.mp4 when source lacked word timestamps."""
    from faster_whisper import WhisperModel

    wav_16k = work_dir / f"{chapter_mp4.stem}_16k.wav"
    ffutil.run(
        [
            "ffmpeg", "-y", "-i", str(chapter_mp4),
            "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
            str(wav_16k),
        ]
    )
    threads = int(config.get("runtime", {}).get("threads", 2))
    model_name = str(config.get("source", {}).get("whisper_model_fallback", "base.en"))
    model = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=threads)
    raw_segs, _ = model.transcribe(str(wav_16k), vad_filter=True, word_timestamps=True)
    words_out: list[dict[str, Any]] = []
    segs_out: list[dict[str, Any]] = []
    for seg in raw_segs:
        txt = seg.text.strip()
        if not txt:
            continue
        segs_out.append({"start_sec": round(float(seg.start), 3), "end_sec": round(float(seg.end), 3), "text": txt})
        for w in getattr(seg, "words", []) or []:
            wt = w.word.strip()
            if wt:
                words_out.append({"word": wt, "start": round(float(w.start), 3), "end": round(float(w.end), 3)})
    wav_16k.unlink(missing_ok=True)
    return segs_out, words_out


def remap_dialogue_to_chapter(
    dialogue_segments: list[dict[str, Any]],
    segment_mappings: list[dict[str, Any]],
    assembled_duration: float,
    *,
    min_gap_sec: float = 0.85,
) -> tuple[list[dict[str, Any]], list[dict[str, float]], str]:
    """Remap film dialogue onto assembled chapter timeline and compute OPEN_GAP windows."""
    mapped: list[dict[str, Any]] = []
    for m in segment_mappings:
        src_s = float(m["src_start_sec"])
        src_e = float(m["src_end_sec"])
        ch_s = float(m["chapter_start_sec"])
        for raw_d in dialogue_segments:
            words_raw = raw_d.get("words") if isinstance(raw_d.get("words"), list) else []
            sub_items = (
                _split_whisper_segment_by_word_gaps(
                    float(raw_d["start"]),
                    float(raw_d["end"]),
                    str(raw_d.get("text", "")),
                    words_raw,
                )
                if words_raw
                else [raw_d]
            )
            for d in sub_items:
                ds, de = float(d["start"]), float(d["end"])
                if de <= src_s or ds >= src_e:
                    continue
                ov_s = max(ds, src_s)
                ov_e = min(de, src_e)
                if ov_e - ov_s < 0.08:
                    continue
                mapped.append(
                    {
                        "start_sec": round(ch_s + (ov_s - src_s), 3),
                        "end_sec": round(ch_s + (ov_e - src_s), 3),
                        "text": str(d["text"]).strip(),
                    }
                )
    mapped.sort(key=lambda x: x["start_sec"])

    # Merge busy speech intervals (with 0.12s guard padding) to find clean OPEN_GAPs
    busy: list[tuple[float, float]] = []
    for item in mapped:
        bs = max(0.0, item["start_sec"] - 0.12)
        be = min(assembled_duration, item["end_sec"] + 0.12)
        if busy and bs <= busy[-1][1] + 0.15:
            busy[-1] = (busy[-1][0], max(busy[-1][1], be))
        else:
            busy.append((bs, be))

    open_gaps: list[dict[str, float]] = []
    cur = 0.0
    for bs, be in busy:
        if bs - cur >= min_gap_sec:
            open_gaps.append(
                {"start_sec": round(cur, 2), "end_sec": round(bs, 2), "duration_sec": round(bs - cur, 2)}
            )
        cur = max(cur, be)
    if assembled_duration - cur >= min_gap_sec:
        open_gaps.append(
            {
                "start_sec": round(cur, 2),
                "end_sec": round(assembled_duration, 2),
                "duration_sec": round(assembled_duration - cur, 2),
            }
        )

    # Build interleaved timeline string for Gemini
    events: list[tuple[float, str]] = []
    for item in mapped:
        events.append(
            (
                item["start_sec"],
                f"[{item['start_sec']:05.1f}s-{item['end_sec']:05.1f}s] BUSY_DIALOGUE: \"{item['text']}\"",
            )
        )
    for gap in open_gaps:
        events.append(
            (
                gap["start_sec"],
                f"[{gap['start_sec']:05.1f}s-{gap['end_sec']:05.1f}s] OPEN_GAP ({gap['duration_sec']:.1f}s — ideal for normal commentary)",
            )
        )
    events.sort(key=lambda x: x[0])
    timeline_str = "\n".join(line for _, line in events)
    return mapped, open_gaps, timeline_str


def assemble_condensed_chapter(
    source_path: Path,
    act_plan: ActChapterPlan,
    dialogue_segments: list[dict[str, Any]],
    project_dir: Path,
    work_dir: Path,
    config: dict[str, Any],
    *,
    mock_whisper: bool = False,
    allowed_start: float | None = None,
    allowed_end: float | None = None,
) -> tuple[Path, Path, dict[str, Any]]:
    """Cut and stitch ActChapterPlan.segments into chapter_raw.mp4 with 0.08s splice fades & word-level map."""
    fps = int(config.get("runtime", {}).get("fps", 30))
    xfade_sec = float(config.get("chapter_commentary", {}).get("audio_crossfade_sec", 0.12))
    seg_dir = work_dir / f"part_{act_plan.part_number}_segments"
    seg_dir.mkdir(parents=True, exist_ok=True)

    info = ffutil.probe(source_path)
    has_audio = any(s.get("codec_type") == "audio" for s in info.get("streams", []))
    enc_flags = video_composer.select_h264_encoder(config, intermediate=True)

    vid_paths: list[Path] = []
    aud_paths: list[Path] = []
    mappings: list[dict[str, Any]] = []
    ch_cursor = 0.0
    n_segs = len(act_plan.segments)

    for idx, seg in enumerate(act_plan.segments):
        seg_dur = max(1.0, seg.end_sec - seg.start_sec)
        n_frames = max(fps, round(seg_dur * fps))
        exact_dur = n_frames / float(fps)

        v_out = seg_dir / f"seg_{idx:02d}_v.mp4"
        ffutil.run(
            [
                "ffmpeg", "-y",
                "-ss", f"{seg.start_sec:.3f}",
                "-i", str(source_path),
                "-t", f"{exact_dur + 0.25:.3f}",
                "-vf", f"fps={fps},tpad=stop_mode=clone:stop_duration=1",
                "-frames:v", str(n_frames),
                "-an",
                *enc_flags,
                "-pix_fmt", "yuv420p", "-r", str(fps),
                str(v_out),
            ]
        )
        vid_paths.append(v_out)

        # Zero-drift 0.12s acrossfade + 0.08s smooth splice fades so segment cuts have zero clicks
        extra_tail = xfade_sec if (idx < n_segs - 1 and xfade_sec > 0.0) else 0.0
        aud_dur = exact_dur + extra_tail
        fade_in_d = 0.08 if idx > 0 else 0.02
        fade_out_d = 0.08 if idx < n_segs - 1 else 0.03
        fade_out_st = max(0.0, aud_dur - fade_out_d)
        a_out = seg_dir / f"seg_{idx:02d}_a.wav"
        if has_audio:
            ffutil.run(
                [
                    "ffmpeg", "-y",
                    "-ss", f"{seg.start_sec:.3f}",
                    "-i", str(source_path),
                    "-t", f"{aud_dur + 0.2:.3f}",
                    "-vn",
                    "-af", (
                        f"apad=whole_dur={aud_dur:.6f},atrim=0:{aud_dur:.6f},asetpts=PTS-STARTPTS,"
                        f"afade=t=in:st=0:d={fade_in_d:.3f},afade=t=out:st={fade_out_st:.3f}:d={fade_out_d:.3f}"
                    ),
                    "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
                    str(a_out),
                ]
            )
        else:
            ffutil.run(
                [
                    "ffmpeg", "-y",
                    "-f", "lavfi", "-i", f"anullsrc=r=48000:cl=stereo:d={aud_dur:.6f}",
                    "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
                    str(a_out),
                ]
            )
        aud_paths.append(a_out)

        mappings.append(
            {
                "segment_index": idx,
                "src_start_sec": round(seg.start_sec, 3),
                "src_end_sec": round(seg.start_sec + exact_dur, 3),
                "chapter_start_sec": round(ch_cursor, 3),
                "chapter_end_sec": round(ch_cursor + exact_dur, 3),
                "frames": n_frames,
                "why_kept": seg.why_kept,
            }
        )
        ch_cursor += exact_dur

    assembled_dur = round(ch_cursor, 3)

    # Concat video stream cleanly
    v_concat_txt = seg_dir / "v_concat.txt"
    v_concat_txt.write_text(
        "\n".join(f"file '{p.resolve()}'" for p in vid_paths) + "\n",
        encoding="utf-8",
    )
    concat_v = seg_dir / "chapter_v.mp4"
    ffutil.run(
        [
            "ffmpeg", "-y", "-f", "concat", "-safe", "0",
            "-i", str(v_concat_txt), "-c", "copy", str(concat_v),
        ]
    )

    # Chain 0.12s triangular audio crossfades across all jumped scene boundaries (zero drift!)
    concat_a = seg_dir / "chapter_a.wav"
    if len(aud_paths) == 1:
        concat_a = aud_paths[0]
    else:
        a_cmd: list[str] = ["ffmpeg", "-y"]
        for p in aud_paths:
            a_cmd.extend(["-i", str(p)])
        fc_parts: list[str] = []
        prev_lbl = "[0:a]"
        for i in range(1, len(aud_paths)):
            out_lbl = f"[xf{i}]"
            fc_parts.append(f"{prev_lbl}[{i}:a]acrossfade=d={xfade_sec:.3f}:c1=tri:c2=tri{out_lbl}")
            prev_lbl = out_lbl
        fc_parts.append(f"{prev_lbl}atrim=0:{assembled_dur:.6f},asetpts=PTS-STARTPTS[aout]")
        a_cmd.extend(
            [
                "-filter_complex", ";".join(fc_parts),
                "-map", "[aout]",
                "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
                str(concat_a),
            ]
        )
        ffutil.run(a_cmd)

    chapter_raw = work_dir / f"part_{act_plan.part_number}_chapter_raw.mp4"
    ffutil.run(
        [
            "ffmpeg", "-y",
            "-i", str(concat_v),
            "-i", str(concat_a),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-shortest", "-movflags", "+faststart",
            str(chapter_raw),
        ]
    )

    mapped_dlg, open_gaps, timeline_str = remap_dialogue_to_chapter(
        dialogue_segments, mappings, assembled_dur
    )
    chapter_words = remap_words_to_chapter(dialogue_segments, mappings)
    if not chapter_words and mapped_dlg and has_audio and not mock_whisper:
        try:
            tr_segs, tr_words = _transcribe_chapter_words(chapter_raw, work_dir, config)
            if tr_words:
                chapter_words = tr_words
            if tr_segs and not tr_words:
                mapped_dlg = tr_segs
            elif not tr_words and not tr_segs:
                log.info(
                    "Chapter Whisper VAD found 0 spoken words (clearing %d phantom full-film dialogue span(s)).",
                    len(mapped_dlg),
                )
                mapped_dlg = []
                open_gaps = [
                    {
                        "start_sec": 0.0,
                        "end_sec": round(assembled_dur, 2),
                        "duration_sec": round(assembled_dur, 2),
                    }
                ]
                timeline_str = (
                    f"[000.0s-{assembled_dur:05.1f}s] OPEN_GAP ({assembled_dur:.1f}s — dialogue-free visual comedy chapter)"
                )
        except Exception as exc:
            log.warning("Fallback chapter word transcription skipped (%s).", exc)
    elif not dialogue_segments:
        log.info(
            "Dialogue-free film (0 full-film speech segments) — skipping chapter Whisper re-transcription to prevent SFX hallucinations."
        )

    # Exact merged BUSY_DIALOGUE spans & OPEN_GAPs (prefer word-level phrases when available so natural pauses show up!)
    busy_intervals: list[list[float]] = []
    if chapter_words:
        for w in chapter_words:
            ws = max(0.0, float(w.get("start", 0.0)) - 0.05)
            we = min(assembled_dur, float(w.get("end", ws)) + 0.05)
            if we <= ws:
                continue
            if busy_intervals and ws <= busy_intervals[-1][1] + 0.45:
                busy_intervals[-1][1] = round(max(busy_intervals[-1][1], we), 3)
            else:
                busy_intervals.append([round(ws, 3), round(we, 3)])
        # Recompute crisp OPEN_GAPs from exact word-level busy spans
        word_gaps: list[dict[str, float]] = []
        cur_g = 0.0
        for bs, be in busy_intervals:
            if bs - cur_g >= 0.75:
                word_gaps.append(
                    {"start_sec": round(cur_g, 2), "end_sec": round(bs, 2), "duration_sec": round(bs - cur_g, 2)}
                )
            cur_g = max(cur_g, be)
        if assembled_dur - cur_g >= 0.75:
            word_gaps.append(
                {"start_sec": round(cur_g, 2), "end_sec": round(assembled_dur, 2), "duration_sec": round(assembled_dur - cur_g, 2)}
            )
        if word_gaps:
            open_gaps = word_gaps
            events: list[tuple[float, str]] = [
                (
                    item["start_sec"],
                    f"[{item['start_sec']:05.1f}s-{item['end_sec']:05.1f}s] BUSY_DIALOGUE: \"{item['text']}\"",
                )
                for item in mapped_dlg
            ] + [
                (
                    gap["start_sec"],
                    f"[{gap['start_sec']:05.1f}s-{gap['end_sec']:05.1f}s] OPEN_GAP ({gap['duration_sec']:.1f}s — ideal for normal commentary)",
                )
                for gap in open_gaps
            ]
            events.sort(key=lambda x: x[0])
            timeline_str = "\n".join(line for _, line in events)
    else:
        for item in mapped_dlg:
            bs = max(0.0, float(item["start_sec"]))
            be = min(assembled_dur, float(item["end_sec"]))
            if be <= bs:
                continue
            if busy_intervals and bs <= busy_intervals[-1][1] + 0.15:
                busy_intervals[-1][1] = round(max(busy_intervals[-1][1], be), 3)
            else:
                busy_intervals.append([round(bs, 3), round(be, 3)])

    last_word_end = max(
        (float(w.get("end", 0.0)) for w in chapter_words),
        default=max((float(d.get("end_sec", 0.0)) for d in mapped_dlg), default=0.0),
    )

    # Detect visual scene cuts on assembled chapter_raw.mp4 (+ segment splice boundaries)
    raw_cuts: list[float] = [
        round(float(m["chapter_start_sec"]), 3)
        for m in mappings
        if float(m.get("chapter_start_sec", 0.0)) > 0.25
    ]
    if not mock_whisper and chapter_raw.exists() and assembled_dur > 1.0:
        detected_ch_cuts = _detect_scene_cuts(
            chapter_raw,
            0.25,
            max(0.5, assembled_dur - 0.25),
            cache_path=work_dir / f"part_{act_plan.part_number}_scene_cuts.json",
        )
        raw_cuts.extend(detected_ch_cuts)
    chapter_scene_cuts: list[float] = []
    for ct in sorted(raw_cuts):
        if not chapter_scene_cuts or (ct - chapter_scene_cuts[-1]) >= 0.25:
            chapter_scene_cuts.append(round(ct, 3))

    if chapter_scene_cuts:
        # Interleave major SCENE_CUT markers (>= 1.2s apart) into Gemini's timeline map
        shown_cuts: list[float] = []
        for ct in chapter_scene_cuts:
            if not shown_cuts or (ct - shown_cuts[-1]) >= 1.2:
                shown_cuts.append(ct)
        tl_events: list[tuple[float, str]] = [
            (
                item["start_sec"],
                f"[{item['start_sec']:05.1f}s-{item['end_sec']:05.1f}s] BUSY_DIALOGUE: \"{item['text']}\"",
            )
            for item in mapped_dlg
        ] + [
            (
                gap["start_sec"],
                f"[{gap['start_sec']:05.1f}s-{gap['end_sec']:05.1f}s] OPEN_GAP ({gap['duration_sec']:.1f}s — ideal for normal commentary)",
            )
            for gap in open_gaps
        ] + [
            (
                ct,
                f"[{ct:05.1f}s] SCENE_CUT (new shot starts — react >= 0.5s AFTER this cut, NEVER before!)",
            )
            for ct in shown_cuts
        ]
        tl_events.sort(key=lambda x: x[0])
        timeline_str = "\n".join(line for _, line in tl_events)

    ending_cov_pct: float | None = None
    if allowed_start is not None and allowed_end is not None and allowed_end > allowed_start and act_plan.segments:
        ending_cov_pct = compute_ending_coverage_pct([act_plan], allowed_start, allowed_end)

    timeline_map = {
        "part_number": act_plan.part_number,
        "total_parts": act_plan.total_parts,
        "top_headline": act_plan.top_headline,
        "assembled_duration_sec": assembled_dur,
        "last_movie_word_end_sec": round(last_word_end, 3),
        "ending_coverage_pct": ending_cov_pct,
        "segments": mappings,
        "scene_cuts": chapter_scene_cuts,
        "dialogue": mapped_dlg,
        "busy_intervals": busy_intervals,
        "chapter_words": chapter_words,
        "open_gaps": open_gaps,
        "dialogue_timeline_text": timeline_str,
    }
    project_dir.mkdir(parents=True, exist_ok=True)
    map_path = project_dir / f"part_{act_plan.part_number}_timeline_map.json"
    map_path.write_text(json.dumps(timeline_map, indent=2) + "\n", encoding="utf-8")
    return chapter_raw, map_path, timeline_map


def _measure_clip_luma_motion(source_path: Path, start_sec: float, end_sec: float) -> tuple[float, float]:
    """Measure 4-frame OpenCV (mean_luma, mean_motion) using the exact same formula as qa_validator.check_viral_hook."""
    import cv2
    import numpy as np

    dur = max(0.4, float(end_sec) - float(start_sec))
    offsets = (0.15, 0.75, 1.35, 1.95) if dur >= 2.0 else (0.1 * dur, 0.35 * dur, 0.65 * dur, 0.9 * dur)
    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        return (100.0, 5.0)
    grays: list[Any] = []
    try:
        for off in offsets:
            ts = max(0.0, float(start_sec) + min(dur - 0.05, off))
            cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
            ok, fr = cap.read()
            if ok and fr is not None:
                grays.append(cv2.cvtColor(cv2.resize(fr, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
    finally:
        cap.release()
    if not grays:
        return (100.0, 5.0)
    luma = float(np.mean([g.mean() for g in grays]))
    motion = (
        float(
            np.mean(
                [
                    float(np.abs(grays[k + 1].astype(np.float32) - grays[k].astype(np.float32)).mean())
                    for k in range(len(grays) - 1)
                ]
            )
        )
        if len(grays) >= 2
        else 5.0
    )
    return (round(luma, 1), round(motion, 2))


def _ensure_active_hook_window(
    source_path: Path,
    hs: float,
    he: float,
    ordered_clips: list[Any],
    bounds: Any,
    *,
    min_luma: float = 34.0,
    min_motion: float = 2.2,
) -> tuple[float, float]:
    """Upgrade a dark or static 0.0s flash-forward hook clip to the brightest high-motion 2.5s window in this part."""
    from pipeline import content_bounds

    if not source_path.exists():
        return (hs, he)
    cur_luma, cur_motion = _measure_clip_luma_motion(source_path, hs, he)
    # A hook that replays the first clip's opening seconds is a pointless visual repeat, not a flash-forward
    first_cl = min(ordered_clips, key=lambda c: float(getattr(c, "src_start_sec", 0.0)), default=None)
    head_zone: tuple[float, float] | None = None
    if first_cl is not None:
        fs = float(getattr(first_cl, "src_start_sec", 0.0))
        head_zone = (fs - 0.5, fs + 6.0)
    overlaps_head = head_zone is not None and hs < head_zone[1] and he > head_zone[0]
    if cur_luma >= min_luma and cur_motion >= min_motion and not overlaps_head:
        return (hs, he)

    target_dur = round(max(2.0, min(2.8, he - hs)), 2)
    candidates: list[tuple[float, float, int]] = []
    non_setup = [c for c in ordered_clips if str(getattr(c, "role", "")).lower() != "setup"]
    pool = non_setup or list(ordered_clips)
    for cl in pool:
        cs = float(getattr(cl, "src_start_sec", 0.0))
        ce = float(getattr(cl, "src_end_sec", cs))
        if ce - cs < 2.0:
            continue
        is_setup = 0 if str(getattr(cl, "role", "")).lower() == "setup" else 1
        pk = getattr(cl, "peak_moment_sec", None)
        anchors = [cs + 0.25, 0.5 * (cs + ce) - target_dur * 0.5, ce - target_dur - 0.15]
        if pk is not None:
            anchors.insert(0, float(pk) - target_dur * 0.45)
            anchors.insert(1, float(pk) - 0.35)
        for a in anchors:
            cand_s = max(cs, min(ce - target_dur, a))
            cand_s, cand_e = content_bounds.clamp_range_to_bounds(cand_s, cand_s + target_dur, bounds)
            if cand_e - cand_s >= 1.9:
                candidates.append((round(cand_s, 2), round(cand_e, 2), is_setup))

    def _outside_head(s: float, e: float) -> int:
        return 0 if (head_zone is not None and s < head_zone[1] and e > head_zone[0]) else 1

    best_score = (
        _outside_head(hs, he),
        1 if cur_luma >= min_luma else 0,
        1 if cur_motion >= min_motion else 0,
        0,
        cur_motion,
        cur_luma,
    )
    best_win = (hs, he)
    best_metrics = (cur_luma, cur_motion)
    seen: set[tuple[float, float]] = set()
    for cand_s, cand_e, is_non_setup in candidates:
        key = (round(cand_s, 1), round(cand_e, 1))
        if key in seen:
            continue
        seen.add(key)
        lm, mo = _measure_clip_luma_motion(source_path, cand_s, cand_e)
        sc = (
            _outside_head(cand_s, cand_e),
            1 if lm >= min_luma else 0,
            1 if mo >= min_motion else 0,
            is_non_setup,
            mo,
            lm,
        )
        if sc > best_score:
            best_score = sc
            best_win = (cand_s, cand_e)
            best_metrics = (lm, mo)

    if best_win != (hs, he):
        log.info(
            "Upgraded static/dark 0.0s hook clip [%.1f-%.1fs] (luma=%.1f, motion=%.2f) -> [%.1f-%.1fs] (luma=%.1f, motion=%.2f).",
            hs,
            he,
            cur_luma,
            cur_motion,
            best_win[0],
            best_win[1],
            best_metrics[0],
            best_metrics[1],
        )
    return best_win


def assemble_blueprint_chapter(
    source_path: Path,
    part_plan: Any,
    bounds: Any,
    dialogue_segments: list[dict[str, Any]],
    project_dir: Path,
    work_dir: Path,
    config: dict[str, Any],
    *,
    mock_whisper: bool = False,
) -> tuple[Path, Path, dict[str, Any]]:
    """Assemble [0.0s flash-forward viral hook clip (2-3s)] + [chronological ordered_clips] strictly within ContentBounds."""
    from pipeline import content_bounds

    hook = part_plan.kiko_viral_hook
    hs, he = content_bounds.clamp_range_to_bounds(
        float(hook.hook_visual_clip_start),
        float(hook.hook_visual_clip_end),
        bounds,
    )
    if he - hs < 1.5:
        he = round(min(float(bounds.story_end_sec), hs + 2.4), 2)
    elif he - hs > 3.2:
        he = round(hs + 2.6, 2)
    if not mock_whisper:
        hs, he = _ensure_active_hook_window(source_path, hs, he, list(part_plan.ordered_clips or []), bounds)
        hook.hook_visual_clip_start = hs
        hook.hook_visual_clip_end = he

    all_segs: list[SceneSegment] = [
        SceneSegment(
            start_sec=hs,
            end_sec=he,
            why_kept=f"[hook_flash_forward] {hook.hook_text}",
        )
    ]
    clip_meta_list: list[dict[str, Any]] = [
        {
            "clip_id": 0,
            "role": "hook_flash_forward",
            "src_start_sec": hs,
            "src_end_sec": he,
            "visual_description": f"High-impact flash-forward opening hook clip ({hs:.1f}s-{he:.1f}s)",
            "story_purpose": "0.0s instant viral hook visual while Kiko speaks hook line",
            "allow_impact_pause": False,
        }
    ]
    raw_ranges = [
        content_bounds.clamp_range_to_bounds(float(c.src_start_sec), float(c.src_end_sec), bounds)
        for c in part_plan.ordered_clips
    ]
    for ci, cl in enumerate(part_plan.ordered_clips):
        cs, ce = raw_ranges[ci]
        if ce - cs < 1.5:
            continue
        # Skip clips that mostly repeat footage of a longer clip in this part (e.g. a 2s duplicate kite intro)
        dur_i = ce - cs
        contained = False
        for cj, (os_, oe) in enumerate(raw_ranges):
            if cj == ci:
                continue
            ov = max(0.0, min(ce, oe) - max(cs, os_))
            dur_j = oe - os_
            if ov >= 0.7 * dur_i and (dur_j > dur_i or (dur_j == dur_i and cj < ci)):
                contained = True
                break
        if contained:
            log.info("Skipping duplicate clip %s [%.1f-%.1fs] (contained in another clip of this part).", cl.clip_id, cs, ce)
            continue
        all_segs.append(
            SceneSegment(
                start_sec=cs,
                end_sec=ce,
                why_kept=f"[{cl.role}] {cl.visual_description}",
            )
        )
        clip_meta_list.append(
            {
                "clip_id": int(cl.clip_id),
                "role": str(cl.role),
                "src_start_sec": cs,
                "src_end_sec": ce,
                "visual_description": str(cl.visual_description),
                "story_purpose": str(cl.story_purpose),
                "allow_impact_pause": bool(cl.allow_impact_pause),
                "crux_ids": list(getattr(cl, "crux_ids", []) or []),
                "peak_moment_sec": getattr(cl, "peak_moment_sec", None),
                "funny_score": float(getattr(cl, "funny_score", 0.0) or 0.0),
                "action_score": float(getattr(cl, "action_score", 0.0) or 0.0),
            }
        )

    act_adapter = ActChapterPlan(
        part_number=int(part_plan.part_number),
        total_parts=int(part_plan.total_parts),
        top_headline=str(part_plan.top_headline),
        act_goal=str(part_plan.act_goal),
        segments=all_segs,
        cliffhanger_summary=str(part_plan.cliffhanger_or_payoff_summary or ""),
    )
    chapter_raw, map_path, timeline_map = assemble_condensed_chapter(
        source_path=source_path,
        act_plan=act_adapter,
        dialogue_segments=dialogue_segments,
        project_dir=project_dir,
        work_dir=work_dir,
        config=config,
        mock_whisper=mock_whisper,
        allowed_start=float(bounds.story_start_sec),
        allowed_end=float(bounds.story_end_sec),
    )

    # Enrich each mapped segment with its exact narrative role, visual description, crux metadata & chapter peak time
    enriched_clips: list[dict[str, Any]] = []
    for seg_map, cm in zip(timeline_map.get("segments", []), clip_meta_list):
        pk_src = cm.get("peak_moment_sec")
        pk_ch = None
        if pk_src is not None:
            seg_src_s = float(seg_map.get("src_start_sec", cm["src_start_sec"]))
            seg_ch_s = float(seg_map.get("chapter_start_sec", 0.0))
            seg_ch_e = float(seg_map.get("chapter_end_sec", seg_ch_s))
            pk_ch = round(max(seg_ch_s, min(seg_ch_e, seg_ch_s + (float(pk_src) - seg_src_s))), 2)
        merged = {
            **seg_map,
            "clip_id": cm["clip_id"],
            "role": cm["role"],
            "visual_description": cm["visual_description"],
            "story_purpose": cm["story_purpose"],
            "allow_impact_pause": cm["allow_impact_pause"],
            "crux_ids": cm.get("crux_ids", []),
            "peak_moment_sec": pk_src,
            "peak_chapter_sec": pk_ch,
            "funny_score": cm.get("funny_score", 0.0),
            "action_score": cm.get("action_score", 0.0),
        }
        enriched_clips.append(merged)

    # Compute verified post-beat callout badge timestamp (strictly AFTER callout_trigger_role starts!)
    callout_start_sec: float | None = None
    if part_plan.verified_callout_badge:
        trig_role = str(part_plan.callout_trigger_role or "inciting_incident")
        trig_match = [c for c in enriched_clips if c.get("role") == trig_role]
        if trig_match:
            tc = trig_match[0]
            # Fire mid-way through or right after the trigger beat so the viewer has ALREADY seen it!
            tc_s = float(tc["chapter_start_sec"])
            tc_e = float(tc["chapter_end_sec"])
            callout_start_sec = round(min(float(timeline_map["assembled_duration_sec"]) - 5.0, tc_s + 0.55 * (tc_e - tc_s)), 2)
            callout_start_sec = max(tc_s + 1.0, callout_start_sec)

    timeline_map["ordered_clips"] = enriched_clips
    timeline_map["hook_visual_duration_sec"] = round(
        float(enriched_clips[0]["chapter_end_sec"]) if enriched_clips else 2.5, 3
    )
    timeline_map["verified_callout_badge"] = part_plan.verified_callout_badge
    timeline_map["callout_trigger_role"] = str(part_plan.callout_trigger_role)
    timeline_map["callout_start_sec"] = callout_start_sec
    map_path.write_text(json.dumps(timeline_map, indent=2) + "\n", encoding="utf-8")
    return chapter_raw, map_path, timeline_map
