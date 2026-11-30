"""Mandatory Pre-Processing: Intro/Title-Card & End-Credits Boundary Detector.

Combines deterministic OpenCV/NumPy visual signals (scrolling credit vertical translation,
horizontal text-row band energy, uniform dark/gradient background detection, fade-to-black /
iris-out detection) with multimodal VLM verification on sampled head/tail contact sheets so
NO opening logo or closing credit roll can ever leak into Short selection or narration.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel

from pipeline import chapter_commentator, ffutil
from pipeline.models import ContentBounds

log = logging.getLogger(__name__)


# Plain-type wire schema for google-genai constrained JSON output
class _GeminiBoundsWire(BaseModel):
    story_start_sec: float
    story_end_sec: float
    credits_start_sec: float
    has_post_credits_scene: bool
    post_credits_start_sec: float
    post_credits_end_sec: float
    reason: str


def _analyze_frame_credit_features(bgr: np.ndarray) -> dict[str, float]:
    """Extract deterministic visual features distinguishing credit cards/rolls from narrative scenes."""
    small = cv2.resize(bgr, (320, 180), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

    mean_luma = float(gray.mean())
    std_luma = float(gray.std())
    mean_sat = float(hsv[:, :, 1].mean())

    # Outer border darkness (catches iris-out transitions & black credit frames)
    border_mask = np.zeros_like(gray, dtype=bool)
    border_mask[:18, :] = True
    border_mask[-18:, :] = True
    border_mask[:, :24] = True
    border_mask[:, -24:] = True
    border_luma = float(gray[border_mask].mean())

    # Background uniformity: fraction of pixels within +/-16 of median gray (high on solid/gradient credit bg)
    med_gray = float(np.median(gray))
    bg_uniformity = float((np.abs(gray.astype(np.float32) - med_gray) <= 16.0).mean())

    # Crisp thin horizontal text bands: vertical gradient (horizontal edges) concentrated into thin rows
    # with clean blank gaps between lines — hallmark of credit rolls and title cards.
    edges = cv2.Canny(gray, 80, 180)
    row_edge_density = (edges > 0).mean(axis=1)
    active_rows = (row_edge_density > 0.03) & (row_edge_density < 0.45)
    blank_rows = row_edge_density <= 0.008
    # Count transitions between blank rows and text-like rows (multi-line text produces >= 4 bands)
    transitions = int(np.sum(np.abs(np.diff(active_rows.astype(np.int8)))))
    text_band_ratio = float(active_rows.mean())
    blank_row_ratio = float(blank_rows.mean())

    # Dark/flat background with crisp text bands OR near-black fade/iris
    is_black = mean_luma < 16.0 and std_luma < 14.0
    is_iris_closing = border_luma < 14.0 and mean_luma < 45.0
    is_credit_card = (
        bg_uniformity >= 0.62
        and mean_sat < 55.0
        and blank_row_ratio >= 0.25
        and text_band_ratio >= 0.04
        and transitions >= 4
    )
    # Also catch bright/colored smooth-gradient credit rolls (e.g. dark blue/beige parchment credits with text columns)
    is_gradient_credit = (
        bg_uniformity >= 0.56
        and blank_row_ratio >= 0.18
        and text_band_ratio >= 0.08
        and transitions >= 8
        and mean_sat < 75.0
    )

    credit_score = 0.0
    if is_black:
        credit_score += 0.65
    if is_iris_closing:
        credit_score += 0.40
    if is_credit_card:
        credit_score += 0.85
    elif is_gradient_credit:
        credit_score += 0.72
    if bg_uniformity >= 0.75 and mean_sat < 35.0 and transitions >= 2:
        credit_score += 0.35

    return {
        "mean_luma": round(mean_luma, 2),
        "std_luma": round(std_luma, 2),
        "mean_sat": round(mean_sat, 2),
        "border_luma": round(border_luma, 2),
        "bg_uniformity": round(bg_uniformity, 3),
        "transitions": float(transitions),
        "text_band_ratio": round(text_band_ratio, 3),
        "blank_row_ratio": round(blank_row_ratio, 3),
        "credit_score": round(min(1.0, credit_score), 3),
        "is_black": 1.0 if is_black else 0.0,
    }


def _measure_vertical_scroll(bgr_a: np.ndarray, bgr_b: np.ndarray) -> float:
    """Return [0..1] score for rigid upward vertical scrolling between two frames ~0.4-0.6s apart."""
    ga = cv2.cvtColor(cv2.resize(bgr_a, (240, 135), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(
        np.float32
    )
    gb = cv2.cvtColor(cv2.resize(bgr_b, (240, 135), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(
        np.float32
    )
    if ga.std() < 8.0 or gb.std() < 8.0:
        return 0.0
    try:
        (dx, dy), response = cv2.phaseCorrelate(ga, gb)
    except Exception:
        return 0.0
    # Scrolling credits shift UPWARD (dy < -1.0 px in 0.5s) with near-zero horizontal shift (|dx| <= 1.2 px)
    if dy <= -0.8 and abs(dx) <= 1.5 and response >= 0.28:
        return round(min(1.0, float(response) * 1.4), 3)
    return 0.0


def detect_credit_like_frames(
    video_path: Path,
    sample_times: list[float],
) -> list[dict[str, Any]]:
    """Inspect *sample_times* in *video_path* and return any frames exhibiting credit-roll/title-card signatures."""
    if not video_path.exists() or not sample_times:
        return []
    hits: list[dict[str, Any]] = []
    cap = cv2.VideoCapture(str(video_path))
    try:
        dur = 0.0
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps > 0 and n_frames > 0:
            dur = n_frames / fps

        for ts in sorted(set(round(max(0.0, t), 2) for t in sample_times)):
            cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
            ok1, f1 = cap.read()
            if not ok1 or f1 is None:
                continue
            feat = _analyze_frame_credit_features(f1)
            scroll = 0.0
            if dur <= 0.0 or ts + 0.5 <= dur - 0.1:
                cap.set(cv2.CAP_PROP_POS_MSEC, (ts + 0.5) * 1000.0)
                ok2, f2 = cap.read()
                if ok2 and f2 is not None:
                    scroll = _measure_vertical_scroll(f1, f2)
            combined = min(1.0, feat["credit_score"] + 0.65 * scroll)
            # A vertical camera pan in bright colorful animation has feat["credit_score"] == 0.0;
            # real scrolling credits combine upward scroll WITH credit-like background/text signatures!
            is_scrolling_credit = scroll >= 0.45 and (
                feat["credit_score"] >= 0.30
                or (feat["bg_uniformity"] >= 0.62 and feat["mean_sat"] < 55.0 and feat["transitions"] >= 4)
            )
            if is_scrolling_credit or combined >= 0.85:
                hits.append(
                    {
                        "time_sec": float(ts),
                        "credit_score": round(combined, 3),
                        "raw_credit_score": round(float(feat["credit_score"]), 3),
                        "scroll_score": round(scroll, 3),
                        "mean_sat": round(float(feat["mean_sat"]), 1),
                        "bg_uniformity": feat["bg_uniformity"],
                        "transitions": feat["transitions"],
                    }
                )
    finally:
        cap.release()
    return hits


def detect_visual_content_bounds(
    video_path: Path,
    *,
    video_duration_sec: float | None = None,
    max_head_pct: float = 0.08,
    max_tail_pct: float = 0.35,
    exclude_head_hint_sec: float | None = None,
) -> ContentBounds:
    """Deterministic OpenCV visual detector for opening logos/title cards and closing credit rolls."""
    dur = float(video_duration_sec) if video_duration_sec else ffutil.duration(video_path)
    if dur <= 10.0:
        return ContentBounds(
            video_duration_sec=max(1.0, dur),
            story_start_sec=0.0,
            story_end_sec=max(1.0, dur),
            credits_start_sec=None,
            detection_method="short_clip_passthrough",
        )

    cap = cv2.VideoCapture(str(video_path))
    head_samples: list[dict[str, Any]] = []
    tail_samples: list[dict[str, Any]] = []
    try:
        # 1. Scan Head: first 8% (capped at 45s), 1.0s step
        head_limit = min(45.0, dur * max_head_pct)
        t = 0.0
        while t <= head_limit + 0.01:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, frame = cap.read()
            if ok and frame is not None:
                feat = _analyze_frame_credit_features(frame)
                feat["t"] = round(t, 2)
                head_samples.append(feat)
            t += 1.0

        # 2. Scan Tail: last 35% of film, step ~2.0-3.0s (at most 55 samples)
        tail_start = max(head_limit + 5.0, dur * (1.0 - max_tail_pct))
        tail_span = max(1.0, dur - tail_start)
        step = max(2.0, tail_span / 52.0)
        t = tail_start
        while t < dur - 0.6:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok1, f1 = cap.read()
            if ok1 and f1 is not None:
                feat = _analyze_frame_credit_features(f1)
                cap.set(cv2.CAP_PROP_POS_MSEC, min(dur - 0.1, t + 0.5) * 1000.0)
                ok2, f2 = cap.read()
                scroll = _measure_vertical_scroll(f1, f2) if (ok2 and f2 is not None) else 0.0
                feat["t"] = round(t, 2)
                feat["scroll"] = scroll
                feat["combined"] = round(min(1.0, feat["credit_score"] + 0.70 * scroll), 3)
                tail_samples.append(feat)
            t += step
    finally:
        cap.release()

    # Determine visual story_start_sec: first run of 2 consecutive non-black, non-credit-card frames
    story_start = 0.0
    for idx in range(len(head_samples) - 1):
        s0, s1 = head_samples[idx], head_samples[idx + 1]
        if s0["credit_score"] < 0.55 and s1["credit_score"] < 0.55 and s0["mean_luma"] >= 18.0:
            story_start = float(s0["t"])
            break
    if exclude_head_hint_sec is not None and exclude_head_hint_sec > 0:
        story_start = max(story_start, min(float(exclude_head_hint_sec), dur * 0.12))

    # Determine visual credits_start_sec:
    # Walk backwards from the end of tail_samples to find the earliest sustained run of credit/scroll/black frames.
    # Also detect a true standalone post-credits scene (>= 6s bright non-credit run surrounded by credits).
    credits_start: float | None = None
    has_post_credits = False
    post_credits_range: tuple[float, float] | None = None

    if len(tail_samples) >= 3:
        is_cred = [bool(s["combined"] >= 0.58 or s["scroll"] >= 0.42) for s in tail_samples]
        # Smooth isolated 1-frame dips inside a credit roll (e.g., studio logo or character gag next to credits)
        smoothed = list(is_cred)
        for i in range(1, len(is_cred) - 1):
            if is_cred[i - 1] and is_cred[i + 1]:
                smoothed[i] = True

        # Find earliest index where >= 65% of remaining samples to EOF are credit-like AND at least 3 samples
        for i in range(len(smoothed) - 2):
            if not smoothed[i]:
                continue
            rem = smoothed[i:]
            cred_frac = sum(1 for x in rem if x) / float(len(rem))
            has_scroll_or_card = any(
                s["scroll"] >= 0.42 or s["credit_score"] >= 0.72 for s in tail_samples[i:]
            )
            if cred_frac >= 0.65 and has_scroll_or_card:
                # Walk back 1 sample if the frame immediately before is a black/iris fade transition
                j = i
                if j > 0 and (tail_samples[j - 1]["is_black"] >= 0.5 or tail_samples[j - 1]["border_luma"] < 14.0):
                    j -= 1
                credits_start = float(tail_samples[j]["t"])
                break

        # Detect optional standalone post-credits scene (3+ consecutive bright non-credit frames AFTER credits_start)
        if credits_start is not None:
            after = [s for s in tail_samples if float(s["t"]) > credits_start + 8.0]
            run_start_t: float | None = None
            run_count = 0
            for s in after:
                non_cred = s["combined"] < 0.30 and s["mean_luma"] >= 35.0
                if non_cred:
                    if run_start_t is None:
                        run_start_t = float(s["t"])
                    run_count += 1
                    if run_count >= 3:
                        has_post_credits = True
                        post_credits_range = (run_start_t, float(s["t"]))
                else:
                    run_start_t = None
                    run_count = 0

    story_end = max(story_start + 10.0, credits_start - 1.0) if credits_start is not None else dur

    return ContentBounds(
        video_duration_sec=round(dur, 2),
        story_start_sec=round(story_start, 2),
        story_end_sec=round(story_end, 2),
        credits_start_sec=round(credits_start, 2) if credits_start is not None else None,
        has_post_credits_scene=has_post_credits,
        post_credits_range=post_credits_range,
        detection_method="visual_heuristic",
        signals={
            "head_samples_checked": len(head_samples),
            "tail_samples_checked": len(tail_samples),
            "tail_credit_hits": sum(1 for s in tail_samples if s["combined"] >= 0.58),
            "tail_scroll_hits": sum(1 for s in tail_samples if s["scroll"] >= 0.42),
            "visual_story_start_sec": round(story_start, 2),
            "visual_credits_start_sec": round(credits_start, 2) if credits_start is not None else None,
        },
    )


def _render_labeled_sheet(
    video_path: Path,
    timestamps: list[float],
    out_jpg: Path,
    *,
    cols: int = 4,
    tile_w: int = 320,
    tile_h: int = 180,
) -> Path:
    """Render a crisp labeled MM:SS contact sheet for VLM intro/credits boundary verification."""
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    rows = max(1, (len(timestamps) + cols - 1) // cols)
    canvas = Image.new("RGB", (cols * tile_w, rows * tile_h), (12, 12, 12))
    draw = ImageDraw.Draw(canvas)
    cap = cv2.VideoCapture(str(video_path))
    try:
        for idx, ts in enumerate(timestamps):
            cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
            ok, frame = cap.read()
            r, c = divmod(idx, cols)
            x0, y0 = c * tile_w, r * tile_h
            if ok and frame is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                tile = Image.fromarray(rgb).resize((tile_w, tile_h), Image.Resampling.LANCZOS)
                canvas.paste(tile, (x0, y0))
            sec_int = max(0, int(round(ts)))
            lbl = f"{sec_int // 60:02d}:{sec_int % 60:02d} ({sec_int}s)"
            draw.rectangle([x0 + 4, y0 + 4, x0 + 132, y0 + 24], fill=(0, 0, 0))
            draw.text((x0 + 9, y0 + 6), lbl, fill=(255, 224, 60))
    finally:
        cap.release()
    canvas.save(out_jpg, format="JPEG", quality=85)
    return out_jpg


def detect_content_bounds(
    video_path: Path,
    work_dir: Path,
    config: dict[str, Any],
    *,
    project_dir: Path | None = None,
    exclude_head_hint_sec: float | None = None,
    exclude_tail_hint_sec: float | None = None,
    mock_llm: bool = False,
    force: bool = False,
) -> ContentBounds:
    """Run deterministic visual credit/intro detection + VLM boundary verification & cache result."""
    cache_candidates = [p / "content_bounds.json" for p in (project_dir, work_dir) if p is not None]
    if not force:
        for cp in cache_candidates:
            if cp.exists():
                try:
                    loaded = ContentBounds(**json.loads(cp.read_text(encoding="utf-8")))
                    log.info(
                        "Loaded cached ContentBounds from %s: story=[%.1fs, %.1fs] credits=%s",
                        cp,
                        loaded.story_start_sec,
                        loaded.story_end_sec,
                        loaded.credits_start_sec,
                    )
                    return loaded
                except Exception as exc:
                    log.warning("Cached content_bounds.json unreadable (%s); recomputing.", exc)

    src_cfg = config.get("source", {})
    max_tail_pct = float(src_cfg.get("max_auto_credit_tail_pct", 35)) / 100.0
    dur = ffutil.duration(video_path)
    visual_bounds = detect_visual_content_bounds(
        video_path,
        video_duration_sec=dur,
        max_head_pct=0.08,
        max_tail_pct=max(0.30, min(0.45, max_tail_pct)),
        exclude_head_hint_sec=exclude_head_hint_sec,
    )

    final_bounds = visual_bounds
    if not mock_llm and dur >= 45.0:
        # Build head (first 8% up to 48s) and tail (last 35%) labeled contact sheets for VLM verification
        head_end = min(48.0, dur * 0.085)
        head_step = max(2.0, head_end / 16.0)
        head_ts = [round(i * head_step, 1) for i in range(int(head_end / head_step) + 1) if i * head_step <= head_end]

        tail_start = max(head_end + 5.0, dur * 0.65)
        tail_span = max(5.0, dur - tail_start)
        tail_step = max(2.5, tail_span / 36.0)
        tail_ts = [
            round(tail_start + i * tail_step, 1)
            for i in range(int(tail_span / tail_step) + 1)
            if tail_start + i * tail_step < dur - 0.5
        ]

        work_dir.mkdir(parents=True, exist_ok=True)
        head_jpg = _render_labeled_sheet(video_path, head_ts, work_dir / "bounds_head_sheet.jpg")
        tail_jpg = _render_labeled_sheet(video_path, tail_ts, work_dir / "bounds_tail_sheet.jpg")

        prompt = (
            "You are a film post-production QA specialist detecting EXACT intro and end-credits boundaries.\n"
            f"Total movie duration: {dur:.1f}s.\n"
            "Image 1 shows the OPENING frames of the movie with exact MM:SS (seconds) labels.\n"
            "Image 2 shows the LAST 35% of the movie with exact MM:SS (seconds) labels.\n\n"
            f"Deterministic visual detector hint: visual_story_start={visual_bounds.story_start_sec:.1f}s, "
            f"visual_credits_start={visual_bounds.credits_start_sec}.\n\n"
            "STRICT RULES:\n"
            "1. `story_start_sec`: Return the exact timestamp (in seconds) where ACTUAL narrative story action begins "
            "AFTER studio logos, black fades, and opening title cards.\n"
            "2. `credits_start_sec`: Return the exact FIRST timestamp (in seconds) where closing credits, 'Directed by', "
            "'Music', 'Special Thanks', 'The End', fade-to-black/iris-out into credits, OR scrolling cast/crew names begin!\n"
            "   - CRITICAL: Even if a character or gag appears NEXT TO scrolling credit text (e.g. split-screen credits or a critter beside names), "
            "that STILL counts as credits! Set `credits_start_sec` BEFORE any credit text appears.\n"
            "   - If the movie has NO closing credits at all, set `credits_start_sec` = total duration.\n"
            "3. `story_end_sec`: Return the LAST timestamp (in seconds) of actual narrative story content strictly BEFORE `credits_start_sec` "
            "(include the final story punchline/ending gag BEFORE fade-to-black/credits, NEVER include credits!).\n"
            "4. `has_post_credits_scene`: Set true ONLY if there is a separate standalone narrative scene AFTER the main credit roll finishes "
            "(if false, set `post_credits_start_sec=0` and `post_credits_end_sec=0`).\n"
            "Return ONLY valid JSON matching the schema."
        )
        try:
            raw = chapter_commentator.call_gemini_structured(
                prompt,
                [head_jpg, tail_jpg],
                _GeminiBoundsWire,
                config,
                label="content_bounds_vlm",
            )
            wire = _GeminiBoundsWire(**raw)
            vlm_start = max(0.0, min(dur * 0.15, float(wire.story_start_sec)))
            vlm_credits = float(wire.credits_start_sec) if float(wire.credits_start_sec) > vlm_start + 15.0 else dur
            vlm_end = min(float(wire.story_end_sec), vlm_credits - 0.5)
            vlm_end = max(vlm_start + 15.0, min(dur, vlm_end))

            # Conservative fusion: trust VLM's semantic start/end, and if visual scroll detector found an EVEN EARLIER
            # unambiguous scroll/credit block within 30s of VLM, clamp to the safer earlier boundary!
            fused_start = max(vlm_start, float(exclude_head_hint_sec or 0.0))
            fused_end = vlm_end
            fused_credits = vlm_credits if vlm_credits < dur - 2.0 else visual_bounds.credits_start_sec
            if (
                visual_bounds.credits_start_sec is not None
                and visual_bounds.signals.get("tail_scroll_hits", 0) >= 2
                and visual_bounds.credits_start_sec < fused_end
                and (fused_end - visual_bounds.credits_start_sec) <= 40.0
            ):
                fused_end = max(fused_start + 15.0, visual_bounds.credits_start_sec - 1.0)
                fused_credits = visual_bounds.credits_start_sec

            post_range: tuple[float, float] | None = None
            if (
                wire.has_post_credits_scene
                and wire.post_credits_end_sec > wire.post_credits_start_sec + 2.0
                and wire.post_credits_start_sec >= fused_end
            ):
                post_range = (round(float(wire.post_credits_start_sec), 2), round(float(wire.post_credits_end_sec), 2))

            final_bounds = ContentBounds(
                video_duration_sec=round(dur, 2),
                story_start_sec=round(fused_start, 2),
                story_end_sec=round(fused_end, 2),
                credits_start_sec=round(fused_credits, 2) if fused_credits is not None else None,
                has_post_credits_scene=bool(post_range is not None),
                post_credits_range=post_range,
                detection_method="visual_plus_vlm",
                signals={
                    **visual_bounds.signals,
                    "vlm_story_start_sec": round(vlm_start, 2),
                    "vlm_story_end_sec": round(vlm_end, 2),
                    "vlm_credits_start_sec": round(vlm_credits, 2),
                    "vlm_reason": wire.reason[:300],
                },
            )
        except Exception as exc:
            log.warning("VLM content_bounds verification unavailable (%s); using visual detector.", exc)

    if exclude_tail_hint_sec is not None and exclude_tail_hint_sec > 0:
        hint_end = max(final_bounds.story_start_sec + 10.0, dur - float(exclude_tail_hint_sec))
        if hint_end < final_bounds.story_end_sec:
            final_bounds.story_end_sec = round(hint_end, 2)

    log.info(
        "ContentBounds locked (%s): dur=%.1fs -> story=[%.1fs, %.1fs] (credits_start=%s, excluded_tail=%.1f%%)",
        final_bounds.detection_method,
        final_bounds.video_duration_sec,
        final_bounds.story_start_sec,
        final_bounds.story_end_sec,
        final_bounds.credits_start_sec,
        100.0 * max(0.0, final_bounds.video_duration_sec - final_bounds.story_end_sec) / max(1.0, dur),
    )

    payload = final_bounds.model_dump_json(indent=2) + "\n"
    for cp in cache_candidates:
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_text(payload, encoding="utf-8")
    return final_bounds


def clamp_range_to_bounds(start_sec: float, end_sec: float, bounds: ContentBounds) -> tuple[float, float]:
    """Hard-clamp any [start_sec, end_sec] strictly inside [bounds.story_start_sec, bounds.story_end_sec]."""
    lo = float(bounds.story_start_sec)
    hi = float(bounds.story_end_sec)
    s = max(lo, min(hi - 0.5, float(start_sec)))
    e = max(s + 0.5, min(hi, float(end_sec)))
    return round(s, 3), round(e, 3)


def assert_clips_within_bounds(clips: list[tuple[float, float]], bounds: ContentBounds, *, tol_sec: float = 0.15) -> list[str]:
    """Return list of boundary violations for any clip overlapping intro logos or closing credits."""
    violations: list[str] = []
    for idx, (s, e) in enumerate(clips, start=1):
        if s < bounds.story_start_sec - tol_sec:
            violations.append(
                f"Clip {idx} starts at {s:.2f}s BEFORE story_start_sec={bounds.story_start_sec:.2f}s (intro/logo overlap)."
            )
        if e > bounds.story_end_sec + tol_sec:
            violations.append(
                f"Clip {idx} ends at {e:.2f}s AFTER story_end_sec={bounds.story_end_sec:.2f}s (credits overlap!)."
            )
    return violations
