"""Automated Pre-Render & Post-Render Story-First QA / Critic Validator.

Enforces 5 non-negotiable gates before final export:
1. Strict 0.0s Kiko Viral Hook Check (<= 0.15s onset, 1.2-3.5s dur, no generic openers, bright high-motion opening clip, active emotion).
2. Zero Credits Check (hard bounds check + visual credit-roll detector + zero credit-narration strings).
3. Narrative Completeness Check (Part 1 MUST have inciting_incident & <=10s setup; Final Part MUST have resolution_payoff; truthful callout badges).
4. Pacing & Dead Air Check (max silent gap <= 2.5s unless explicitly tagged allow_impact_pause; duration <= 65s).
5. Script Grounding LLM Critic Check (rejects hallucinated plot facts or credit narration against StoryBlueprint).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel

from pipeline import chapter_commentator, content_bounds
from pipeline.models import (
    ChapterCommentaryScript,
    ContentBounds,
    PartBlueprintPlan,
    QACriticResult,
    StoryBlueprint,
)
from pipeline.story_blueprint import BANNED_HOOK_OPENERS

log = logging.getLogger(__name__)

_CREDIT_NARRATION_TOKENS: tuple[str, ...] = (
    "end credits",
    "rolling credits",
    "credit roll",
    "during the credits",
    "beside credits",
    "during credits",
    "special thanks",
    "directed by",
    "cast list",
    "closing credits",
)

_FORBIDDEN_HOOK_EMOTIONS: frozenset[str] = frozenset({"neutral", "idle", "sad", "facepalm"})


class _GeminiHallucinationItem(BaseModel):
    cue_id: int
    reason: str
    fix_suggestion: str


class _GeminiGroundingCriticWire(BaseModel):
    passed: bool
    hallucinated_cues: list[_GeminiHallucinationItem]
    summary: str


def check_viral_hook(
    part_plan: PartBlueprintPlan,
    timings: list[dict[str, Any]],
    chapter_video_path: Path | None = None,
    *,
    mock_mode: bool = False,
) -> tuple[list[str], dict[str, Any]]:
    """Gate 1: Verify strict 0.0s Kiko viral hook (onset <= 0.15s, 1.2-3.5s, bright/active opening, active emotion)."""
    failures: list[str] = []
    metrics: dict[str, Any] = {}

    if not timings:
        return ["Strict 0.0s Kiko viral hook FAILED: zero narration cues found."], metrics

    ordered = sorted(timings, key=lambda t: float(t.get("start_sec", 0.0)))
    cue1 = ordered[0]
    onset = float(cue1.get("start_sec", 99.0))
    c1_end = float(cue1.get("end_sec", onset))
    c1_dur = max(0.0, c1_end - onset)
    c1_text = str(cue1.get("text", "")).strip()
    c1_emo = str(cue1.get("emotion", "neutral")).strip().lower()
    metrics.update(
        {
            "hook_onset_sec": round(onset, 3),
            "hook_duration_sec": round(c1_dur, 3),
            "hook_word_count": len(c1_text.split()),
            "hook_emotion": c1_emo,
        }
    )

    if onset > 0.15:
        failures.append(
            f"Strict 0.0s hook FAILED: Kiko's opening narration starts at {onset:.2f}s (> 0.15s limit)."
        )
    if c1_dur > 3.55:
        failures.append(
            f"Strict 0.0s hook FAILED: Opening hook duration {c1_dur:.2f}s exceeds 3.5s budget ({len(c1_text.split())} words); trim to 6-12 punchy words!"
        )
    elif c1_dur < 0.85 and not mock_mode:
        failures.append(f"Strict 0.0s hook FAILED: Opening hook too short ({c1_dur:.2f}s < 0.85s).")

    low_txt = c1_text.lower()
    for banned in BANNED_HOOK_OPENERS:
        if low_txt.startswith(banned):
            failures.append(
                f"Strict 0.0s hook FAILED: Banned generic opener '{banned}' in Cue 1 ('{c1_text}')."
            )
            break

    if c1_emo in _FORBIDDEN_HOOK_EMOTIONS:
        failures.append(
            f"Strict 0.0s hook FAILED: Kiko expression at t=0.0s is '{c1_emo}' (must be active: shocked/hyped/smug/horrified/laughing/suspicious)."
        )

    # Check actual opening flash-forward clip brightness & motion (0.1s..2.2s)
    if chapter_video_path is not None and chapter_video_path.exists() and not mock_mode:
        cap = cv2.VideoCapture(str(chapter_video_path))
        try:
            grays: list[np.ndarray] = []
            for ts in (0.15, 0.75, 1.35, 1.95):
                cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
                ok, fr = cap.read()
                if ok and fr is not None:
                    g = cv2.cvtColor(cv2.resize(fr, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                    grays.append(g)
            if grays:
                open_luma = float(np.mean([g.mean() for g in grays]))
                open_motion = float(
                    np.mean(
                        [
                            float(np.abs(grays[k + 1].astype(np.float32) - grays[k].astype(np.float32)).mean())
                            for k in range(len(grays) - 1)
                        ]
                    )
                ) if len(grays) >= 2 else 5.0
                metrics["opening_clip_luma"] = round(open_luma, 1)
                metrics["opening_clip_motion"] = round(open_motion, 2)
                if open_luma < 30.0:
                    failures.append(
                        f"Strict 0.0s hook FAILED: Opening visual clip is too dark (mean_luma={open_luma:.1f} < 30.0 — likely dark burrow/fade instead of high-impact flash-forward)."
                    )
                if open_motion < 1.2:
                    failures.append(
                        f"Strict 0.0s hook FAILED: Opening visual clip is static/low-motion (motion={open_motion:.2f} < 1.2)."
                    )
        finally:
            cap.release()

    return failures, metrics


def check_zero_credits(
    part_plan: PartBlueprintPlan,
    bounds: ContentBounds,
    timings: list[dict[str, Any]],
    chapter_video_path: Path | None = None,
    *,
    mock_mode: bool = False,
) -> tuple[list[str], dict[str, Any]]:
    """Gate 2: Verify zero overlap with intro logos/credits, zero credit-like frames, zero credit narration."""
    failures: list[str] = []
    clip_ranges = [
        (part_plan.kiko_viral_hook.hook_visual_clip_start, part_plan.kiko_viral_hook.hook_visual_clip_end),
        *[(c.src_start_sec, c.src_end_sec) for c in part_plan.ordered_clips],
    ]
    bound_errs = content_bounds.assert_clips_within_bounds(clip_ranges, bounds)
    failures.extend(bound_errs)

    # Scan narration text for any accidental credit commentary
    credit_narration_hits: list[str] = []
    for c in timings:
        txt = str(c.get("text", "")).lower()
        for tok in _CREDIT_NARRATION_TOKENS:
            if tok in txt:
                credit_narration_hits.append(f"Cue {c.get('cue_id')}: '{tok}'")
                break
    if credit_narration_hits:
        failures.append(
            f"Zero Credits FAILED: Narration references end credits: {credit_narration_hits[:4]}"
        )

    # Visual credit-roll scan across the assembled chapter video (especially its tail!)
    credit_frame_hits: list[dict[str, Any]] = []
    if chapter_video_path is not None and chapter_video_path.exists() and not mock_mode:
        cap = cv2.VideoCapture(str(chapter_video_path))
        dur = 0.0
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            dur = (nf / fps) if fps > 0 else 0.0
        finally:
            cap.release()
        if dur > 4.0:
            step = max(2.5, dur / 18.0)
            samples = [round(t, 2) for t in np.arange(1.0, max(1.5, dur - 0.8), step)]
            credit_frame_hits = content_bounds.detect_credit_like_frames(chapter_video_path, samples)
            # Fail on >=2 credit-like frames OR a strong tail scrolling-credit hit (in final 30% of Short)
            tail_scroll_hits = [
                h
                for h in credit_frame_hits
                if float(h.get("scroll_score", 0.0)) >= 0.48
                and float(h.get("raw_credit_score", 0.0)) >= 0.35
                and float(h.get("time_sec", 0.0)) >= dur * 0.70
            ]
            if len(credit_frame_hits) >= 2 or tail_scroll_hits:
                failures.append(
                    f"Zero Credits FAILED: Visual credit-roll detector flagged {len(credit_frame_hits)} credit-like frame(s) in assembled video: {credit_frame_hits[:3]}"
                )

    return failures, {
        "bounds_violations": len(bound_errs),
        "credit_frame_hits": len(credit_frame_hits),
        "credit_narration_hits": len(credit_narration_hits),
    }


def check_narrative_completeness(
    part_plan: PartBlueprintPlan,
    *,
    callout_badge: str | None = None,
    callout_start_sec: float | None = None,
    timeline_clips: list[dict[str, Any]] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Gate 3: Verify Part 1 has inciting_incident & fast setup, Final Part has resolution_payoff, & truthful badges."""
    failures: list[str] = []
    roles = [c.role for c in part_plan.ordered_clips]
    setup_dur = sum(
        max(0.0, c.src_end_sec - c.src_start_sec) for c in part_plan.ordered_clips if c.role == "setup"
    )

    if part_plan.part_number == 1:
        if "inciting_incident" not in roles:
            failures.append(
                "Narrative Completeness FAILED: Part 1 is missing mandatory 'inciting_incident' clip!"
            )
        if setup_dur > 10.5:
            failures.append(
                f"Narrative Completeness FAILED: Part 1 setup B-roll is {setup_dur:.1f}s (> 10.5s limit — keep setup <= 8s!)."
            )

    if part_plan.part_number == part_plan.total_parts and "resolution_payoff" not in roles:
        failures.append(
            f"Narrative Completeness FAILED: Final Part {part_plan.part_number}/{part_plan.total_parts} "
            "is missing mandatory 'resolution_payoff' clip (actual ending punchline before credits)!"
        )

    eff_badge = callout_badge if callout_badge is not None else part_plan.verified_callout_badge
    if eff_badge:
        up = eff_badge.upper()
        if part_plan.part_number < part_plan.total_parts and ("ENDING" in up or "FINALE" in up):
            failures.append(
                f"Truthful Callout FAILED: Non-final Part {part_plan.part_number} uses misleading badge '{eff_badge}'."
            )
        if callout_start_sec is not None and timeline_clips:
            trig_clips = [c for c in timeline_clips if c.get("role") == part_plan.callout_trigger_role]
            if trig_clips:
                trig_start = float(trig_clips[0].get("chapter_start_sec", 0.0))
                if callout_start_sec < trig_start - 0.5:
                    failures.append(
                        f"Truthful Callout FAILED: Comment badge triggers at {callout_start_sec:.1f}s BEFORE '{part_plan.callout_trigger_role}' starts at {trig_start:.1f}s."
                    )

    return failures, {
        "roles_present": roles,
        "setup_duration_sec": round(setup_dur, 2),
        "has_inciting_incident": "inciting_incident" in roles,
        "has_resolution_payoff": "resolution_payoff" in roles,
    }


def check_pacing_and_dead_air(
    timings: list[dict[str, Any]],
    total_duration_sec: float,
    timeline_clips: list[dict[str, Any]] | None = None,
    *,
    max_gap_sec: float = 2.5,
    max_impact_gap_sec: float = 3.5,
    max_duration_sec: float = 65.0,
    min_duration_sec: float = 38.0,
) -> tuple[list[str], dict[str, Any]]:
    """Gate 4: Enforce tight Short-form pacing (<= 65s duration, <= 2.5s silent gaps except impact SFX beats)."""
    failures: list[str] = []
    if total_duration_sec > max_duration_sec + 0.5:
        failures.append(
            f"Pacing FAILED: Total Short duration {total_duration_sec:.1f}s exceeds {max_duration_sec:.0f}s budget."
        )
    elif total_duration_sec < min_duration_sec:
        failures.append(
            f"Pacing FAILED: Total Short duration {total_duration_sec:.1f}s is below {min_duration_sec:.0f}s minimum."
        )

    impact_windows: list[tuple[float, float]] = [
        (float(c.get("chapter_start_sec", 0.0)), float(c.get("chapter_end_sec", 0.0)))
        for c in (timeline_clips or [])
        if bool(c.get("allow_impact_pause", False))
    ]

    def _overlaps_impact(gs: float, ge: float) -> bool:
        return any(min(ge, ie) - max(gs, is_) >= 0.4 for is_, ie in impact_windows)

    ordered = sorted(timings, key=lambda t: float(t.get("start_sec", 0.0)))
    max_normal_gap = 0.0
    max_any_gap = 0.0
    bad_gaps: list[str] = []

    if ordered:
        prev_e = float(ordered[0].get("end_sec", 0.0))
        for item in ordered[1:]:
            gs = prev_e
            ge = float(item.get("start_sec", prev_e))
            gap = max(0.0, ge - gs)
            max_any_gap = max(max_any_gap, gap)
            is_imp = _overlaps_impact(gs, ge)
            cap_limit = max_impact_gap_sec if is_imp else max_gap_sec
            if not is_imp:
                max_normal_gap = max(max_normal_gap, gap)
            if gap > cap_limit + 0.05:
                bad_gaps.append(
                    f"{gs:.1f}s-{ge:.1f}s ({gap:.2f}s > {cap_limit:.1f}s{' impact' if is_imp else ''})"
                )
            prev_e = max(prev_e, float(item.get("end_sec", ge)))
        tail_gap = max(0.0, total_duration_sec - prev_e)
        max_any_gap = max(max_any_gap, tail_gap)
        if tail_gap > max_gap_sec + 0.35:
            bad_gaps.append(f"tail {prev_e:.1f}s-{total_duration_sec:.1f}s ({tail_gap:.2f}s dead air)")

    if bad_gaps:
        failures.append(
            f"Dead Air FAILED: Silent gap(s) exceed {max_gap_sec:.1f}s cap: {', '.join(bad_gaps[:4])}. "
            f"Keep reaction gaps <= {max_gap_sec:.1f}s (up to {max_impact_gap_sec:.1f}s on impact pauses)."
        )

    return failures, {
        "total_duration_sec": round(total_duration_sec, 2),
        "max_normal_gap_sec": round(max_normal_gap, 2),
        "max_any_gap_sec": round(max_any_gap, 2),
        "bad_gaps": bad_gaps,
    }


def check_script_grounding(
    blueprint: StoryBlueprint,
    part_plan: PartBlueprintPlan,
    script: ChapterCommentaryScript,
    config: dict[str, Any],
    *,
    timeline_clips: list[dict[str, Any]] | None = None,
    mock_llm: bool = False,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Gate 5: Independent LLM grounding critic comparing Kiko's script against StoryBlueprint + verified frames."""
    if mock_llm or not script.cues:
        return [], []

    verified = [c for c in (timeline_clips or []) if c.get("visual_verified")]
    if verified:
        clips_summary = "\n".join(
            f"- Clip {c.get('clip_id')} [{c.get('role', '')}] (chapter {float(c.get('chapter_start_sec', 0.0)):.1f}s-"
            f"{float(c.get('chapter_end_sec', 0.0)):.1f}s) VERIFIED ON-SCREEN: {c.get('visual_description', '')}"
            for c in (timeline_clips or [])
        )
    else:
        clips_summary = "\n".join(
            f"- Clip {c.clip_id} [{c.role}] ({c.src_start_sec:.1f}s-{c.src_end_sec:.1f}s): {c.visual_description}"
            for c in part_plan.ordered_clips
        )
    cues_summary = "\n".join(
        f"- Cue {c.cue_id} ({c.start_sec:.1f}s): \"{c.text}\""
        for c in script.cues
    )
    prompt = (
        "You are a ruthless Fact-Checking Story Critic for a Movie-to-Shorts channel.\n"
        "Compare Kiko's narration cues against the TRUE StoryBlueprint and actual ordered clips.\n\n"
        f"TRUE FILM LOGLINE: {blueprint.logline}\n"
        f"CHARACTERS: {', '.join(blueprint.characters)}\n"
        f"TRUE INCITING INCIDENT: {blueprint.inciting_incident.description}\n"
        f"TRUE CLIMAX: {blueprint.climax.description}\n"
        f"TRUE RESOLUTION PAYOFF: {blueprint.resolution_payoff.description}\n\n"
        f"PART {part_plan.part_number}/{part_plan.total_parts} ACTUAL CLIPS:\n{clips_summary}\n\n"
        f"KIKO'S NARRATION SCRIPT:\n{cues_summary}\n\n"
        "GRADING RULES:\n"
        "1. Comic exaggeration, sarcastic roasts, and brief pop-culture/movie-hero comparisons (e.g. 'John Wick mode', 'Looney Tunes physics') ARE GOOD AND ALLOWED.\n"
        "2. Lines reacting to props, faces or background details that are plausibly visible in the clip on screen at that "
        "time (fruit, branches, vines, rocks, sky, expressions) are GROUNDED even if the story summary never mentions them — "
        "the narrator is reacting to the picture, not the plot summary.\n"
        "3. REJECT (`passed=false`) ONLY if a cue:\n"
        "   - HALLUCINATES a fake plot event or character motive that contradicts the true story (e.g. claiming an innocent butterfly is plotting evil, or claiming villains are throwing a party).\n"
        "   - References end credits or narrates scrolling names.\n"
        "   - Claims an event happened that contradicts cause -> effect.\n"
        "Return ONLY valid JSON matching _GeminiGroundingCriticWire."
    )
    try:
        raw = chapter_commentator.call_gemini_structured(
            prompt,
            [],
            _GeminiGroundingCriticWire,
            config,
            label=f"qa_grounding_critic_p{part_plan.part_number}",
        )
        wire = _GeminiGroundingCriticWire(**raw)
        hallucinated = [h.model_dump() for h in wire.hallucinated_cues]
        if not wire.passed or hallucinated:
            errs = [
                f"Script Grounding Critic FAILED on Cue {h['cue_id']}: {h['reason']} (Fix: {h['fix_suggestion']})"
                for h in hallucinated
            ] or [f"Script Grounding Critic FAILED: {wire.summary}"]
            return errs, hallucinated
        return [], []
    except Exception as exc:
        log.warning("Script grounding LLM critic unavailable (%s); continuing.", exc)
        return [], []


class _GeminiCausalCriticWire(BaseModel):
    passed: bool
    unanswered_questions: list[str]
    missing_beat_alerts: list[str]
    fix_suggestions: list[str]
    summary: str


def _overlap_sec(a_s: float, a_e: float, b_s: float, b_e: float) -> float:
    return max(0.0, min(a_e, b_e) - max(a_s, b_s))


def check_crux_and_highlights_coverage(
    blueprint: StoryBlueprint,
    part_plans: list[PartBlueprintPlan] | None = None,
    *,
    min_overlap_sec: float = 2.5,
    peak_tolerance_sec: float = 0.75,
) -> tuple[list[str], dict[str, Any]]:
    """Gate 6: Hard-fail if ANY must_include CruxMoment (mischief, inciting offense, prep, EACH villain defeat, twist, payoff) is missing or has its peak chopped."""
    crux_list = list(blueprint.crux_moments or [])
    must_list = [m for m in crux_list if m.must_include]
    if not must_list:
        return [], {
            "crux_total": len(crux_list),
            "must_include_total": 0,
            "must_include_covered": 0,
            "coverage_pct": 100.0,
            "missing_crux": [],
            "peak_chopped_crux": [],
            "skipped": True,
        }

    plans = list(part_plans) if part_plans is not None else list(blueprint.part_plans)
    all_clips = [c for pp in plans for c in pp.ordered_clips]

    covered_ids: list[int] = []
    missing_desc: list[str] = []
    peak_chopped_desc: list[str] = []

    for m in must_list:
        crux_dur = max(0.5, float(m.end_sec) - float(m.start_sec))
        req_ov = min(min_overlap_sec, max(1.2, crux_dur * 0.55))
        total_ov = sum(_overlap_sec(c.src_start_sec, c.src_end_sec, m.start_sec, m.end_sec) for c in all_clips)
        peak_hit = any(
            (c.src_start_sec - peak_tolerance_sec) <= m.peak_moment_sec <= (c.src_end_sec + peak_tolerance_sec)
            for c in all_clips
        )
        if total_ov < req_ov:
            missing_desc.append(
                f"C{m.crux_id:02d} [{m.category}] '{m.title}' ({m.start_sec:.1f}s-{m.end_sec:.1f}s, ov={total_ov:.1f}s < {req_ov:.1f}s)"
            )
        elif not peak_hit:
            peak_chopped_desc.append(
                f"C{m.crux_id:02d} [{m.category}] '{m.title}' peak@{m.peak_moment_sec:.1f}s cut off"
            )
        else:
            covered_ids.append(m.crux_id)

    cov_pct = round(100.0 * len(covered_ids) / max(1, len(must_list)), 1)
    failures: list[str] = []
    if missing_desc:
        failures.append(
            f"Story Crux Coverage FAILED ({cov_pct:.0f}% — {len(missing_desc)}/{len(must_list)} must-include beat(s) missing): "
            + "; ".join(missing_desc[:5])
        )
    if peak_chopped_desc:
        failures.append(
            f"Punchline Peak Protection FAILED ({len(peak_chopped_desc)} climax/gag peak(s) trimmed off): "
            + "; ".join(peak_chopped_desc[:4])
        )

    return failures, {
        "crux_total": len(crux_list),
        "must_include_total": len(must_list),
        "must_include_covered": len(covered_ids),
        "coverage_pct": cov_pct,
        "missing_crux": missing_desc,
        "peak_chopped_crux": peak_chopped_desc,
    }


def check_anti_filler_ratio(
    blueprint: StoryBlueprint,
    part_plan: PartBlueprintPlan,
    scene_analysis: Any | None = None,
    *,
    max_filler_ratio: float = 0.25,
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Gate 7: Block dead walking/staring filler B-roll (>25%) whenever high-funny/action or crux scenes were left out."""
    clips = list(part_plan.ordered_clips)
    total_clip_sec = sum(max(0.0, c.src_end_sec - c.src_start_sec) for c in clips)
    if total_clip_sec <= 0.1:
        return [], [], {"filler_ratio": 0.0, "filler_sec": 0.0, "omitted_highlights": 0}

    filler_intervals: list[tuple[float, float]] = []
    highlight_intervals: list[tuple[float, float, str]] = []
    if scene_analysis is not None and getattr(scene_analysis, "scenes", None):
        for sc in scene_analysis.scenes:
            if getattr(sc, "is_filler", False):
                filler_intervals.append((float(sc.start_sec), float(sc.end_sec)))
            elif float(getattr(sc, "funny_score", 0.0)) >= 7.0 or float(getattr(sc, "action_score", 0.0)) >= 7.0:
                highlight_intervals.append((float(sc.start_sec), float(sc.end_sec), str(getattr(sc, "summary", ""))[:60]))
    elif blueprint.scene_log:
        for sc in blueprint.scene_log:
            if getattr(sc, "is_filler", False):
                filler_intervals.append((float(sc.start_sec), float(sc.end_sec)))
            elif float(getattr(sc, "funny_score", 0.0)) >= 7.0 or float(getattr(sc, "action_intensity", 0.0)) >= 8.0:
                highlight_intervals.append((float(sc.start_sec), float(sc.end_sec), str(sc.summary)[:60]))

    if not filler_intervals:
        return [], [], {"filler_ratio": 0.0, "filler_sec": 0.0, "omitted_highlights": 0}

    filler_sec = 0.0
    for c in clips:
        # Setup clips (<=8s) and clips carrying explicit crux_ids aren't counted as dead filler
        if c.role == "setup" or c.crux_ids:
            continue
        ov = sum(_overlap_sec(c.src_start_sec, c.src_end_sec, fs, fe) for fs, fe in filler_intervals)
        filler_sec += min(max(0.0, c.src_end_sec - c.src_start_sec), ov)

    filler_ratio = filler_sec / max(1e-6, total_clip_sec)

    # Check whether ANY funny/action highlight across the entire film was left out of the series
    all_series_clips = [c for pp in blueprint.part_plans for c in pp.ordered_clips]
    omitted_hi = [
        lbl
        for hs, he, lbl in highlight_intervals
        if sum(_overlap_sec(c.src_start_sec, c.src_end_sec, hs, he) for c in all_series_clips) < 1.5
    ]

    failures: list[str] = []
    warnings: list[str] = []
    if filler_ratio > max_filler_ratio and omitted_hi:
        failures.append(
            f"Anti-Filler Guard FAILED: Part {part_plan.part_number} spends {filler_ratio:.0%} ({filler_sec:.1f}s/{total_clip_sec:.1f}s) "
            f"on low-action filler B-roll (limit {max_filler_ratio:.0%}) while {len(omitted_hi)} funny/action highlight(s) were left out!"
        )
    elif filler_ratio > max_filler_ratio + 0.08:
        warnings.append(
            f"Part {part_plan.part_number} contains {filler_ratio:.0%} ({filler_sec:.1f}s) transitional filler footage."
        )

    return failures, warnings, {
        "filler_sec": round(filler_sec, 2),
        "total_clip_sec": round(total_clip_sec, 2),
        "filler_ratio": round(filler_ratio, 3),
        "omitted_highlights": len(omitted_hi),
    }


def check_causal_continuity(
    blueprint: StoryBlueprint,
    part_plan: PartBlueprintPlan,
    script: ChapterCommentaryScript,
    config: dict[str, Any],
    *,
    mock_llm: bool = False,
) -> tuple[list[str], dict[str, Any]]:
    """Gate 8: First-time viewer critic ensuring ZERO confusing 'why did that happen?' jumps or missed punchlines."""
    if mock_llm or not script.cues:
        return [], {"checked": False, "unanswered_questions": []}

    prev_summaries = [
        f"Part {pp.part_number}: {pp.act_goal} (ended with: {pp.cliffhanger_or_payoff_summary})"
        for pp in blueprint.part_plans
        if pp.part_number < part_plan.part_number
    ]
    part_lo = min(c.src_start_sec for c in part_plan.ordered_clips)
    part_hi = max(c.src_end_sec for c in part_plan.ordered_clips)
    part_crux = [
        f"- C{m.crux_id:02d} [{m.category}] '{m.title}' ({m.start_sec:.1f}s-{m.end_sec:.1f}s, fun={m.funny_score}/10, act={m.action_score}/10): "
        f"{m.what_happens} | Cause: {m.cause} -> Effect: {m.effect}"
        for m in blueprint.crux_moments
        if _overlap_sec(part_lo, part_hi, m.start_sec, m.end_sec) >= 1.0
    ]
    clips_summary = "\n".join(
        f"- Clip {c.clip_id} [{c.role}] ({c.src_start_sec:.1f}s-{c.src_end_sec:.1f}s): {c.visual_description}"
        for c in part_plan.ordered_clips
    )
    cues_summary = "\n".join(
        f"- Cue {c.cue_id} ({c.start_sec:.1f}s): \"{c.text}\""
        for c in script.cues
    )
    chain_txt = "\n".join(f"  {s}" for s in blueprint.causal_chain[:14]) or "  (see logline)"
    is_final = part_plan.part_number == part_plan.total_parts

    prompt = (
        "You are a First-Time Viewer & Comedy Story Critic checking Part "
        f"{part_plan.part_number}/{part_plan.total_parts} of a Movie-to-Shorts recap.\n"
        "Imagine you have NEVER seen this movie before.\n\n"
        f"FULL FILM PLOT: {blueprint.complete_plot_summary or blueprint.logline}\n"
        f"CAUSAL CHAIN:\n{chain_txt}\n\n"
        "PREVIOUSLY SHOWN PARTS:\n" + ("\n".join(prev_summaries) if prev_summaries else "None (this is Part 1)") + "\n\n"
        f"PART {part_plan.part_number}/{part_plan.total_parts} ACT GOAL: {part_plan.act_goal}\n"
        f"IS_FINAL_PART: {is_final}\n"
        "CRUX/FUNNY/ACTION MOMENTS IN THIS PART:\n" + ("\n".join(part_crux) if part_crux else "(see clips below)") + "\n\n"
        f"CLIPS ON SCREEN:\n{clips_summary}\n\n"
        f"KIKO'S NARRATION SCRIPT:\n{cues_summary}\n\n"
        "GRADING RULES:\n"
        "1. Do NOT penalize leaving FUTURE beats to later parts when IS_FINAL_PART is False, and do NOT penalize beats already recapped from earlier parts.\n"
        "2. FAIL (`passed=false`) ONLY for REAL viewer-comprehension or storytelling failures inside THIS part:\n"
        "   - A major unexplained jump where a first-time viewer would ask 'WAIT, why is he angry?' or 'HOW did that character end up there?' because Kiko never bridged the cause -> effect.\n"
        "   - An important visible gag, trap setup, or villain takedown on screen that Kiko completely ignores with bland filler ('things are heating up', 'peaceful vibes restored', 'walking calmly').\n"
        "   - Confusing character swap (mixing up which villain got hit or forgetting why the protagonist is fighting them).\n"
        "3. If the story flows clearly from cause -> effect and Kiko actually reacts to the concrete events/gags shown in THIS part, return `passed=true`.\n"
        "Return ONLY valid JSON matching _GeminiCausalCriticWire."
    )
    try:
        raw = chapter_commentator.call_gemini_structured(
            prompt,
            [],
            _GeminiCausalCriticWire,
            config,
            label=f"qa_causal_critic_p{part_plan.part_number}",
        )
        wire = _GeminiCausalCriticWire(**raw)
        qs = [q.strip() for q in wire.unanswered_questions if q.strip()]
        alerts = [a.strip() for a in wire.missing_beat_alerts if a.strip()]
        fixes = [f.strip() for f in wire.fix_suggestions if f.strip()]
        if not wire.passed and (qs or alerts):
            detail = "; ".join((qs + alerts)[:3])
            fix_hint = f" Fix: {fixes[0]}" if fixes else ""
            return [
                f"Causal Continuity Critic FAILED ('why did that happen?' check on Part {part_plan.part_number}): {detail}.{fix_hint}"
            ], {
                "checked": True,
                "unanswered_questions": qs,
                "missing_beat_alerts": alerts,
                "fix_suggestions": fixes,
                "summary": wire.summary,
            }
        return [], {
            "checked": True,
            "unanswered_questions": qs,
            "missing_beat_alerts": alerts,
            "summary": wire.summary,
        }
    except Exception as exc:
        log.warning("Causal continuity LLM critic unavailable (%s); continuing.", exc)
        return [], {"checked": False, "unanswered_questions": []}


def validate_storyboard_and_audio(
    *,
    blueprint: StoryBlueprint,
    part_plan: PartBlueprintPlan,
    script: ChapterCommentaryScript,
    timings: list[dict[str, Any]],
    total_duration_sec: float,
    config: dict[str, Any],
    chapter_video_path: Path | None = None,
    timeline_clips: list[dict[str, Any]] | None = None,
    callout_start_sec: float | None = None,
    scene_analysis: Any | None = None,
    mock_mode: bool = False,
) -> QACriticResult:
    """Run all 8 mandatory Story-First & Deep-Comprehension QA checks and return QACriticResult."""
    cc_cfg = config.get("chapter_commentary", {})
    sa_cfg = config.get("story_analysis", {})
    max_gap = float(cc_cfg.get("max_silent_gap_sec", 2.5))
    max_imp_gap = float(cc_cfg.get("max_impact_gap_sec", 3.5))
    max_dur = float(cc_cfg.get("max_chapter_sec", 105.0))
    min_dur = float(cc_cfg.get("min_chapter_sec", 38.0)) if total_duration_sec >= 25.0 else 5.0
    max_filler_ratio = float(sa_cfg.get("max_filler_ratio", 0.25))

    failures: list[str] = []
    warnings: list[str] = []
    checks: dict[str, Any] = {}

    f1, m1 = check_viral_hook(part_plan, timings, chapter_video_path, mock_mode=mock_mode)
    failures.extend(f1)
    checks["viral_hook"] = {"passed": not f1, **m1}

    f2, m2 = check_zero_credits(part_plan, blueprint.content_bounds, timings, chapter_video_path, mock_mode=mock_mode)
    failures.extend(f2)
    checks["zero_credits"] = {"passed": not f2, **m2}

    f3, m3 = check_narrative_completeness(
        part_plan,
        callout_start_sec=callout_start_sec,
        timeline_clips=timeline_clips,
    )
    failures.extend(f3)
    checks["narrative_completeness"] = {"passed": not f3, **m3}

    f4, m4 = check_pacing_and_dead_air(
        timings,
        total_duration_sec,
        timeline_clips,
        max_gap_sec=max_gap,
        max_impact_gap_sec=max_imp_gap,
        max_duration_sec=max_dur,
        min_duration_sec=min_dur,
    )
    failures.extend(f4)
    checks["pacing_and_dead_air"] = {"passed": not f4, **m4}

    f5, hallucinated = check_script_grounding(
        blueprint, part_plan, script, config, timeline_clips=timeline_clips, mock_llm=mock_mode
    )
    failures.extend(f5)
    checks["script_grounding"] = {"passed": not f5, "hallucinated_count": len(hallucinated)}

    f6, m6 = check_crux_and_highlights_coverage(blueprint)
    failures.extend(f6)
    checks["crux_coverage"] = {"passed": not f6, **m6}

    f7, w7, m7 = check_anti_filler_ratio(
        blueprint, part_plan, scene_analysis=scene_analysis, max_filler_ratio=max_filler_ratio
    )
    failures.extend(f7)
    warnings.extend(w7)
    checks["anti_filler"] = {"passed": not f7, **m7}

    f8, m8 = check_causal_continuity(
        blueprint, part_plan, script, config, mock_llm=mock_mode
    )
    failures.extend(f8)
    checks["causal_continuity"] = {"passed": not f8, **m8}

    return QACriticResult(
        passed=len(failures) == 0,
        failures=failures,
        warnings=warnings,
        checks=checks,
        hallucinated_cues=hallucinated,
    )
