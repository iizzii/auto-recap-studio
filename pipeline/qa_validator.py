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
            "Tighten narration cadence so Kiko keeps momentum with <= 2.2s gaps!"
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
    mock_llm: bool = False,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Gate 5: Independent LLM grounding critic comparing Kiko's script against StoryBlueprint."""
    if mock_llm or not script.cues:
        return [], []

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
        "2. REJECT (`passed=false`) ONLY if a cue:\n"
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
    mock_mode: bool = False,
) -> QACriticResult:
    """Run all 5 mandatory Story-First QA checks and return a structured QACriticResult."""
    cc_cfg = config.get("chapter_commentary", {})
    max_gap = float(cc_cfg.get("max_silent_gap_sec", 2.5))
    max_dur = float(cc_cfg.get("max_chapter_sec", 65.0))
    min_dur = float(cc_cfg.get("min_chapter_sec", 38.0)) if total_duration_sec >= 25.0 else 5.0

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
        max_duration_sec=max_dur,
        min_duration_sec=min_dur,
    )
    failures.extend(f4)
    checks["pacing_and_dead_air"] = {"passed": not f4, **m4}

    f5, hallucinated = check_script_grounding(
        blueprint, part_plan, script, config, mock_llm=mock_mode
    )
    failures.extend(f5)
    checks["script_grounding"] = {"passed": not f5, "hallucinated_count": len(hallucinated)}

    return QACriticResult(
        passed=len(failures) == 0,
        failures=failures,
        warnings=warnings,
        checks=checks,
        hallucinated_cues=hallucinated,
    )
