"""Story-First Full-Movie Narrative Extractor & Multi-Part Continuity Planner.

Step A: Segments the entire movie strictly inside ContentBounds [story_start_sec, story_end_sec],
measures per-scene brightness & motion, renders labeled contact sheets, and generates a dense
chronological visual + dialogue scene log covering the ENTIRE movie (works equally well on
dialogue-free films like Big Buck Bunny and dialogue-heavy films).

Step B & C: Extracts a unified StoryBlueprint (logline, characters, setup, mandatory inciting_incident,
rising_action, turning_point_cliffhanger, climax, mandatory resolution_payoff) and plans ALL parts
in a single continuity manifest with mandatory 0.0s Kiko viral flash-forward hooks and tight 45-60s pacing.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel

from pipeline import chapter_commentator, content_bounds
from pipeline.models import (
    ContentBounds,
    KikoViralHook,
    PartBlueprintPlan,
    PlannedClip,
    SceneEntry,
    StoryBeatRole,
    StoryBlueprint,
)

log = logging.getLogger(__name__)

_BLUEPRINT_PROMPT = Path(__file__).resolve().parent.parent / "prompts" / "story_blueprint_planner.txt"

BANNED_HOOK_OPENERS: tuple[str, ...] = (
    "hey guys",
    "welcome back",
    "today we're watching",
    "today we are watching",
    "today we're checking",
    "in this movie",
    "in this film",
    "let's check out",
    "let's dive in",
    "what's up guys",
    "so basically",
    "hello everyone",
)


# Plain-type wire schemas for google-genai constrained JSON output
class _GeminiSceneDescItem(BaseModel):
    scene_id: int
    summary: str
    characters: list[str]
    action_intensity: int


class _GeminiSceneLogBatch(BaseModel):
    scenes: list[_GeminiSceneDescItem]


class _GeminiHookWire(BaseModel):
    hook_text: str
    hook_visual_clip_start: float
    hook_visual_clip_end: float
    kiko_emotion_state: str
    hook_duration_sec: float


class _GeminiBeatRoleWire(BaseModel):
    role: str
    start_sec: float
    end_sec: float
    description: str
    emotional_tone: str


class _GeminiPlannedClipWire(BaseModel):
    clip_id: int
    role: str
    src_start_sec: float
    src_end_sec: float
    visual_description: str
    story_purpose: str
    allow_impact_pause: bool


class _GeminiPartPlanWire(BaseModel):
    part_number: int
    total_parts: int
    top_headline: str
    act_goal: str
    kiko_viral_hook: _GeminiHookWire
    ordered_clips: list[_GeminiPlannedClipWire]
    cliffhanger_or_payoff_summary: str
    verified_callout_badge: str
    callout_trigger_role: str


class _GeminiStoryBlueprintWire(BaseModel):
    genre: Literal["comedy", "horror_comedy", "action_scifi", "emotional_drama"]
    logline: str
    characters: list[str]
    setup: _GeminiBeatRoleWire
    inciting_incident: _GeminiBeatRoleWire
    rising_action: list[_GeminiBeatRoleWire]
    turning_point_cliffhanger: _GeminiBeatRoleWire
    climax: _GeminiBeatRoleWire
    resolution_payoff: _GeminiBeatRoleWire
    part_plans: list[_GeminiPartPlanWire]


def _normalize_role(raw: str) -> str:
    val = str(raw or "rising_action").strip().lower().replace("-", "_").replace(" ", "_")
    valid = {
        "hook_flash_forward",
        "setup",
        "inciting_incident",
        "rising_action",
        "turning_point_cliffhanger",
        "climax",
        "resolution_payoff",
    }
    if val in valid:
        return val
    if "hook" in val:
        return "hook_flash_forward"
    if "setup" in val or "intro" in val:
        return "setup"
    if "incit" in val or "trigger" in val:
        return "inciting_incident"
    if "cliff" in val or "turn" in val:
        return "turning_point_cliffhanger"
    if "climax" in val or "final_battle" in val:
        return "climax"
    if "resol" in val or "payoff" in val or "ending" in val or "twist" in val:
        return "resolution_payoff"
    return "rising_action"


def _segment_bounded_scenes(
    video_path: Path,
    bounds: ContentBounds,
    *,
    raw_cuts: list[float] | None = None,
    min_scene_sec: float = 4.0,
    max_scene_sec: float = 15.0,
    max_scenes: int = 44,
) -> list[tuple[float, float]]:
    """Build dense chronological scene intervals strictly inside [bounds.story_start_sec, bounds.story_end_sec]."""
    lo = float(bounds.story_start_sec)
    hi = float(bounds.story_end_sec)
    span = max(2.0, hi - lo)
    if span <= min_scene_sec * 1.5:
        return [(round(lo, 2), round(hi, 2))]

    cuts = [lo]
    if raw_cuts:
        for c in sorted(raw_cuts):
            if lo + 1.0 < c < hi - 1.0:
                cuts.append(float(c))
    cuts.append(hi)

    # Merge ultra-short scenes (< min_scene_sec)
    merged: list[tuple[float, float]] = []
    cur_s = cuts[0]
    for nxt in cuts[1:]:
        if nxt - cur_s < min_scene_sec and nxt < hi:
            continue
        merged.append((cur_s, nxt))
        cur_s = nxt
    if not merged:
        merged = [(lo, hi)]
    elif merged[-1][1] < hi - 0.5:
        merged[-1] = (merged[-1][0], hi)

    # Split overly long continuous shots (> max_scene_sec) so silent action beats are never missed
    eff_max = max(max_scene_sec, span / float(max(8, max_scenes - 4)))
    dense: list[tuple[float, float]] = []
    for s, e in merged:
        dur = e - s
        if dur > eff_max:
            n_sub = max(2, int(round(dur / eff_max)))
            step = dur / n_sub
            for k in range(n_sub):
                dense.append((round(s + k * step, 2), round(min(e, s + (k + 1) * step), 2)))
        else:
            dense.append((round(s, 2), round(e, 2)))

    # Cap total scenes while keeping uniform coverage
    while len(dense) > max_scenes:
        # Merge shortest adjacent pair
        best_i = min(range(len(dense) - 1), key=lambda i: (dense[i + 1][1] - dense[i][0]))
        dense[best_i] = (dense[best_i][0], dense[best_i + 1][1])
        dense.pop(best_i + 1)
    return dense


def _measure_scene_visual_metrics(
    video_path: Path,
    intervals: list[tuple[float, float]],
    dialogue_segments: list[dict[str, Any]],
) -> list[SceneEntry]:
    """Sample brightness (mean_luma) and motion energy per scene interval via OpenCV."""
    entries: list[SceneEntry] = []
    cap = cv2.VideoCapture(str(video_path))
    try:
        for idx, (s, e) in enumerate(intervals, start=1):
            dur = max(0.5, e - s)
            t_samples = [s + dur * 0.2, s + dur * 0.5, s + dur * 0.8]
            grays: list[np.ndarray] = []
            for ts in t_samples:
                cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
                ok, fr = cap.read()
                if ok and fr is not None:
                    g = cv2.cvtColor(cv2.resize(fr, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                    grays.append(g)
            mean_luma = float(np.mean([g.mean() for g in grays])) if grays else 80.0
            diffs = [
                float(np.abs(grays[k + 1].astype(np.float32) - grays[k].astype(np.float32)).mean())
                for k in range(len(grays) - 1)
            ]
            motion = float(np.mean(diffs)) if diffs else 4.0

            dlg_bits = [
                str(d.get("text", "")).strip()
                for d in dialogue_segments
                if float(d.get("end", 0.0)) > s and float(d.get("start", 0.0)) < e and str(d.get("text", "")).strip()
            ]
            entries.append(
                SceneEntry(
                    scene_id=idx,
                    start_sec=round(s, 2),
                    end_sec=round(e, 2),
                    summary=f"Scene {idx} ({s:.1f}s-{e:.1f}s)",
                    characters=[],
                    action_intensity=round(min(10.0, max(1.0, motion * 0.45)), 1),
                    mean_luma=round(mean_luma, 1),
                    motion_score=round(motion, 2),
                    dialogue_excerpt=" ".join(dlg_bits)[:220],
                )
            )
    finally:
        cap.release()
    return entries


def _render_scene_log_sheets(
    video_path: Path,
    scenes: list[SceneEntry],
    out_dir: Path,
    *,
    tiles_per_page: int = 24,
) -> list[tuple[Path, list[SceneEntry]]]:
    """Render labeled contact sheet pages (1 representative midpoint frame per SceneEntry)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = 4
    tile_w, tile_h = 320, 180
    pages: list[tuple[Path, list[SceneEntry]]] = []
    cap = cv2.VideoCapture(str(video_path))
    try:
        for page_idx, offset in enumerate(range(0, len(scenes), tiles_per_page), start=1):
            batch = scenes[offset : offset + tiles_per_page]
            rows = max(1, (len(batch) + cols - 1) // cols)
            canvas = Image.new("RGB", (cols * tile_w, rows * tile_h), (12, 12, 12))
            draw = ImageDraw.Draw(canvas)
            for idx, sc in enumerate(batch):
                mid_t = 0.5 * (sc.start_sec + sc.end_sec)
                cap.set(cv2.CAP_PROP_POS_MSEC, mid_t * 1000.0)
                ok, fr = cap.read()
                r, c = divmod(idx, cols)
                x0, y0 = c * tile_w, r * tile_h
                if ok and fr is not None:
                    rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
                    tile = Image.fromarray(rgb).resize((tile_w, tile_h), Image.Resampling.LANCZOS)
                    canvas.paste(tile, (x0, y0))
                sm, ss = divmod(int(round(sc.start_sec)), 60)
                em, es = divmod(int(round(sc.end_sec)), 60)
                lbl = f"S{sc.scene_id:02d} {sm:02d}:{ss:02d}-{em:02d}:{es:02d}"
                draw.rectangle([x0 + 4, y0 + 4, x0 + 168, y0 + 24], fill=(0, 0, 0))
                draw.text((x0 + 8, y0 + 6), lbl, fill=(255, 224, 60))
            out_jpg = out_dir / f"scene_log_page{page_idx}.jpg"
            canvas.save(out_jpg, format="JPEG", quality=85)
            pages.append((out_jpg, batch))
    finally:
        cap.release()
    return pages


def build_dense_scene_log(
    video_path: Path,
    bounds: ContentBounds,
    work_dir: Path,
    config: dict[str, Any],
    *,
    dialogue_segments: list[dict[str, Any]] | None = None,
    raw_scene_cuts: list[float] | None = None,
    work_title: str = "",
    mock_llm: bool = False,
) -> list[SceneEntry]:
    """Step A: Segment bounded story into dense scenes & generate grounded visual synopsis for EVERY scene."""
    dlg = dialogue_segments or []
    intervals = _segment_bounded_scenes(video_path, bounds, raw_cuts=raw_scene_cuts)
    scenes = _measure_scene_visual_metrics(video_path, intervals, dlg)

    if mock_llm or not scenes:
        for i, sc in enumerate(scenes):
            frac = i / max(1, len(scenes) - 1)
            if frac < 0.15:
                sc.summary = f"Protagonist peacefully wakes up and enjoys the forest ({sc.start_sec:.1f}s-{sc.end_sec:.1f}s)."
            elif frac < 0.35:
                sc.summary = f"Antagonists ambush the protagonist and destroy his prized possession ({sc.start_sec:.1f}s-{sc.end_sec:.1f}s)."
                sc.action_intensity = 8.5
            elif frac < 0.65:
                sc.summary = f"Protagonist snaps and engineers clever traps to turn the tables ({sc.start_sec:.1f}s-{sc.end_sec:.1f}s)."
                sc.action_intensity = 8.0
            elif frac < 0.88:
                sc.summary = f"Peak showdown as the traps launch the villains one by one ({sc.start_sec:.1f}s-{sc.end_sec:.1f}s)."
                sc.action_intensity = 9.5
            else:
                sc.summary = f"Final comedic twist payoff resolving the conflict before credits ({sc.start_sec:.1f}s-{sc.end_sec:.1f}s)."
                sc.action_intensity = 8.0
            sc.characters = ["Protagonist", "Villains"]
        return scenes

    pages = _render_scene_log_sheets(video_path, scenes, work_dir / "scene_sheets")
    by_id = {sc.scene_id: sc for sc in scenes}
    for page_idx, (sheet_jpg, batch) in enumerate(pages, start=1):
        listing = "\n".join(
            f"- S{sc.scene_id:02d} [{sc.start_sec:.1f}s-{sc.end_sec:.1f}s]"
            + (f' dialogue="{sc.dialogue_excerpt}"' if sc.dialogue_excerpt else " (no dialogue)")
            for sc in batch
        )
        prompt = (
            f"You are creating an objective, factual visual scene log for '{work_title}' (page {page_idx}/{len(pages)}).\n"
            "Inspect EVERY labeled tile S01..SNN in the contact sheet image.\n"
            "For EACH scene_id below, describe ONLY what is ACTUALLY visible on screen in 1 crisp, concrete sentence:\n"
            "- Name the visible characters/creatures and exact physical action (e.g., who attacks whom, what breaks/dies, what trap triggers, what twist is revealed).\n"
            "- DO NOT speculate or invent motives not visibly shown.\n"
            "- Rate `action_intensity` from 1 (static/dark/sleepy) to 10 (peak impact, attack, trap trigger, dramatic reveal).\n\n"
            f"SCENES ON THIS PAGE:\n{listing}\n\n"
            "Return ONLY valid JSON matching _GeminiSceneLogBatch with one entry per scene_id."
        )
        try:
            raw = chapter_commentator.call_gemini_structured(
                prompt,
                [sheet_jpg],
                _GeminiSceneLogBatch,
                config,
                label=f"scene_log_p{page_idx}",
            )
            batch_out = _GeminiSceneLogBatch(**raw)
            for item in batch_out.scenes:
                target = by_id.get(int(item.scene_id))
                if target is not None:
                    target.summary = str(item.summary).strip() or target.summary
                    target.characters = [str(c).strip() for c in item.characters if str(c).strip()][:5]
                    target.action_intensity = float(max(1, min(10, int(item.action_intensity))))
        except Exception as exc:
            log.warning("Scene log page %d VLM captioning fallback (%s).", page_idx, exc)

    return scenes


def _pick_best_hook_clip_in_range(
    scenes: list[SceneEntry],
    lo: float,
    hi: float,
    bounds: ContentBounds,
    target_dur: float = 2.5,
) -> tuple[float, float]:
    """Select the brightest, highest-action 2.5s visual clip inside [lo, hi] for the 0.0s flash-forward hook."""
    cands = [
        sc
        for sc in scenes
        if sc.end_sec > lo + 0.5 and sc.start_sec < hi - 0.5 and sc.mean_luma >= 35.0
    ]
    if not cands:
        cands = [sc for sc in scenes if sc.mean_luma >= 35.0] or scenes
    if not cands:
        s, e = content_bounds.clamp_range_to_bounds(lo, lo + target_dur, bounds)
        return s, e
    best = max(
        cands,
        key=lambda sc: (
            sc.action_intensity * 2.0
            + min(10.0, sc.motion_score * 0.6)
            + (2.0 if sc.mean_luma >= 55.0 else 0.0)
        ),
    )
    mid = 0.5 * (best.start_sec + best.end_sec)
    s = max(best.start_sec, mid - target_dur * 0.5)
    e = min(best.end_sec, s + target_dur)
    if e - s < 1.8:
        s = max(bounds.story_start_sec, best.start_sec)
        e = min(bounds.story_end_sec, s + target_dur)
    return content_bounds.clamp_range_to_bounds(s, e, bounds)


def _scene_metrics_at(scenes: list[SceneEntry], start_sec: float, end_sec: float) -> tuple[float, float]:
    """Return average (mean_luma, action_intensity) for scenes overlapping [start_sec, end_sec]."""
    ov = [sc for sc in scenes if sc.end_sec > start_sec and sc.start_sec < end_sec]
    if not ov:
        return (80.0, 5.0)
    return (
        float(np.mean([sc.mean_luma for sc in ov])),
        float(np.mean([sc.action_intensity for sc in ov])),
    )


def _clean_hook_text(text: str, part_number: int, work_title: str, inciting_desc: str) -> str:
    """Enforce punchy 6-13 word viral hook with ZERO banned generic openers."""
    clean = " ".join(str(text or "").strip().split())
    low = clean.lower()
    for banned in BANNED_HOOK_OPENERS:
        if low.startswith(banned):
            clean = ""
            break
    words = clean.split()
    if len(words) < 5 or len(words) > 15:
        if part_number == 1:
            return f"They made one huge mistake messing with the wrong hero in {work_title}."[:85]
        short_cause = " ".join(inciting_desc.split()[:5]).rstrip(".,;:")
        if short_cause:
            return f"After {short_cause}, payback is about to get ruthless."
        return "They pushed him way too far—now payback begins."
    return clean


def _sanitize_callout_badge(badge: str | None, part_number: int, total_parts: int) -> str | None:
    """Never allow misleading 'WAIT FOR THE ENDING' on Part 1 or generic spam badges."""
    clean = re.sub(r"[^\x20-\x7E]", "", str(badge or "")).strip().upper()
    if not clean:
        return None
    if part_number < total_parts and ("ENDING" in clean or "FINALE" in clean):
        return None
    if clean in ("WAIT FOR THE ENDING", "WAIT FOR THE TWIST"):
        return None
    return clean[:38]


def sanitize_story_blueprint(
    bp: StoryBlueprint,
    total_parts: int,
    *,
    target_part_sec: float = 50.0,
    max_part_sec: float = 56.0,
    max_setup_sec: float = 8.5,
) -> StoryBlueprint:
    """Hard-clamp every beat/clip inside ContentBounds, verify bright 0.0s hooks, mandatory beats, and 45-60s pacing."""
    bounds = bp.content_bounds
    scenes = bp.scene_log

    def _clamp_beat(b: StoryBeatRole) -> StoryBeatRole:
        s, e = content_bounds.clamp_range_to_bounds(b.start_sec, b.end_sec, bounds)
        return b.model_copy(update={"start_sec": s, "end_sec": e})

    setup = _clamp_beat(bp.setup)
    inciting = _clamp_beat(bp.inciting_incident)
    rising = [_clamp_beat(r) for r in bp.rising_action]
    turning = _clamp_beat(bp.turning_point_cliffhanger)
    climax = _clamp_beat(bp.climax)
    resolution = _clamp_beat(bp.resolution_payoff)

    raw_parts = sorted(bp.part_plans, key=lambda p: p.part_number)[:total_parts]
    clean_parts: list[PartBlueprintPlan] = []
    story_cursor = bounds.story_start_sec

    for idx in range(total_parts):
        p_num = idx + 1
        src_part = raw_parts[idx] if idx < len(raw_parts) else None
        raw_clips = list(src_part.ordered_clips) if src_part else []

        # 1. Hard-clamp and enforce strict chronology across all clips
        clamped_clips: list[PlannedClip] = []
        c_cursor = story_cursor
        for c in sorted(raw_clips, key=lambda x: x.src_start_sec):
            role = _normalize_role(c.role)
            if role == "hook_flash_forward":
                continue  # Hook clip is stored separately in kiko_viral_hook!
            s, e = content_bounds.clamp_range_to_bounds(max(c_cursor, c.src_start_sec), c.src_end_sec, bounds)
            if e - s < 2.0:
                continue
            # Cap slow setup B-roll strictly to <= max_setup_sec
            if role == "setup" and (e - s) > max_setup_sec:
                e = round(s + max_setup_sec, 2)
            clamped_clips.append(
                PlannedClip(
                    clip_id=len(clamped_clips) + 1,
                    role=role,  # type: ignore[arg-type]
                    src_start_sec=s,
                    src_end_sec=e,
                    visual_description=c.visual_description or f"Chronological beat ({s:.1f}s-{e:.1f}s)",
                    story_purpose=c.story_purpose or role,
                    allow_impact_pause=bool(c.allow_impact_pause),
                )
            )
            c_cursor = e

        # 2. Enforce mandatory Part 1 inciting_incident
        if p_num == 1 and not any(c.role == "inciting_incident" for c in clamped_clips):
            inc_s, inc_e = content_bounds.clamp_range_to_bounds(
                inciting.start_sec, min(inciting.end_sec, inciting.start_sec + 14.0), bounds
            )
            clamped_clips.append(
                PlannedClip(
                    clip_id=len(clamped_clips) + 1,
                    role="inciting_incident",
                    src_start_sec=inc_s,
                    src_end_sec=inc_e,
                    visual_description=inciting.description,
                    story_purpose="Mandatory inciting incident triggering the main conflict",
                    allow_impact_pause=False,
                )
            )
            clamped_clips.sort(key=lambda c: c.src_start_sec)
            # Re-resolve any overlap after insertion
            dedup: list[PlannedClip] = []
            for c in clamped_clips:
                if dedup and c.src_start_sec < dedup[-1].src_end_sec:
                    if c.role == "inciting_incident":
                        dedup[-1].src_end_sec = round(max(dedup[-1].src_start_sec + 2.0, c.src_start_sec), 2)
                        if dedup[-1].src_end_sec <= dedup[-1].src_start_sec + 1.5:
                            dedup.pop()
                    else:
                        c.src_start_sec = round(dedup[-1].src_end_sec, 2)
                if c.src_end_sec - c.src_start_sec >= 2.0:
                    dedup.append(c)
            clamped_clips = dedup

        # 3. Enforce mandatory Final Part resolution_payoff (actual ending before credits!)
        if p_num == total_parts and not any(c.role == "resolution_payoff" for c in clamped_clips):
            res_s, res_e = content_bounds.clamp_range_to_bounds(
                max(resolution.start_sec, bounds.story_end_sec - 12.0),
                min(resolution.end_sec, bounds.story_end_sec),
                bounds,
            )
            if clamped_clips and res_s < clamped_clips[-1].src_end_sec:
                clamped_clips[-1].src_end_sec = round(max(clamped_clips[-1].src_start_sec + 2.0, res_s), 2)
            clamped_clips.append(
                PlannedClip(
                    clip_id=len(clamped_clips) + 1,
                    role="resolution_payoff",
                    src_start_sec=res_s,
                    src_end_sec=res_e,
                    visual_description=resolution.description,
                    story_purpose="Mandatory final twist/resolution payoff strictly before credits",
                    allow_impact_pause=False,
                )
            )

        # Fallback if a part somehow ended up empty
        if not clamped_clips:
            span = max(10.0, bounds.story_end_sec - bounds.story_start_sec)
            a_s = bounds.story_start_sec + idx * (span / total_parts)
            a_e = min(bounds.story_end_sec, a_s + min(46.0, span / total_parts))
            s1, e1 = content_bounds.clamp_range_to_bounds(a_s, a_e, bounds)
            clamped_clips = [
                PlannedClip(
                    clip_id=1,
                    role="inciting_incident" if p_num == 1 else "resolution_payoff",
                    src_start_sec=s1,
                    src_end_sec=e1,
                    visual_description=f"Part {p_num} core action sequence",
                    story_purpose=f"Act {p_num} narrative progression",
                )
            ]

        # 4. Enforce tight 45-60s Short budget: cap ordered_clips total duration <= max_part_sec - hook_dur (~53.5s)
        hook_dur_budget = 2.5
        max_clips_dur = max(20.0, max_part_sec - hook_dur_budget)
        # First enforce setup total <= max_setup_sec on Part 1
        setup_total = sum(c.src_end_sec - c.src_start_sec for c in clamped_clips if c.role == "setup")
        if setup_total > max_setup_sec:
            scale_s = max_setup_sec / setup_total
            for c in clamped_clips:
                if c.role == "setup":
                    new_d = max(2.5, round((c.src_end_sec - c.src_start_sec) * scale_s, 2))
                    c.src_end_sec = round(c.src_start_sec + new_d, 2)

        cur_tot = sum(c.src_end_sec - c.src_start_sec for c in clamped_clips)
        if cur_tot > max_clips_dur:
            # Trim non-mandatory / longest clips proportionally while protecting inciting_incident & resolution_payoff!
            protected = {"inciting_incident", "resolution_payoff"}
            for _ in range(15):
                cur_tot = sum(c.src_end_sec - c.src_start_sec for c in clamped_clips)
                if cur_tot <= max_clips_dur:
                    break
                excess = cur_tot - (target_part_sec - hook_dur_budget)
                trimmable = [
                    i
                    for i, c in enumerate(clamped_clips)
                    if (c.src_end_sec - c.src_start_sec) > (5.5 if c.role in protected else 4.0)
                ]
                if not trimmable:
                    break
                non_prot = [i for i in trimmable if clamped_clips[i].role not in protected]
                pick_pool = non_prot or trimmable
                longest_i = max(pick_pool, key=lambda i: clamped_clips[i].src_end_sec - clamped_clips[i].src_start_sec)
                c = clamped_clips[longest_i]
                floor_d = 5.5 if c.role in protected else 4.0
                trim = min(excess, max(0.0, (c.src_end_sec - c.src_start_sec) - floor_d))
                if trim < 0.3:
                    break
                if c.role == "resolution_payoff":
                    c.src_start_sec = round(c.src_start_sec + trim, 2)
                else:
                    c.src_end_sec = round(c.src_end_sec - trim, 2)

        # Renumber clip_ids cleanly
        for new_i, c in enumerate(clamped_clips, start=1):
            c.clip_id = new_i

        # 5. Validate & brighten 0.0s Kiko viral flash-forward hook
        part_lo = clamped_clips[0].src_start_sec
        part_hi = clamped_clips[-1].src_end_sec
        raw_hook = src_part.kiko_viral_hook if src_part else None
        if raw_hook is not None:
            hs, he = content_bounds.clamp_range_to_bounds(
                raw_hook.hook_visual_clip_start, raw_hook.hook_visual_clip_end, bounds
            )
            if not (1.8 <= (he - hs) <= 3.2):
                he = round(min(bounds.story_end_sec, hs + 2.5), 2)
            hluma, hintensity = _scene_metrics_at(scenes, hs, he)
            if hluma < 35.0 or (hintensity < 4.5 and scenes):
                hs, he = _pick_best_hook_clip_in_range(scenes, part_lo, part_hi, bounds, target_dur=2.5)
            hook_text = _clean_hook_text(raw_hook.hook_text, p_num, bp.work_title, inciting.description)
            hook_emo = raw_hook.kiko_emotion_state
            hook_dur = round(max(1.8, min(3.0, he - hs)), 2)
        else:
            hs, he = _pick_best_hook_clip_in_range(scenes, part_lo, part_hi, bounds, target_dur=2.5)
            hook_text = _clean_hook_text("", p_num, bp.work_title, inciting.description)
            hook_emo = "shocked" if p_num == 1 else "hyped"
            hook_dur = round(max(1.8, min(3.0, he - hs)), 2)

        if any(cl in hook_text.lower() for cl in chapter_commentator.BANNED_COMMENTARY_CLICHES):
            hook_text = _clean_hook_text("", p_num, bp.work_title, inciting.description)

        viral_hook = KikoViralHook(
            hook_text=hook_text,
            hook_visual_clip_start=hs,
            hook_visual_clip_end=he,
            kiko_emotion_state=hook_emo,
            hook_duration_sec=hook_dur,
        )

        # 6. Sanitize headline & truthful callout badge (strip any banned AI-slop clichés!)
        raw_head = " ".join(str(src_part.top_headline if src_part else "").strip().upper().split())
        head_has_cliche = any(cl in raw_head.lower() for cl in chapter_commentator.BANNED_COMMENTARY_CLICHES)
        if len(raw_head.split()) < 3 or head_has_cliche:
            raw_head = (
                "THEY MESSED WITH THE WRONG ONE"
                if p_num == 1
                else "PAYBACK JUST GOT RUTHLESS"
            )
        elif len(raw_head.split()) > 6:
            raw_head = " ".join(raw_head.split()[:6])

        badge = _sanitize_callout_badge(
            src_part.verified_callout_badge if src_part else None, p_num, total_parts
        )
        trigger_role = _normalize_role(
            src_part.callout_trigger_role if src_part else ("inciting_incident" if p_num == 1 else "climax")
        )
        if not any(c.role == trigger_role for c in clamped_clips):
            trigger_role = "inciting_incident" if p_num == 1 else clamped_clips[max(0, len(clamped_clips) // 2)].role

        story_cursor = clamped_clips[-1].src_end_sec
        clean_parts.append(
            PartBlueprintPlan(
                part_number=p_num,
                total_parts=total_parts,
                top_headline=raw_head,
                act_goal=(src_part.act_goal if src_part and src_part.act_goal else f"Part {p_num} story arc"),
                kiko_viral_hook=viral_hook,
                ordered_clips=clamped_clips,
                cliffhanger_or_payoff_summary=(
                    src_part.cliffhanger_or_payoff_summary if src_part else ""
                ),
                verified_callout_badge=badge,
                callout_trigger_role=trigger_role,  # type: ignore[arg-type]
            )
        )

    return StoryBlueprint(
        base_slug=bp.base_slug,
        work_title=bp.work_title,
        genre=bp.genre,
        content_bounds=bounds,
        logline=bp.logline,
        characters=bp.characters,
        scene_log=scenes,
        setup=setup,
        inciting_incident=inciting,
        rising_action=rising,
        turning_point_cliffhanger=turning,
        climax=climax,
        resolution_payoff=resolution,
        part_plans=clean_parts,
    )


def _mock_story_blueprint(
    base_slug: str,
    work_title: str,
    bounds: ContentBounds,
    scenes: list[SceneEntry],
    total_parts: int,
) -> StoryBlueprint:
    """Deterministic valid StoryBlueprint for CI/mock_llm tests."""
    lo = bounds.story_start_sec
    hi = bounds.story_end_sec
    span = max(20.0, hi - lo)

    def _pt(f0: float, f1: float) -> tuple[float, float]:
        return content_bounds.clamp_range_to_bounds(lo + span * f0, lo + span * f1, bounds)

    s_s, s_e = _pt(0.0, 0.10)
    i_s, i_e = _pt(0.12, 0.30)
    r1_s, r1_e = _pt(0.32, 0.48)
    t_s, t_e = _pt(0.48, 0.56)
    r2_s, r2_e = _pt(0.56, 0.72)
    c_s, c_e = _pt(0.72, 0.88)
    p_s, p_e = _pt(0.88, 1.00)

    part_plans: list[PartBlueprintPlan] = []
    if total_parts == 1:
        hs, he = _pick_best_hook_clip_in_range(scenes, lo, hi, bounds, 2.5)
        part_plans.append(
            PartBlueprintPlan(
                part_number=1,
                total_parts=1,
                top_headline="THEY MESSED WITH THE WRONG ONE",
                act_goal="Complete arc from setup to final payoff.",
                kiko_viral_hook=KikoViralHook(
                    hook_text="They made one fatal mistake messing with this quiet hero.",
                    hook_visual_clip_start=hs,
                    hook_visual_clip_end=he,
                    kiko_emotion_state="shocked",
                    hook_duration_sec=2.5,
                ),
                ordered_clips=[
                    PlannedClip(clip_id=1, role="setup", src_start_sec=s_s, src_end_sec=min(s_e, s_s + 6.5), visual_description="Hero peacefully enjoying the morning.", story_purpose="Fast setup"),
                    PlannedClip(clip_id=2, role="inciting_incident", src_start_sec=i_s, src_end_sec=min(i_e, i_s + 12.0), visual_description="Bullies ambush hero and ruin his favorite companion.", story_purpose="Inciting incident"),
                    PlannedClip(clip_id=3, role="rising_action", src_start_sec=r1_s, src_end_sec=min(r1_e, r1_s + 10.0), visual_description="Hero snaps and prepares clever traps.", story_purpose="Rising action"),
                    PlannedClip(clip_id=4, role="climax", src_start_sec=c_s, src_end_sec=min(c_e, c_s + 10.0), visual_description="Peak showdown as traps fire.", story_purpose="Climax", allow_impact_pause=True),
                    PlannedClip(clip_id=5, role="resolution_payoff", src_start_sec=p_s, src_end_sec=min(p_e, p_s + 9.0), visual_description="Final comedic twist reveals the villain's fate.", story_purpose="Resolution payoff"),
                ],
                cliffhanger_or_payoff_summary="The final twist delivers poetic justice.",
                verified_callout_badge="WAS HIS REVENGE FAIR?",
                callout_trigger_role="inciting_incident",
            )
        )
    else:
        for k in range(total_parts):
            p_num = k + 1
            if p_num == 1:
                hs, he = _pick_best_hook_clip_in_range(scenes, i_s, t_e, bounds, 2.5)
                clips = [
                    PlannedClip(clip_id=1, role="setup", src_start_sec=s_s, src_end_sec=min(s_e, s_s + 7.0), visual_description="Hero peacefully enjoys the morning.", story_purpose="Fast setup"),
                    PlannedClip(clip_id=2, role="inciting_incident", src_start_sec=i_s, src_end_sec=min(i_e, i_s + 16.0), visual_description="Bullies ambush hero and destroy what he loves.", story_purpose="Inciting incident"),
                    PlannedClip(clip_id=3, role="rising_action", src_start_sec=r1_s, src_end_sec=min(r1_e, r1_s + 14.0), visual_description="Hero finally snaps and starts building traps.", story_purpose="Escalation"),
                    PlannedClip(clip_id=4, role="turning_point_cliffhanger", src_start_sec=t_s, src_end_sec=min(t_e, t_s + 10.0), visual_description="The first trap is armed and the hunt begins.", story_purpose="Cliffhanger"),
                ]
                part_plans.append(
                    PartBlueprintPlan(
                        part_number=1,
                        total_parts=total_parts,
                        top_headline="THEY MESSED WITH THE WRONG HERO",
                        act_goal="Fast setup, inciting incident, and the hero's snap.",
                        kiko_viral_hook=KikoViralHook(
                            hook_text="They made one fatal mistake messing with the wrong hero.",
                            hook_visual_clip_start=hs,
                            hook_visual_clip_end=he,
                            kiko_emotion_state="shocked",
                            hook_duration_sec=2.5,
                        ),
                        ordered_clips=clips,
                        cliffhanger_or_payoff_summary="The hero finishes his traps and steps out for payback.",
                        verified_callout_badge="WOULD YOU FORGIVE THEM?",
                        callout_trigger_role="inciting_incident",
                    )
                )
            elif p_num == total_parts:
                hs, he = _pick_best_hook_clip_in_range(scenes, r2_s, p_e, bounds, 2.5)
                clips = [
                    PlannedClip(clip_id=1, role="rising_action", src_start_sec=r2_s, src_end_sec=min(r2_e, r2_s + 16.0), visual_description="Each villain walks straight into a custom trap.", story_purpose="Villain defeats", allow_impact_pause=True),
                    PlannedClip(clip_id=2, role="climax", src_start_sec=c_s, src_end_sec=min(c_e, c_s + 18.0), visual_description="Peak final showdown with the ringleader.", story_purpose="Climax"),
                    PlannedClip(clip_id=3, role="resolution_payoff", src_start_sec=p_s, src_end_sec=min(p_e, p_s + 12.0), visual_description="Final comedic twist punchline before credits.", story_purpose="Actual ending payoff"),
                ]
                part_plans.append(
                    PartBlueprintPlan(
                        part_number=p_num,
                        total_parts=total_parts,
                        top_headline="PAYBACK JUST GOT RUTHLESS",
                        act_goal="All villain defeats, climax, and final twist payoff.",
                        kiko_viral_hook=KikoViralHook(
                            hook_text="They pushed him too far—now he hunts them down one by one.",
                            hook_visual_clip_start=hs,
                            hook_visual_clip_end=he,
                            kiko_emotion_state="hyped",
                            hook_duration_sec=2.5,
                        ),
                        ordered_clips=clips,
                        cliffhanger_or_payoff_summary="The final twist delivers total karmic payoff.",
                        verified_callout_badge="RATE THAT PAYBACK 1-10",
                        callout_trigger_role="climax",
                    )
                )
            else:
                hs, he = _pick_best_hook_clip_in_range(scenes, r1_s, r2_e, bounds, 2.5)
                part_plans.append(
                    PartBlueprintPlan(
                        part_number=p_num,
                        total_parts=total_parts,
                        top_headline="THE TRAPS START SNAPPING SHUT",
                        act_goal="Mid-series escalation.",
                        kiko_viral_hook=KikoViralHook(
                            hook_text="The traps are armed and the bullies have zero clue.",
                            hook_visual_clip_start=hs,
                            hook_visual_clip_end=he,
                            kiko_emotion_state="smug",
                            hook_duration_sec=2.5,
                        ),
                        ordered_clips=[
                            PlannedClip(clip_id=1, role="rising_action", src_start_sec=r1_e, src_end_sec=min(r2_e, r1_e + 44.0), visual_description="Escalating trap chaos.", story_purpose="Midpoint escalation"),
                        ],
                        cliffhanger_or_payoff_summary="The ringleader faces the hero alone.",
                        verified_callout_badge="WHO WINS THIS FIGHT?",
                        callout_trigger_role="rising_action",
                    )
                )

    raw_bp = StoryBlueprint(
        base_slug=base_slug,
        work_title=work_title,
        genre="comedy",
        content_bounds=bounds,
        logline=f"A peaceful hero snaps after bullies cross the line in {work_title} and springs clever payback.",
        characters=["Hero", "Bully Leader", "Sidekicks"],
        scene_log=scenes,
        setup=StoryBeatRole(role="setup", start_sec=s_s, end_sec=s_e, description="Hero enjoys peaceful morning.", emotional_tone="calm"),
        inciting_incident=StoryBeatRole(role="inciting_incident", start_sec=i_s, end_sec=i_e, description="Bullies ambush hero and destroy what he loves.", emotional_tone="shocked"),
        rising_action=[
            StoryBeatRole(role="rising_action", start_sec=r1_s, end_sec=r1_e, description="Hero crafts traps.", emotional_tone="scheming"),
            StoryBeatRole(role="rising_action", start_sec=r2_s, end_sec=r2_e, description="Villains fall into traps.", emotional_tone="funny"),
        ],
        turning_point_cliffhanger=StoryBeatRole(role="turning_point_cliffhanger", start_sec=t_s, end_sec=t_e, description="Traps armed, revenge begins.", emotional_tone="tense"),
        climax=StoryBeatRole(role="climax", start_sec=c_s, end_sec=c_e, description="Final showdown with ringleader.", emotional_tone="hyped"),
        resolution_payoff=StoryBeatRole(role="resolution_payoff", start_sec=p_s, end_sec=p_e, description="Final comedic twist punchline before credits.", emotional_tone="smug"),
        part_plans=part_plans,
    )
    return sanitize_story_blueprint(raw_bp, total_parts)


def build_or_load_story_blueprint(
    source_path: Path,
    bounds: ContentBounds,
    total_parts: int,
    base_slug: str,
    work_title: str,
    project_dir: Path,
    work_dir: Path,
    config: dict[str, Any],
    *,
    dialogue_segments: list[dict[str, Any]] | None = None,
    raw_scene_cuts: list[float] | None = None,
    mock_llm: bool = False,
    force: bool = False,
) -> StoryBlueprint:
    """Build or load cached Story-First narrative blueprint + unified multi-part continuity manifest."""
    bp_path = project_dir / "story_blueprint.json"
    if bp_path.exists() and not force:
        try:
            loaded = StoryBlueprint(**json.loads(bp_path.read_text(encoding="utf-8")))
            if len(loaded.part_plans) == total_parts:
                log.info("Loaded cached StoryBlueprint from %s (%d parts).", bp_path, total_parts)
                return loaded
        except Exception as exc:
            log.warning("Cached %s invalid (%s); regenerating StoryBlueprint.", bp_path, exc)

    scenes = build_dense_scene_log(
        source_path,
        bounds,
        work_dir,
        config,
        dialogue_segments=dialogue_segments,
        raw_scene_cuts=raw_scene_cuts,
        work_title=work_title,
        mock_llm=mock_llm,
    )

    if mock_llm:
        bp = _mock_story_blueprint(base_slug, work_title, bounds, scenes, total_parts)
    else:
        prompt_tmpl = _BLUEPRINT_PROMPT.read_text(encoding="utf-8") if _BLUEPRINT_PROMPT.exists() else ""
        prompt_tmpl = prompt_tmpl.replace("{TOTAL_PARTS}", str(total_parts))
        scene_log_txt = "\n".join(
            f"- S{sc.scene_id:02d} [{sc.start_sec:.1f}s-{sc.end_sec:.1f}s] "
            f"(luma={sc.mean_luma:.0f}, action={sc.action_intensity:.0f}/10): {sc.summary}"
            + (f' | dialogue="{sc.dialogue_excerpt}"' if sc.dialogue_excerpt else "")
            for sc in scenes
        )
        meta = (
            f"WORK_TITLE: {work_title}\n"
            f"BASE_SLUG: {base_slug}\n"
            f"TOTAL_PARTS: {total_parts}\n"
            f"STORY_START_SEC: {bounds.story_start_sec:.1f}\n"
            f"STORY_END_SEC: {bounds.story_end_sec:.1f} (HARD CLAMP — credits start after this!)\n"
            f"USABLE_STORY_DURATION_SEC: {bounds.story_end_sec - bounds.story_start_sec:.1f}\n\n"
            f"COMPLETE CHRONOLOGICAL SCENE LOG ({len(scenes)} scenes covering 100% of story):\n"
            f"{scene_log_txt}"
        )

        best_bp: StoryBlueprint | None = None
        feedback = ""
        for attempt in range(1, 3):
            raw = chapter_commentator.call_gemini_structured(
                f"{prompt_tmpl}\n\n{meta}{feedback}",
                [],
                _GeminiStoryBlueprintWire,
                config,
                label=f"story_blueprint_{base_slug}_a{attempt}",
            )
            try:
                wire = _GeminiStoryBlueprintWire(**raw)
                part_plans_obj = [
                    PartBlueprintPlan(
                        part_number=int(pp.part_number),
                        total_parts=total_parts,
                        top_headline=pp.top_headline,
                        act_goal=pp.act_goal,
                        kiko_viral_hook=KikoViralHook(
                            hook_text=pp.kiko_viral_hook.hook_text,
                            hook_visual_clip_start=float(pp.kiko_viral_hook.hook_visual_clip_start),
                            hook_visual_clip_end=float(pp.kiko_viral_hook.hook_visual_clip_end),
                            kiko_emotion_state=pp.kiko_viral_hook.kiko_emotion_state,  # type: ignore[arg-type]
                            hook_duration_sec=float(pp.kiko_viral_hook.hook_duration_sec),
                        ),
                        ordered_clips=[
                            PlannedClip(
                                clip_id=int(cl.clip_id),
                                role=_normalize_role(cl.role),  # type: ignore[arg-type]
                                src_start_sec=float(cl.src_start_sec),
                                src_end_sec=float(cl.src_end_sec),
                                visual_description=cl.visual_description,
                                story_purpose=cl.story_purpose,
                                allow_impact_pause=bool(cl.allow_impact_pause),
                            )
                            for cl in pp.ordered_clips
                        ],
                        cliffhanger_or_payoff_summary=pp.cliffhanger_or_payoff_summary,
                        verified_callout_badge=pp.verified_callout_badge or None,
                        callout_trigger_role=_normalize_role(pp.callout_trigger_role),  # type: ignore[arg-type]
                    )
                    for pp in wire.part_plans
                ]
                cand_bp = StoryBlueprint(
                    base_slug=base_slug,
                    work_title=work_title,
                    genre=wire.genre,
                    content_bounds=bounds,
                    logline=wire.logline,
                    characters=wire.characters,
                    scene_log=scenes,
                    setup=StoryBeatRole(
                        role="setup",
                        start_sec=wire.setup.start_sec,
                        end_sec=wire.setup.end_sec,
                        description=wire.setup.description,
                        emotional_tone=wire.setup.emotional_tone,
                    ),
                    inciting_incident=StoryBeatRole(
                        role="inciting_incident",
                        start_sec=wire.inciting_incident.start_sec,
                        end_sec=wire.inciting_incident.end_sec,
                        description=wire.inciting_incident.description,
                        emotional_tone=wire.inciting_incident.emotional_tone,
                    ),
                    rising_action=[
                        StoryBeatRole(
                            role="rising_action",
                            start_sec=r.start_sec,
                            end_sec=r.end_sec,
                            description=r.description,
                            emotional_tone=r.emotional_tone,
                        )
                        for r in wire.rising_action
                    ],
                    turning_point_cliffhanger=StoryBeatRole(
                        role="turning_point_cliffhanger",
                        start_sec=wire.turning_point_cliffhanger.start_sec,
                        end_sec=wire.turning_point_cliffhanger.end_sec,
                        description=wire.turning_point_cliffhanger.description,
                        emotional_tone=wire.turning_point_cliffhanger.emotional_tone,
                    ),
                    climax=StoryBeatRole(
                        role="climax",
                        start_sec=wire.climax.start_sec,
                        end_sec=wire.climax.end_sec,
                        description=wire.climax.description,
                        emotional_tone=wire.climax.emotional_tone,
                    ),
                    resolution_payoff=StoryBeatRole(
                        role="resolution_payoff",
                        start_sec=wire.resolution_payoff.start_sec,
                        end_sec=wire.resolution_payoff.end_sec,
                        description=wire.resolution_payoff.description,
                        emotional_tone=wire.resolution_payoff.emotional_tone,
                    ),
                    part_plans=part_plans_obj,
                )
                best_bp = cand_bp
                # Check raw quality before sanitizing
                issues: list[str] = []
                if len(cand_bp.part_plans) != total_parts:
                    issues.append(f"Expected {total_parts} part_plans, got {len(cand_bp.part_plans)}.")
                p1 = cand_bp.part_plans[0]
                if not any(c.role == "inciting_incident" for c in p1.ordered_clips):
                    issues.append("Part 1 ordered_clips is missing mandatory inciting_incident!")
                pf = cand_bp.part_plans[-1]
                if not any(c.role == "resolution_payoff" for c in pf.ordered_clips):
                    issues.append("Final part ordered_clips is missing mandatory resolution_payoff!")
                if not issues or attempt == 2:
                    break
                feedback = "\n\nFIX THESE STRUCTURAL ISSUES:\n- " + "\n- ".join(issues)
            except Exception as exc:
                log.warning("StoryBlueprint attempt %d/2 schema error (%s).", attempt, exc)
                if attempt == 2 and best_bp is None:
                    best_bp = _mock_story_blueprint(base_slug, work_title, bounds, scenes, total_parts)
                feedback = f"\n\nPrevious JSON was invalid ({exc}). Ensure all timestamps are within [{bounds.story_start_sec:.1f}, {bounds.story_end_sec:.1f}]."

        assert best_bp is not None
        bp = sanitize_story_blueprint(best_bp, total_parts)

    project_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    bp_path.write_text(bp.model_dump_json(indent=2) + "\n", encoding="utf-8")
    (work_dir / "story_blueprint.json").write_text(bp.model_dump_json(indent=2) + "\n", encoding="utf-8")
    log.info(
        "StoryBlueprint finalized for '%s' (%d scenes, %d parts, logline='%s').",
        base_slug,
        len(bp.scene_log),
        len(bp.part_plans),
        bp.logline[:90],
    )
    return bp
