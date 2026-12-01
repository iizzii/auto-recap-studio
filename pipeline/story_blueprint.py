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

from pipeline import chapter_commentator, content_bounds, scene_analyzer, story_analyzer
from pipeline.models import (
    ContentBounds,
    CruxMoment,
    KikoViralHook,
    PartBlueprintPlan,
    PlannedClip,
    SceneAnalysisReport,
    SceneEntry,
    StoryAnalysis,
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
    crux_ids: list[int]
    peak_moment_sec: float
    funny_score: int
    action_score: int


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
    if any(tok in val for tok in ("prep", "trap", "craft", "build", "train", "plan", "mischief", "defeat", "gag")):
        return "rising_action"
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


def _crux_category_to_role(cat: str) -> str:
    if cat == "setup":
        return "setup"
    if cat == "inciting_offense":
        return "inciting_incident"
    if cat == "emotional_turn":
        return "turning_point_cliffhanger"
    if cat == "climax":
        return "climax"
    if cat in {"resolution_payoff", "post_credits_gag"}:
        return "resolution_payoff"
    return "rising_action"


def _overlap_sec(a_s: float, a_e: float, b_s: float, b_e: float) -> float:
    return max(0.0, min(a_e, b_e) - max(a_s, b_s))


def _thematic_part_label(part_number: int, total_parts: int) -> str:
    """Return the unmistakable punchy main theme/act label for Part `part_number`/`total_parts`."""
    if total_parts <= 1:
        return "COMPLETE ARC: Setup -> Conflict -> Preparation -> Payback/Climax -> Final Twist"
    if total_parts == 2:
        return (
            "PART 1 MAIN EVENT — PROVOCATION, FRUSTRATION & PREPARATION "
            "(antagonists' nuisance/mischief -> inciting offense -> hero snaps -> FULL trap/plan prep!)"
            if part_number == 1
            else "PART 2 MAIN EVENT — FULL PAYBACK, TRAPS/TRICKS & TWIST ENDING "
            "(ALL villain takedowns one by one -> peak climax chase -> final twist/resolution payoff!)"
        )
    if total_parts == 3:
        if part_number == 1:
            return "PART 1 MAIN EVENT — SETUP, NUISANCE & THE SNAP (mischief -> inciting offense -> hero snaps!)"
        if part_number == 2:
            return "PART 2 MAIN EVENT — PREPARATION & FIRST PAYBACK WAVE (full trap/plan crafting -> early takedowns!)"
        return "PART 3 MAIN EVENT — FINAL SHOWDOWN & TWIST ENDING (final boss climax -> resolution twist payoff!)"
    labels_4 = {
        1: "PART 1 MAIN EVENT — SETUP, NUISANCE & INCITING OFFENSE",
        2: "PART 2 MAIN EVENT — EMOTIONAL TURN & FULL PREPARATION/PLAN",
        3: "PART 3 MAIN EVENT — ESCALATION, TRAPS & SIDEKICK TAKEDOWNS",
    }
    return labels_4.get(part_number, "PART 4 MAIN EVENT — FINAL CLIMAX & TWIST ENDING")


def _weight_balance_crux(ordered: list[CruxMoment], n: int) -> list[list[CruxMoment]]:
    """Fallback balanced chronological partition when a film lacks distinct prep/defeat categories."""
    weights = [
        max(3.0, min(12.0, float(m.recommended_min_sec if m.recommended_min_sec else (m.end_sec - m.start_sec))))
        for m in ordered
    ]
    target_w = sum(weights) / float(n)
    buckets: list[list[CruxMoment]] = [[] for _ in range(n)]
    cur_part = 0
    cur_w = 0.0
    for idx, (m, w) in enumerate(zip(ordered, weights)):
        remaining_items = len(ordered) - idx
        remaining_parts = n - cur_part
        if cur_part < n - 1 and (
            m.category == "resolution_payoff"
            or (cur_w >= target_w * 0.88 and buckets[cur_part] and remaining_items >= remaining_parts)
        ):
            cur_part += 1
            cur_w = 0.0
        buckets[cur_part].append(m)
        cur_w += w
    return buckets


def _partition_crux_across_parts(
    crux_moments: list[CruxMoment],
    total_parts: int,
) -> list[list[CruxMoment]]:
    """Split crux_moments on SEMANTIC STORY-ARC boundaries so EVERY Short has one punchy main theme!

    - 2 parts: Part 1 = setup + mischief + inciting offense + snap + ALL preparation_setup;
               Part 2 = ALL villain_defeat + payoff action/gags + climax + twist_reveal + resolution_payoff.
    - 3 parts: Part 1 = setup + mischief + inciting offense + emotional_turn;
               Part 2 = preparation_setup + early villain_defeats / mid escalation;
               Part 3 = final takedown (if >=3) + climax + twist_reveal + resolution_payoff.
    - 4 parts: (1) setup+mischief+inciting, (2) turn+prep, (3) defeats/mid-action, (4) climax+twist+payoff.
    Falls back cleanly to weight-balanced chronological splitting if any semantic bucket is empty.
    """
    n = max(1, int(total_parts))
    ordered = sorted(crux_moments, key=lambda m: (m.start_sec, m.peak_moment_sec))
    if not ordered or n == 1:
        return [ordered] + [[] for _ in range(n - 1)]

    if n == 2:
        act1_cats = {"setup", "antagonist_mischief", "inciting_offense", "emotional_turn", "preparation_setup"}
        act2_cats = {"villain_defeat", "climax", "resolution_payoff", "post_credits_gag"}
        # Exact chronological boundary: right AFTER the last setup/mischief/offense/turn/prep BEFORE the first takedown/climax!
        first_act2_idx = next((i for i, m in enumerate(ordered) if m.category in act2_cats), None)
        last_prep_idx: int | None = None
        for i, m in enumerate(ordered):
            if first_act2_idx is not None and i >= first_act2_idx:
                break
            if m.category in act1_cats:
                last_prep_idx = i
        split_idx: int | None = None
        if last_prep_idx is not None and first_act2_idx is not None and last_prep_idx < first_act2_idx:
            # Prefer cutting right after preparation_setup (keeping bridging gags before revenge inside Part 1)
            prep_indices = [i for i in range(first_act2_idx) if ordered[i].category == "preparation_setup"]
            split_idx = (prep_indices[-1] + 1) if prep_indices else (last_prep_idx + 1)
        elif first_act2_idx is not None and 0 < first_act2_idx < len(ordered):
            split_idx = first_act2_idx
        elif last_prep_idx is not None and 0 <= last_prep_idx < len(ordered) - 1:
            split_idx = last_prep_idx + 1
        if split_idx is not None and 0 < split_idx < len(ordered):
            return [ordered[:split_idx], ordered[split_idx:]]
        return _weight_balance_crux(ordered, 2)

    if n == 3 and len(ordered) >= 3:
        p1_cats = {"setup", "antagonist_mischief", "inciting_offense", "emotional_turn"}
        p3_cats = {"climax", "resolution_payoff", "post_credits_gag"}
        # Cut 1: right after emotional_turn (or inciting_offense) before preparation_setup / first defeat
        first_post_p1 = next(
            (i for i, m in enumerate(ordered) if m.category in {"preparation_setup", "villain_defeat", "climax"}),
            None,
        )
        p1_end = None
        if first_post_p1 is not None and first_post_p1 > 0:
            p1_hits = [i for i in range(first_post_p1) if ordered[i].category in p1_cats]
            p1_end = (p1_hits[-1] + 1) if p1_hits else first_post_p1
        # Cut 2: right before climax (or final villain_defeat if >= 3 separate villain defeats and no separate climax before it)
        defeat_idxs = [i for i, m in enumerate(ordered) if m.category == "villain_defeat"]
        first_climax = next((i for i, m in enumerate(ordered) if m.category in p3_cats), None)
        p2_end = first_climax
        if len(defeat_idxs) >= 3 and (p2_end is None or defeat_idxs[-1] < p2_end):
            p2_end = defeat_idxs[-1]
        if p1_end is not None and p2_end is not None and 0 < p1_end < p2_end < len(ordered):
            return [ordered[:p1_end], ordered[p1_end:p2_end], ordered[p2_end:]]
        return _weight_balance_crux(ordered, 3)

    if n == 4 and len(ordered) >= 4:
        c1 = next((i for i, m in enumerate(ordered) if m.category in {"emotional_turn", "preparation_setup"}), None)
        c2 = next((i for i, m in enumerate(ordered) if m.category in {"villain_defeat", "action_setpiece"} and (c1 is None or i > c1)), None)
        c3 = next((i for i, m in enumerate(ordered) if m.category in {"climax", "resolution_payoff"}), None)
        if c1 is not None and c2 is not None and c3 is not None and 0 < c1 < c2 < c3 < len(ordered):
            return [ordered[:c1], ordered[c1:c2], ordered[c2:c3], ordered[c3:]]

    return _weight_balance_crux(ordered, n)


def _missing_must_include_crux(
    crux_moments: list[CruxMoment],
    part_plans: list[PartBlueprintPlan],
    *,
    min_overlap_sec: float = 2.5,
    peak_tolerance_sec: float = 0.65,
) -> list[CruxMoment]:
    """Return every must_include CruxMoment missing sufficient overlap or having its peak cut off."""
    all_clips = [c for pp in part_plans for c in pp.ordered_clips]
    missing: list[CruxMoment] = []
    for m in sorted(crux_moments, key=lambda x: (x.start_sec, x.peak_moment_sec)):
        if not m.must_include:
            continue
        crux_dur = max(0.5, float(m.end_sec) - float(m.start_sec))
        req_ov = min(min_overlap_sec, max(1.2, crux_dur * 0.55))
        tot_ov = sum(_overlap_sec(c.src_start_sec, c.src_end_sec, m.start_sec, m.end_sec) for c in all_clips)
        peak_ok = any(
            (c.src_start_sec - peak_tolerance_sec) <= m.peak_moment_sec <= (c.src_end_sec + peak_tolerance_sec)
            for c in all_clips
        )
        if tot_ov < req_ov or not peak_ok:
            missing.append(m)
    return missing


def _tag_clips_with_crux_metadata(
    clips: list[PlannedClip],
    crux_moments: list[CruxMoment],
) -> None:
    """Populate crux_ids, peak_moment_sec, funny_score, and action_score on every overlapping clip."""
    if not crux_moments:
        return
    for c in clips:
        hits = [m for m in crux_moments if _overlap_sec(c.src_start_sec, c.src_end_sec, m.start_sec, m.end_sec) >= 0.8]
        if not hits:
            continue
        c.crux_ids = sorted(set(c.crux_ids + [m.crux_id for m in hits]))
        top = max(hits, key=lambda m: (m.must_include, m.importance_score + m.funny_score + m.action_score))
        if (
            c.peak_moment_sec is None or not (c.src_start_sec <= c.peak_moment_sec <= c.src_end_sec)
        ) and (c.src_start_sec <= top.peak_moment_sec <= c.src_end_sec):
            c.peak_moment_sec = round(float(top.peak_moment_sec), 2)
        c.funny_score = max(float(c.funny_score), float(max(m.funny_score for m in hits)))
        c.action_score = max(float(c.action_score), float(max(m.action_score for m in hits)))


def _trim_clip_preserving_peak(clip: PlannedClip, trim_sec: float, floor_sec: float) -> bool:
    """Trim up to `trim_sec` from `clip` AWAY from `peak_moment_sec` so slapstick impacts & twists are NEVER chopped!"""
    cur_dur = clip.src_end_sec - clip.src_start_sec
    avail = max(0.0, cur_dur - floor_sec)
    amt = min(trim_sec, avail)
    if amt < 0.25:
        return False

    pk = clip.peak_moment_sec
    if pk is not None and clip.src_start_sec <= pk <= clip.src_end_sec:
        pre_slack = max(0.0, (pk - clip.src_start_sec) - 1.8)
        post_slack = max(0.0, (clip.src_end_sec - pk) - 2.8)
        if pre_slack + post_slack >= 0.25:
            take_pre = min(pre_slack, amt * (0.80 if clip.role == "resolution_payoff" else 0.75))
            rem = amt - take_pre
            take_post = min(post_slack, rem)
            rem -= take_post
            if rem > 0.05:
                extra_pre = min(max(0.0, pre_slack - take_pre), rem)
                take_pre += extra_pre
            if take_pre + take_post >= 0.25:
                clip.src_start_sec = round(clip.src_start_sec + take_pre, 2)
                clip.src_end_sec = round(clip.src_end_sec - take_post, 2)
                return True
        # Tightly centered around peak — shrink proportionally keeping peak safely inside!
        pre_max = max(0.0, (pk - clip.src_start_sec) - 0.6)
        post_max = max(0.0, (clip.src_end_sec - pk) - 0.6)
        if pre_max + post_max < 0.25:
            return False
        ratio_pre = pre_max / (pre_max + post_max)
        take_pre = min(pre_max, amt * ratio_pre)
        take_post = min(post_max, amt - take_pre)
        clip.src_start_sec = round(clip.src_start_sec + take_pre, 2)
        clip.src_end_sec = round(clip.src_end_sec - take_post, 2)
        return True

    if clip.role == "resolution_payoff":
        clip.src_start_sec = round(clip.src_start_sec + amt, 2)
    else:
        clip.src_end_sec = round(clip.src_end_sec - amt, 2)
    return True


def _resolve_intra_part_overlaps(clips: list[PlannedClip], protected_ids: set[int]) -> list[PlannedClip]:
    """Ensure strictly chronological non-overlapping clips inside a part, preserving must-include peaks."""
    ordered = sorted(clips, key=lambda c: (c.src_start_sec, c.src_end_sec))
    out: list[PlannedClip] = []
    for c in ordered:
        c_prot = bool(protected_ids.intersection(c.crux_ids)) or c.role in {"inciting_incident", "resolution_payoff"}
        if out and c.src_start_sec < out[-1].src_end_sec:
            prev = out[-1]
            prev_prot = bool(protected_ids.intersection(prev.crux_ids)) or prev.role in {
                "inciting_incident",
                "resolution_payoff",
            }
            if c_prot and not prev_prot:
                prev.src_end_sec = round(c.src_start_sec, 2)
                if prev.src_end_sec - prev.src_start_sec < 1.6:
                    out.pop()
            elif prev_prot and not c_prot:
                c.src_start_sec = round(prev.src_end_sec, 2)
            else:
                # Both protected: split cleanly at midpoint between their peaks (or boundary)
                pk_p = prev.peak_moment_sec if prev.peak_moment_sec is not None else 0.5 * (prev.src_start_sec + prev.src_end_sec)
                pk_c = c.peak_moment_sec if c.peak_moment_sec is not None else 0.5 * (c.src_start_sec + c.src_end_sec)
                split_t = round(0.5 * (pk_p + pk_c), 2) if pk_c > pk_p + 0.4 else round(c.src_start_sec, 2)
                split_t = max(prev.src_start_sec + 1.5, min(c.src_end_sec - 1.5, split_t))
                prev.src_end_sec = round(min(prev.src_end_sec, split_t), 2)
                c.src_start_sec = round(max(c.src_start_sec, prev.src_end_sec), 2)
        if c.src_end_sec - c.src_start_sec >= 1.5:
            out.append(c)
    return out


def _inject_missing_crux_moments(
    part_clips_list: list[list[PlannedClip]],
    crux_moments: list[CruxMoment],
    bounds: ContentBounds,
    filler_intervals: list[tuple[float, float]] | None = None,
) -> int:
    """Deterministically splice ANY missing must_include CruxMoment into its matching chronological part."""
    if not crux_moments or not part_clips_list:
        return 0
    must_ids = {m.crux_id for m in crux_moments if m.must_include}
    if not must_ids:
        return 0

    n_parts = len(part_clips_list)
    buckets = _partition_crux_across_parts(crux_moments, n_parts)
    ideal_part_by_id: dict[int, int] = {}
    for p_idx, b_list in enumerate(buckets):
        for m in b_list:
            ideal_part_by_id[m.crux_id] = p_idx

    injected = 0
    for m in sorted(crux_moments, key=lambda x: (x.start_sec, x.peak_moment_sec)):
        if not m.must_include:
            continue
        all_clips = [c for cl in part_clips_list for c in cl]
        crux_dur = max(0.5, float(m.end_sec) - float(m.start_sec))
        req_ov = min(2.5, max(1.2, crux_dur * 0.55))
        tot_ov = sum(_overlap_sec(c.src_start_sec, c.src_end_sec, m.start_sec, m.end_sec) for c in all_clips)
        peak_ok = any((c.src_start_sec - 0.6) <= m.peak_moment_sec <= (c.src_end_sec + 0.6) for c in all_clips)
        if tot_ov >= req_ov and peak_ok:
            continue

        # Pick chronological & thematic target part so each Short keeps its punchy main event!
        target_idx = ideal_part_by_id.get(m.crux_id, 0)
        if m.category in {"inciting_offense", "antagonist_mischief"} or (
            n_parts == 2 and m.category in {"emotional_turn", "preparation_setup"}
        ):
            target_idx = 0
        elif n_parts == 2 and m.category == "villain_defeat":
            target_idx = 1
        elif m.category in {"resolution_payoff", "post_credits_gag"}:
            target_idx = n_parts - 1
        else:
            # Find part whose timestamp range brackets m.peak_moment_sec
            for p_idx, cl in enumerate(part_clips_list):
                if not cl:
                    continue
                p_lo = cl[0].src_start_sec
                p_hi = cl[-1].src_end_sec
                if p_lo <= m.peak_moment_sec <= p_hi:
                    target_idx = p_idx
                    break
                if m.peak_moment_sec < p_lo:
                    target_idx = max(0, p_idx - 1) if p_idx > 0 else 0
                    break
                target_idx = p_idx

        # Build clip covering setup/trigger -> payoff -> aftermath (payoff-first: aftermath tail is never sacrificed)
        win_len = max(float(m.recommended_min_sec), min(16.0, float(m.end_sec) - float(m.start_sec)))
        post = min(4.5, max(2.8, float(m.end_sec) - float(m.peak_moment_sec)))
        ce = min(float(bounds.story_end_sec), float(m.peak_moment_sec) + post)
        cs = max(float(m.start_sec), ce - win_len)
        if ce < m.peak_moment_sec + 1.4:
            ce = min(float(bounds.story_end_sec), m.peak_moment_sec + 1.5)
            cs = max(float(bounds.story_start_sec), min(cs, ce - win_len))
        cs, ce = content_bounds.clamp_range_to_bounds(cs, ce, bounds)
        if ce - cs < 1.8:
            continue

        role = _crux_category_to_role(m.category)
        new_clip = PlannedClip(
            clip_id=999,
            role=role,  # type: ignore[arg-type]
            src_start_sec=cs,
            src_end_sec=ce,
            visual_description=f"{m.title}: {m.what_happens}"[:260],
            story_purpose=(f"{m.cause} -> {m.effect}" if (m.cause or m.effect) else f"Must-include {m.category}")[:180],
            allow_impact_pause=bool(m.funny_score >= 8 or m.action_score >= 9),
            crux_ids=[m.crux_id],
            peak_moment_sec=round(max(cs, min(ce, float(m.peak_moment_sec))), 2),
            funny_score=float(m.funny_score),
            action_score=float(m.action_score),
        )

        # If a clip in target_idx already overlaps the same crux without reaching its peak, expand it cleanly
        existing_ov = [
            c for c in part_clips_list[target_idx] if _overlap_sec(c.src_start_sec, c.src_end_sec, cs, ce) >= 0.8
        ]
        if existing_ov and m.crux_id in {cid for c in existing_ov for cid in c.crux_ids}:
            ex = existing_ov[0]
            ex.src_start_sec = round(min(ex.src_start_sec, cs), 2)
            ex.src_end_sec = round(max(ex.src_end_sec, ce), 2)
            ex.peak_moment_sec = new_clip.peak_moment_sec
            ex.funny_score = max(ex.funny_score, new_clip.funny_score)
            ex.action_score = max(ex.action_score, new_clip.action_score)
        else:
            part_clips_list[target_idx].append(new_clip)
        part_clips_list[target_idx] = _resolve_intra_part_overlaps(part_clips_list[target_idx], must_ids)
        injected += 1
        log.info(
            "Auto-injected missing MUST_INCLUDE crux C%02d [%s] '%s' [%.1fs-%.1fs, peak=%.1fs] into Part %d/%d.",
            m.crux_id,
            m.category,
            m.title,
            cs,
            ce,
            m.peak_moment_sec,
            target_idx + 1,
            n_parts,
        )

    # Enforce strict cross-part chronology after any injections (re-homing out-of-order boundary clips cleanly)
    for p_idx in range(n_parts - 1):
        cur_l = part_clips_list[p_idx]
        nxt_l = part_clips_list[p_idx + 1]
        if not cur_l or not nxt_l:
            continue
        # Move any clip in cur_l starting strictly after nxt_l[0] into nxt_l if cur_l stays non-empty
        while len(cur_l) > 1 and nxt_l and cur_l[-1].src_start_sec > nxt_l[0].src_start_sec:
            moved = cur_l.pop()
            nxt_l.insert(0, moved)
            nxt_l[:] = _resolve_intra_part_overlaps(nxt_l, must_ids)
        if cur_l and nxt_l and cur_l[-1].src_end_sec > nxt_l[0].src_start_sec:
            c_last = cur_l[-1]
            c_first = nxt_l[0]
            pk_l = c_last.peak_moment_sec if c_last.peak_moment_sec is not None else c_last.src_start_sec
            pk_f = c_first.peak_moment_sec if c_first.peak_moment_sec is not None else c_first.src_end_sec
            split_t = round(0.5 * (pk_l + pk_f), 2) if pk_f > pk_l + 0.4 else round(c_first.src_start_sec, 2)
            split_t = max(c_last.src_start_sec + 1.5, min(c_first.src_end_sec - 1.5, split_t))
            c_last.src_end_sec = round(min(c_last.src_end_sec, split_t), 2)
            c_first.src_start_sec = round(max(c_first.src_start_sec, c_last.src_end_sec), 2)

    # Optionally drop non-crux pure filler clips if a part got crowded
    if filler_intervals:
        for cl in part_clips_list:
            _tag_clips_with_crux_metadata(cl, crux_moments)

    return injected


_PAYOFF_IMPACT_CATEGORIES: frozenset[str] = frozenset(
    {"villain_defeat", "comedy_gag", "action_setpiece", "inciting_offense", "climax"}
)


def _ensure_crux_payoff_coverage(
    clips: list[PlannedClip],
    crux_moments: list[CruxMoment],
    bounds: ContentBounds,
) -> int:
    """Expand the clip holding each must-include crux so it shows the payoff + aftermath (and chain-gag trigger).

    The planner and budget trimming sometimes keep only the trigger of a gag (arrow fired) and cut the punchline
    (log hits the squirrel). This guarantees [peak - lead-in, peak + aftermath] is on screen, never cutting into a
    neighbouring clip by more than it can afford.
    """
    if not clips or not crux_moments:
        return 0
    clips.sort(key=lambda c: c.src_start_sec)
    expanded = 0
    for m in crux_moments:
        if not m.must_include or m.category == "setup":
            continue
        pk = float(m.peak_moment_sec)
        holder_i = next(
            (i for i, c in enumerate(clips) if (c.src_start_sec - 0.6) <= pk <= (c.src_end_sec + 0.6)),
            None,
        )
        if holder_i is None:
            continue
        c = clips[holder_i]
        is_impact = m.category in _PAYOFF_IMPACT_CATEGORIES
        tail = 2.8 if is_impact else 1.8
        need_e = min(float(bounds.story_end_sec), max(pk + tail, min(float(m.end_sec), pk + 4.5)))
        need_s = max(float(bounds.story_start_sec), float(m.start_sec) if is_impact else pk - 2.0, pk - 14.0)
        need_s = min(need_s, pk - 2.0)

        prev_end = clips[holder_i - 1].src_end_sec if holder_i > 0 else float(bounds.story_start_sec)
        new_s = round(max(prev_end, min(c.src_start_sec, need_s)), 2)
        new_e = round(max(c.src_end_sec, need_e), 2)
        if new_s < c.src_start_sec - 0.2 or new_e > c.src_end_sec + 0.2:
            log.info(
                "Payoff coverage: expanding clip [%.1f-%.1fs] -> [%.1f-%.1fs] so crux C%02d '%s' shows its payoff @%.1fs.",
                c.src_start_sec,
                c.src_end_sec,
                new_s,
                new_e,
                m.crux_id,
                m.title,
                pk,
            )
            c.src_start_sec = new_s
            c.src_end_sec = new_e
            c.peak_moment_sec = round(pk, 2)
            if m.crux_id not in c.crux_ids:
                c.crux_ids.append(m.crux_id)
            expanded += 1
            # Push the following clip forward so footage is never repeated
            j = holder_i + 1
            while j < len(clips) and clips[j].src_start_sec < c.src_end_sec:
                nxt = clips[j]
                nxt.src_start_sec = round(c.src_end_sec, 2)
                if nxt.src_end_sec - nxt.src_start_sec < 1.5:
                    clips.pop(j)
                    continue
                if nxt.peak_moment_sec is not None and nxt.peak_moment_sec < nxt.src_start_sec:
                    nxt.peak_moment_sec = round(nxt.src_start_sec, 2)
                j += 1
    return expanded


def sanitize_story_blueprint(
    bp: StoryBlueprint,
    total_parts: int,
    *,
    target_part_sec: float = 50.0,
    max_part_sec: float = 56.0,
    max_setup_sec: float = 8.5,
    filler_intervals: list[tuple[float, float]] | None = None,
) -> StoryBlueprint:
    """Hard-clamp every beat/clip inside ContentBounds, protect ALL must_include crux moments & peaks, and enforce pacing."""
    bounds = bp.content_bounds
    scenes = bp.scene_log
    crux_moments = list(bp.crux_moments or [])
    must_ids = {m.crux_id for m in crux_moments if m.must_include}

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
    part_clips_list: list[list[PlannedClip]] = []
    story_cursor = bounds.story_start_sec

    # Phase 1: Hard-clamp & enforce chronology across all parts
    for idx in range(total_parts):
        p_num = idx + 1
        src_part = raw_parts[idx] if idx < len(raw_parts) else None
        raw_clips = list(src_part.ordered_clips) if src_part else []

        clamped_clips: list[PlannedClip] = []
        c_cursor = story_cursor
        for c in sorted(raw_clips, key=lambda x: x.src_start_sec):
            role = _normalize_role(c.role)
            if role == "hook_flash_forward":
                continue  # Hook clip is stored separately in kiko_viral_hook!
            s, e = content_bounds.clamp_range_to_bounds(max(c_cursor, c.src_start_sec), c.src_end_sec, bounds)
            if e - s < 1.8:
                continue
            if role == "setup" and (e - s) > max_setup_sec:
                e = round(s + max_setup_sec, 2)
            pk = c.peak_moment_sec
            if pk is not None and not (s <= pk <= e):
                pk = round(max(s, min(e, float(pk))), 2)
            clamped_clips.append(
                PlannedClip(
                    clip_id=len(clamped_clips) + 1,
                    role=role,  # type: ignore[arg-type]
                    src_start_sec=s,
                    src_end_sec=e,
                    visual_description=c.visual_description or f"Chronological beat ({s:.1f}s-{e:.1f}s)",
                    story_purpose=c.story_purpose or role,
                    allow_impact_pause=bool(c.allow_impact_pause),
                    crux_ids=list(c.crux_ids),
                    peak_moment_sec=pk,
                    funny_score=float(c.funny_score),
                    action_score=float(c.action_score),
                )
            )
            c_cursor = e

        # Enforce mandatory Part 1 inciting_incident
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
            clamped_clips = _resolve_intra_part_overlaps(clamped_clips, must_ids)

        # Enforce mandatory Final Part resolution_payoff (actual ending before credits!)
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

        _tag_clips_with_crux_metadata(clamped_clips, crux_moments)
        story_cursor = clamped_clips[-1].src_end_sec
        part_clips_list.append(clamped_clips)

    # Phase 2: Auto-inject ANY missing must_include CruxMoment across the series!
    eff_filler = list(filler_intervals or [])
    if not eff_filler and scenes:
        eff_filler = [(float(sc.start_sec), float(sc.end_sec)) for sc in scenes if getattr(sc, "is_filler", False)]
    if crux_moments:
        _inject_missing_crux_moments(part_clips_list, crux_moments, bounds, filler_intervals=eff_filler)

    # Phase 3: Enforce budget with PEAK-PRESERVING trimming (drop filler FIRST, NEVER chop punchline peak!)
    hook_dur_budget = 2.5
    max_clips_dur = max(20.0, max_part_sec - hook_dur_budget)
    clean_parts: list[PartBlueprintPlan] = []

    for idx in range(total_parts):
        p_num = idx + 1
        src_part = raw_parts[idx] if idx < len(raw_parts) else None
        clamped_clips = part_clips_list[idx]
        _tag_clips_with_crux_metadata(clamped_clips, crux_moments)

        # Cap setup total <= max_setup_sec on Part 1 (including any non-crux pre-conflict clips mislabeled rising_action!)
        if p_num == 1 and crux_moments:
            first_conflict = next((m for m in crux_moments if m.category != "setup"), None)
            if first_conflict is not None and len(clamped_clips) > 2:
                # Drop pure non-crux slow intro clips strictly before the first real conflict/mischief beat
                clamped_clips = [
                    c
                    for c in clamped_clips
                    if not (
                        c.src_end_sec <= first_conflict.start_sec + 0.5
                        and not c.crux_ids
                        and c.role != "inciting_incident"
                    )
                ] or clamped_clips
                for c in clamped_clips:
                    if c.src_end_sec <= first_conflict.start_sec + 0.5 and c.role == "rising_action":
                        c.role = "setup"
                    elif c.src_start_sec >= first_conflict.start_sec - 0.5 and c.role == "setup":
                        # Mid-story beats (e.g. butterfly bonding or trap prep after conflict starts) are rising_action, NOT intro B-roll!
                        c.role = "rising_action"
        setup_total = sum(c.src_end_sec - c.src_start_sec for c in clamped_clips if c.role == "setup")
        if setup_total > max_setup_sec:
            scale_s = max_setup_sec / setup_total
            for c in clamped_clips:
                if c.role == "setup":
                    cur_d = c.src_end_sec - c.src_start_sec
                    target_d = max(2.5, round(cur_d * scale_s, 2))
                    trim_amt = cur_d - target_d
                    if trim_amt >= 0.25 and not _trim_clip_preserving_peak(c, trim_amt, 2.5):
                        c.src_end_sec = round(c.src_start_sec + target_d, 2)

        def _is_pure_filler(cl: PlannedClip) -> bool:
            if cl.crux_ids or cl.role in {"setup", "inciting_incident", "resolution_payoff", "climax"}:
                return False
            if not eff_filler:
                return False
            ov = sum(_overlap_sec(cl.src_start_sec, cl.src_end_sec, fs, fe) for fs, fe in eff_filler)
            return ov >= 0.55 * max(0.5, cl.src_end_sec - cl.src_start_sec)

        # Drop pure dead-filler clips whenever total duration exceeds target budget (or filler > 25%)
        cur_tot = sum(c.src_end_sec - c.src_start_sec for c in clamped_clips)
        while len(clamped_clips) > 2 and cur_tot > (target_part_sec - hook_dur_budget):
            filler_idxs = [i for i, c in enumerate(clamped_clips) if _is_pure_filler(c)]
            if not filler_idxs:
                break
            drop_i = max(filler_idxs, key=lambda i: clamped_clips[i].src_end_sec - clamped_clips[i].src_start_sec)
            clamped_clips.pop(drop_i)
            cur_tot = sum(c.src_end_sec - c.src_start_sec for c in clamped_clips)

        # Peak-preserving trim if still above max_clips_dur
        if cur_tot > max_clips_dur:
            protected_roles = {"inciting_incident", "resolution_payoff"}
            for _ in range(28):
                cur_tot = sum(c.src_end_sec - c.src_start_sec for c in clamped_clips)
                if cur_tot <= max_clips_dur:
                    break
                excess = cur_tot - (target_part_sec - hook_dur_budget)
                if excess <= 0.25:
                    excess = cur_tot - max_clips_dur
                # Tier 1: non-crux non-protected clips; Tier 2: protected/crux clips trimmed AWAY from peak
                tier1 = [
                    i
                    for i, c in enumerate(clamped_clips)
                    if (c.role not in protected_roles and not must_ids.intersection(c.crux_ids))
                    and (c.src_end_sec - c.src_start_sec) > 3.6
                ]
                tier2 = [
                    i
                    for i, c in enumerate(clamped_clips)
                    if (c.src_end_sec - c.src_start_sec) > (5.2 if c.role in protected_roles else 3.8)
                ]
                pool = tier1 or tier2
                if not pool:
                    break
                # Sort by lowest comedy/action value & longest duration first
                pool.sort(
                    key=lambda i: (
                        clamped_clips[i].src_end_sec - clamped_clips[i].src_start_sec,
                        -(clamped_clips[i].funny_score + clamped_clips[i].action_score) * 0.2,
                    ),
                    reverse=True,
                )
                trimmed_any = False
                for pick_i in pool:
                    c = clamped_clips[pick_i]
                    floor_d = 5.2 if c.role in protected_roles else (3.8 if must_ids.intersection(c.crux_ids) else 3.6)
                    if _trim_clip_preserving_peak(c, min(excess, max(1.0, (c.src_end_sec - c.src_start_sec) - floor_d)), floor_d):
                        trimmed_any = True
                        break
                if not trimmed_any:
                    break

        # Final part: the ending payoff clip must be long enough to actually show the twist (never a 0.5s sliver!)
        if p_num == total_parts and clamped_clips:
            res_idx = max(
                (i for i, c in enumerate(clamped_clips) if c.role == "resolution_payoff"),
                default=None,
            )
            if res_idx is not None:
                rc = clamped_clips[res_idx]
                if rc.src_end_sec - rc.src_start_sec < 6.0:
                    prev_end = clamped_clips[res_idx - 1].src_end_sec if res_idx > 0 else float(bounds.story_start_sec)
                    new_e = round(min(float(bounds.story_end_sec), max(rc.src_end_sec, rc.src_start_sec + 9.0)), 2)
                    new_s = round(max(prev_end, min(rc.src_start_sec, new_e - 9.0)), 2)
                    log.info(
                        "Expanding collapsed final resolution_payoff clip [%.1f-%.1fs] -> [%.1f-%.1fs].",
                        rc.src_start_sec,
                        rc.src_end_sec,
                        new_s,
                        new_e,
                    )
                    rc.src_start_sec, rc.src_end_sec = new_s, new_e
                    if rc.peak_moment_sec is None or not (new_s <= rc.peak_moment_sec <= new_e):
                        rc.peak_moment_sec = round(new_s + 0.6 * (new_e - new_s), 2)

        # Final guard: every must-include crux clip must show its payoff hit + aftermath (never trimmed away!)
        if crux_moments:
            _ensure_crux_payoff_coverage(clamped_clips, crux_moments, bounds)

        # Renumber clip_ids cleanly
        for new_i, c in enumerate(clamped_clips, start=1):
            c.clip_id = new_i

        # Validate & brighten 0.0s Kiko viral flash-forward hook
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

        raw_head = " ".join(str(src_part.top_headline if src_part else "").strip().upper().split())
        head_has_cliche = any(cl in raw_head.lower() for cl in chapter_commentator.BANNED_COMMENTARY_CLICHES)
        if len(raw_head.split()) < 3 or head_has_cliche:
            raw_head = (
                "THEY MESSED WITH THE WRONG ONE"
                if p_num == 1
                else ("THE TRAPS START SNAPPING SHUT" if p_num < total_parts else "PAYBACK JUST GOT RUTHLESS")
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
            trigger_role = (
                "inciting_incident"
                if (p_num == 1 and any(c.role == "inciting_incident" for c in clamped_clips))
                else clamped_clips[max(0, len(clamped_clips) // 2)].role
            )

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

    must_total = len(must_ids)
    missing_after = _missing_must_include_crux(crux_moments, clean_parts) if must_total else []
    cov_pct = round(100.0 * (must_total - len(missing_after)) / max(1, must_total), 1) if must_total else 100.0

    return StoryBlueprint(
        base_slug=bp.base_slug,
        work_title=bp.work_title,
        genre=bp.genre,
        content_bounds=bounds,
        logline=bp.logline,
        complete_plot_summary=bp.complete_plot_summary,
        characters=bp.characters,
        scene_log=scenes,
        crux_moments=crux_moments,
        causal_chain=list(bp.causal_chain),
        main_twists=list(bp.main_twists),
        recommended_parts=bp.recommended_parts,
        must_include_coverage_pct=cov_pct,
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
    *,
    analysis: StoryAnalysis | None = None,
) -> StoryBlueprint:
    """Deterministic valid StoryBlueprint for CI/mock_llm tests covering 100% of must_include crux moments."""
    lo = bounds.story_start_sec
    hi = bounds.story_end_sec
    span = max(20.0, hi - lo)

    def _pt(f0: float, f1: float) -> tuple[float, float]:
        return content_bounds.clamp_range_to_bounds(lo + span * f0, lo + span * f1, bounds)

    s_s, s_e = _pt(0.0, 0.09)
    i_s, i_e = _pt(0.22, 0.34)
    r1_s, r1_e = _pt(0.44, 0.56)
    t_s, t_e = _pt(0.35, 0.43)
    r2_s, r2_e = _pt(0.57, 0.79)
    c_s, c_e = _pt(0.80, 0.90)
    p_s, p_e = _pt(0.91, 1.00)

    crux_list = list(analysis.crux_moments) if analysis is not None else []
    part_plans: list[PartBlueprintPlan] = []

    if crux_list:
        buckets = _partition_crux_across_parts(crux_list, total_parts)
        for idx, b_crux in enumerate(buckets):
            p_num = idx + 1
            clips: list[PlannedClip] = []
            for m in b_crux:
                role = _crux_category_to_role(m.category)
                clips.append(
                    PlannedClip(
                        clip_id=len(clips) + 1,
                        role=role,  # type: ignore[arg-type]
                        src_start_sec=m.start_sec,
                        src_end_sec=m.end_sec,
                        visual_description=f"{m.title}: {m.what_happens}",
                        story_purpose=f"{m.cause} -> {m.effect}" if m.cause else m.category,
                        allow_impact_pause=bool(m.funny_score >= 9 or m.action_score >= 9),
                        crux_ids=[m.crux_id],
                        peak_moment_sec=m.peak_moment_sec,
                        funny_score=float(m.funny_score),
                        action_score=float(m.action_score),
                    )
                )
            p_lo = clips[0].src_start_sec if clips else lo
            p_hi = clips[-1].src_end_sec if clips else hi
            hs, he = _pick_best_hook_clip_in_range(scenes, p_lo, p_hi, bounds, 2.5)
            if p_num == 1:
                head = "THEY MESSED WITH THE WRONG HERO"
                htxt = "They made one fatal mistake messing with the wrong hero."
                hemo = "shocked"
                badge = "WOULD YOU FORGIVE THEM?"
                trole = "inciting_incident"
                goal = "Fast setup, bullies' mischief, inciting offense, and hero's snap."
                cliff = "The hero snaps and starts building payback traps."
            elif p_num == total_parts:
                head = "PAYBACK JUST GOT RUTHLESS"
                htxt = "Two bullies down—now the ringleader learns his lesson."
                hemo = "hyped"
                badge = "RATE THAT PAYBACK 1-10"
                trole = "climax"
                goal = "Final takedown, climax chase, and kite twist payoff."
                cliff = "The final twist delivers total karmic payoff."
            else:
                head = "THE TRAPS START SNAPPING SHUT"
                htxt = "They crushed his butterfly—now he hunts them one by one."
                hemo = "smug"
                badge = "WHICH TRAP WAS FUNNIEST?"
                trole = "rising_action"
                goal = "Trap-building montage and individual villain takedowns."
                cliff = "Only the ringleader is left standing."
            part_plans.append(
                PartBlueprintPlan(
                    part_number=p_num,
                    total_parts=total_parts,
                    top_headline=head,
                    act_goal=goal,
                    kiko_viral_hook=KikoViralHook(
                        hook_text=htxt,
                        hook_visual_clip_start=hs,
                        hook_visual_clip_end=he,
                        kiko_emotion_state=hemo,  # type: ignore[arg-type]
                        hook_duration_sec=2.5,
                    ),
                    ordered_clips=clips or [
                        PlannedClip(clip_id=1, role="rising_action", src_start_sec=p_lo, src_end_sec=min(p_hi, p_lo + 8.0), visual_description="Core action beat.", story_purpose="Progression")
                    ],
                    cliffhanger_or_payoff_summary=cliff,
                    verified_callout_badge=badge,
                    callout_trigger_role=trole,  # type: ignore[arg-type]
                )
            )
    else:
        for k in range(total_parts):
            p_num = k + 1
            f0 = k / float(total_parts)
            f1 = (k + 1) / float(total_parts)
            ws, we = _pt(f0, f1)
            hs, he = _pick_best_hook_clip_in_range(scenes, ws, we, bounds, 2.5)
            role = "inciting_incident" if p_num == 1 else ("resolution_payoff" if p_num == total_parts else "rising_action")
            part_plans.append(
                PartBlueprintPlan(
                    part_number=p_num,
                    total_parts=total_parts,
                    top_headline="THEY MESSED WITH THE WRONG HERO" if p_num == 1 else "PAYBACK JUST GOT RUTHLESS",
                    act_goal=f"Part {p_num} story arc.",
                    kiko_viral_hook=KikoViralHook(
                        hook_text="They made one fatal mistake messing with this quiet hero.",
                        hook_visual_clip_start=hs,
                        hook_visual_clip_end=he,
                        kiko_emotion_state="shocked" if p_num == 1 else "hyped",
                        hook_duration_sec=2.5,
                    ),
                    ordered_clips=[
                        PlannedClip(clip_id=1, role=role, src_start_sec=ws, src_end_sec=min(we, ws + 44.0), visual_description=f"Part {p_num} key story action.", story_purpose=role)  # type: ignore[arg-type]
                    ],
                    cliffhanger_or_payoff_summary="Story continues into the payoff.",
                    verified_callout_badge="WAS HIS REVENGE FAIR?",
                    callout_trigger_role=role,  # type: ignore[arg-type]
                )
            )

    def _find_crux(cat: str, fb_s: float, fb_e: float, fb_desc: str, role: str, tone: str) -> StoryBeatRole:
        hit = next((m for m in crux_list if m.category == cat), None)
        if hit is not None:
            return StoryBeatRole(role=role, start_sec=hit.start_sec, end_sec=hit.end_sec, description=hit.what_happens, emotional_tone=tone)  # type: ignore[arg-type]
        return StoryBeatRole(role=role, start_sec=fb_s, end_sec=fb_e, description=fb_desc, emotional_tone=tone)  # type: ignore[arg-type]

    char_names = (
        [f"{c.name} ({c.role})" for c in analysis.characters]
        if (analysis and analysis.characters)
        else ["Hero", "Bully Leader", "Red Squirrel", "Chinchilla"]
    )
    raw_bp = StoryBlueprint(
        base_slug=base_slug,
        work_title=work_title,
        genre=analysis.genre if analysis else "comedy",
        content_bounds=bounds,
        logline=analysis.logline if analysis else f"A peaceful hero snaps after bullies cross the line in {work_title}.",
        complete_plot_summary=analysis.complete_plot_summary if analysis else "",
        characters=char_names,
        scene_log=scenes,
        crux_moments=crux_list,
        causal_chain=list(analysis.causal_chain) if analysis else [],
        main_twists=list(analysis.main_twists) if analysis else [],
        recommended_parts=analysis.recommended_parts if analysis else total_parts,
        setup=_find_crux("setup", s_s, s_e, "Hero enjoys peaceful morning.", "setup", "calm"),
        inciting_incident=_find_crux("inciting_offense", i_s, i_e, "Bullies squash hero's butterfly.", "inciting_incident", "shocked"),
        rising_action=[
            _find_crux("preparation_setup", r1_s, r1_e, "Hero crafts clever traps.", "rising_action", "scheming"),
            _find_crux("villain_defeat", r2_s, r2_e, "Villains fall into traps one by one.", "rising_action", "funny"),
        ],
        turning_point_cliffhanger=_find_crux("emotional_turn", t_s, t_e, "Hero snaps and vows revenge.", "turning_point_cliffhanger", "tense"),
        climax=_find_crux("climax", c_s, c_e, "Final showdown with ringleader.", "climax", "hyped"),
        resolution_payoff=_find_crux("resolution_payoff", p_s, p_e, "Final comedic twist punchline before credits.", "resolution_payoff", "smug"),
        part_plans=part_plans,
    )
    return sanitize_story_blueprint(raw_bp, total_parts, target_part_sec=56.0, max_part_sec=76.0)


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
    story_analysis_obj: StoryAnalysis | None = None,
    scene_report_obj: SceneAnalysisReport | None = None,
    mock_llm: bool = False,
    force: bool = False,
) -> StoryBlueprint:
    """Build or load cached Story-First narrative blueprint powered by deep StoryAnalysis & SceneAnalysis."""
    bp_path = project_dir / "story_blueprint.json"
    if bp_path.exists() and not force:
        try:
            loaded = StoryBlueprint(**json.loads(bp_path.read_text(encoding="utf-8")))
            if len(loaded.part_plans) == total_parts:
                log.info(
                    "Loaded cached StoryBlueprint from %s (%d parts, %d crux moments, %.0f%% coverage).",
                    bp_path,
                    total_parts,
                    len(loaded.crux_moments),
                    loaded.must_include_coverage_pct,
                )
                return loaded
        except Exception as exc:
            log.warning("Cached %s invalid (%s); regenerating StoryBlueprint.", bp_path, exc)

    # Step 1: Deep Full-Film Story & Video+Audio Comprehension (replaces blind 15s single-frame thumbnails!)
    analysis = story_analysis_obj or story_analyzer.analyze_full_story(
        source_path=source_path,
        bounds=bounds,
        base_slug=base_slug,
        work_title=work_title,
        project_dir=project_dir,
        work_dir=work_dir,
        config=config,
        dialogue_segments=dialogue_segments,
        mock_llm=mock_llm,
        force=force,
    )
    if not mock_llm and analysis.raw_beat_log:
        analysis = analysis.model_copy(
            update={
                "crux_moments": story_analyzer.reconcile_crux_with_beat_log(
                    list(analysis.crux_moments), list(analysis.raw_beat_log), bounds
                )
            }
        )

    # Step 2: Multimodal Best-Scene, Funny/Action & Audio-Impact Analysis (PySceneDetect + PCM spikes + OpenCV)
    if scene_report_obj is not None:
        scene_report = scene_report_obj
    else:
        scene_report, analysis = scene_analyzer.analyze_scenes(
            video_path=source_path,
            bounds=bounds,
            story_analysis=analysis,
            work_dir=work_dir,
            project_dir=project_dir,
            config=config,
            dialogue_segments=dialogue_segments,
            raw_scene_cuts=raw_scene_cuts,
            mock_mode=mock_llm,
            force=force,
        )

    scenes = scene_analyzer.build_enriched_scene_log(scene_report)
    if not scenes:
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

    filler_intervals = [(sc.start_sec, sc.end_sec) for sc in scene_report.scenes if sc.is_filler]
    target_part_sec, max_part_sec, max_final_sec = story_analyzer.compute_part_duration_budget(
        analysis, total_parts, config
    )
    if analysis.recommended_parts > total_parts:
        log.warning(
            "StoryAnalysis recommends %d parts for '%s' (%d must-include crux beats, %d antagonists), "
            "rendering requested %d parts with expanded budget (raw target=%.1fs, max=%.1fs, final<=%.0fs).",
            analysis.recommended_parts,
            base_slug,
            sum(1 for m in analysis.crux_moments if m.must_include),
            analysis.antagonist_count,
            total_parts,
            target_part_sec,
            max_part_sec,
            max_final_sec,
        )

    if mock_llm:
        bp = _mock_story_blueprint(base_slug, work_title, bounds, scenes, total_parts, analysis=analysis)
    else:
        prompt_tmpl = _BLUEPRINT_PROMPT.read_text(encoding="utf-8") if _BLUEPRINT_PROMPT.exists() else ""
        clips_min = max(38, int(round(target_part_sec - 7.5)))
        clips_max = max(clips_min + 8, int(round(max_part_sec - 2.5)))
        prompt_tmpl = (
            prompt_tmpl.replace("{TOTAL_PARTS}", str(total_parts))
            .replace("{TARGET_CLIPS_MIN}", str(clips_min))
            .replace("{TARGET_CLIPS_MAX}", str(clips_max))
            .replace("{MAX_FINAL_SEC}", f"{max_final_sec:.0f}")
        )

        # Build explicit semantic thematic-act partition so EVERY Short has one punchy main event!
        buckets = _partition_crux_across_parts(analysis.crux_moments, total_parts)
        partition_lines: list[str] = []
        for p_idx, b_list in enumerate(buckets, start=1):
            theme_lbl = _thematic_part_label(p_idx, total_parts)
            ids_str = ", ".join(
                f"C{m.crux_id:02d} [{m.category}] '{m.title}' [{m.start_sec:.1f}-{m.end_sec:.1f}s]"
                for m in b_list
            )
            partition_lines.append(f"  - Part {p_idx}/{total_parts} ({theme_lbl}):\n      Crux beats: {ids_str or '(bridge action)'}")

        chars_txt = "\n".join(
            f"  - {ch.name} [{ch.role.upper()}{' | MUST SHOW FATE!' if ch.must_show_fate else ''}]: "
            f"{ch.visual_traits} | Arc: {ch.arc_summary}"
            for ch in analysis.characters
        ) or "  (see scene log)"
        chain_txt = "\n".join(f"  - {step}" for step in analysis.causal_chain) or "  (chronological cause -> effect)"
        twists_txt = "\n".join(f"  - {tw}" for tw in analysis.main_twists) or "  (none flagged)"
        crux_txt = "\n".join(
            f"  - C{m.crux_id:02d} {'[MUST_INCLUDE] ' if m.must_include else '[OPTIONAL] '}"
            f"[{m.category}] [{m.start_sec:.1f}s-{m.end_sec:.1f}s, PEAK={m.peak_moment_sec:.1f}s, min={m.recommended_min_sec:.1f}s] "
            f"(imp={m.importance_score}/10 fun={m.funny_score}/10 act={m.action_score}/10) "
            f"'{m.title}': {m.what_happens} | Cause: {m.cause} -> Effect: {m.effect}"
            for m in analysis.crux_moments
        )
        scene_log_txt = "\n".join(
            f"- S{sc.scene_id:02d} [{sc.start_sec:.1f}s-{sc.end_sec:.1f}s] "
            f"(luma={sc.mean_luma:.0f}, fun={sc.funny_score:.0f}/10, act={sc.action_intensity:.0f}/10, sfx={sc.audio_energy_score:.0f}/10"
            f"{', CRUX=' + ','.join(f'C{cid:02d}' for cid in sc.matched_crux_ids) if sc.matched_crux_ids else ''}"
            f"{', FILLER - SKIP' if sc.is_filler else ''}): {sc.summary}"
            + (f' | dialogue="{sc.dialogue_excerpt}"' if sc.dialogue_excerpt else "")
            for sc in scenes
        )
        filler_summary = ", ".join(
            f"S{sc.scene_id:02d} [{sc.start_sec:.0f}-{sc.end_sec:.0f}s]"
            for sc in scene_report.scenes
            if sc.is_filler
        ) or "none"

        meta = (
            f"WORK_TITLE: {work_title}\n"
            f"BASE_SLUG: {base_slug}\n"
            f"TOTAL_PARTS: {total_parts} (StoryAnalysis recommended: {analysis.recommended_parts})\n"
            f"STORY_START_SEC: {bounds.story_start_sec:.1f}\n"
            f"STORY_END_SEC: {bounds.story_end_sec:.1f} (HARD CLAMP — credits start after this!)\n"
            f"USABLE_STORY_DURATION_SEC: {bounds.story_end_sec - bounds.story_start_sec:.1f}\n"
            f"PER_PART_RAW_CLIPS_TARGET: {clips_min}-{clips_max}s (final Short <= {max_final_sec:.0f}s)\n\n"
            f"COMPLETE PLOT SUMMARY:\n{analysis.complete_plot_summary}\n\n"
            f"CHARACTERS & REQUIRED FATES ({analysis.antagonist_count} antagonist(s)):\n{chars_txt}\n\n"
            f"CAUSAL CHAIN (every link must make sense to a first-time viewer!):\n{chain_txt}\n\n"
            f"MAIN TWISTS & PAYOFFS:\n{twists_txt}\n\n"
            f"MANDATORY CRUX MOMENTS ({len(analysis.crux_moments)} total, "
            f"{sum(1 for m in analysis.crux_moments if m.must_include)} MUST_INCLUDE — PySceneDetect cut-snapped!):\n{crux_txt}\n\n"
            "SUGGESTED BALANCED ACT PARTITION:\n" + "\n".join(partition_lines) + "\n\n"
            f"FILLER SCENES TO SKIP (dead walking/static B-roll): {filler_summary}\n\n"
            f"ENRICHED CHRONOLOGICAL SCENE LOG ({len(scenes)} shot-aligned scenes):\n{scene_log_txt}"
        )

        best_bp: StoryBlueprint | None = None
        best_missing_cnt = 999
        feedback = ""
        for attempt in range(1, 4):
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
                                crux_ids=[int(cid) for cid in cl.crux_ids if int(cid) >= 1],
                                peak_moment_sec=(
                                    float(cl.peak_moment_sec)
                                    if float(cl.src_start_sec) <= float(cl.peak_moment_sec) <= float(cl.src_end_sec)
                                    else None
                                ),
                                funny_score=float(max(0, min(10, int(cl.funny_score)))),
                                action_score=float(max(0, min(10, int(cl.action_score)))),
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
                    logline=wire.logline or analysis.logline,
                    complete_plot_summary=analysis.complete_plot_summary,
                    characters=wire.characters or [f"{c.name} ({c.role})" for c in analysis.characters],
                    scene_log=scenes,
                    crux_moments=list(analysis.crux_moments),
                    causal_chain=list(analysis.causal_chain),
                    main_twists=list(analysis.main_twists),
                    recommended_parts=analysis.recommended_parts,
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

                issues: list[str] = []
                if len(cand_bp.part_plans) != total_parts:
                    issues.append(f"Expected {total_parts} part_plans, got {len(cand_bp.part_plans)}.")
                else:
                    if not any(c.role == "inciting_incident" for c in cand_bp.part_plans[0].ordered_clips):
                        issues.append("Part 1 ordered_clips is missing mandatory inciting_incident!")
                    if not any(c.role == "resolution_payoff" for c in cand_bp.part_plans[-1].ordered_clips):
                        issues.append("Final part ordered_clips is missing mandatory resolution_payoff!")
                missing_m = _missing_must_include_crux(analysis.crux_moments, cand_bp.part_plans)
                if missing_m:
                    miss_str = "; ".join(
                        f"C{m.crux_id:02d} [{m.category}] '{m.title}' ({m.start_sec:.1f}-{m.end_sec:.1f}s, peak={m.peak_moment_sec:.1f}s)"
                        for m in missing_m[:6]
                    )
                    issues.append(
                        f"MISSING {len(missing_m)} MUST_INCLUDE CRUX MOMENT(S) — INCLUDE EVERY ONE WITH ITS PEAK: {miss_str}"
                    )

                if len(missing_m) < best_missing_cnt or best_bp is None:
                    best_bp = cand_bp
                    best_missing_cnt = len(missing_m)

                if not issues:
                    log.info(
                        "StoryBlueprint attempt %d/3 passed 100%% structural & must-include crux check!",
                        attempt,
                    )
                    break
                log.warning("StoryBlueprint attempt %d/3 issues: %s", attempt, issues)
                feedback = "\n\nFIX THESE MANDATORY STRUCTURAL & CRUX COVERAGE ERRORS:\n- " + "\n- ".join(issues)
            except Exception as exc:
                log.warning("StoryBlueprint attempt %d/3 schema error (%s).", attempt, exc)
                if attempt == 3 and best_bp is None:
                    best_bp = _mock_story_blueprint(base_slug, work_title, bounds, scenes, total_parts, analysis=analysis)
                feedback = (
                    f"\n\nPrevious JSON was invalid ({exc}). Ensure all timestamps are within "
                    f"[{bounds.story_start_sec:.1f}, {bounds.story_end_sec:.1f}]."
                )

        assert best_bp is not None
        bp = sanitize_story_blueprint(
            best_bp,
            total_parts,
            target_part_sec=target_part_sec,
            max_part_sec=max_part_sec,
            filler_intervals=filler_intervals,
        )

    project_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    bp_json = bp.model_dump_json(indent=2) + "\n"
    bp_path.write_text(bp_json, encoding="utf-8")
    (work_dir / "story_blueprint.json").write_text(bp_json, encoding="utf-8")
    log.info(
        "StoryBlueprint finalized for '%s' (%d scenes, %d crux moments, %.0f%% MUST_INCLUDE coverage, %d parts, logline='%s').",
        base_slug,
        len(bp.scene_log),
        len(bp.crux_moments),
        bp.must_include_coverage_pct,
        len(bp.part_plans),
        bp.logline[:90],
    )
    for pp in bp.part_plans:
        tot_s = sum(c.src_end_sec - c.src_start_sec for c in pp.ordered_clips)
        log.info(
            "  Part %d/%d [raw_clips=%.1fs, hook=%.1f-%.1fs] '%s' — Goal: %s",
            pp.part_number,
            pp.total_parts,
            tot_s,
            pp.kiko_viral_hook.hook_visual_clip_start,
            pp.kiko_viral_hook.hook_visual_clip_end,
            pp.top_headline,
            pp.act_goal[:110],
        )
        for cl in pp.ordered_clips:
            log.info(
                "    Clip %02d [%5.1f-%5.1fs] %-25s crux=%s fun=%.0f act=%.0f: %s",
                cl.clip_id,
                cl.src_start_sec,
                cl.src_end_sec,
                cl.role,
                cl.crux_ids,
                cl.funny_score,
                cl.action_score,
                cl.visual_description[:95],
            )
    return bp
