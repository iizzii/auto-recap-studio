"""Deep Full-Film Story & Video+Audio Comprehension Analyzer.

Watches the ENTIRE bounded movie [bounds.story_start_sec, bounds.story_end_sec] using overlapping
compact native H.264 + audio MP4 chunks (360p @ 2fps) with burned-in ABSOLUTE source movie
timecodes (`MM:SS (XXXs)`), instead of sampling blind 15-second still midpoint thumbnails.

Outputs a grounded `StoryAnalysis` containing:
- Complete beginning-to-end factual plot summary
- Full character & antagonist roster (tracking EACH villain's fate individually via `must_show_fate`)
- Chronological, deduplicated `crux_moments` (mischief, inciting offense, emotional turn,
  preparation/trap-building, EVERY individual villain defeat, funny gags, action setpieces,
  twists, climax, and final resolution payoff) with exact `peak_moment_sec` & `cause -> effect`
- Explicit `causal_chain` so a first-time viewer NEVER asks "why did that happen?"
- Adaptive `recommended_parts` (1-4) and dynamic per-part duration budget so rich films are NEVER
  squeezed into half-baked reels missing key funny/action scenes.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from pipeline import chapter_commentator, chapter_slicer, content_bounds, ffutil
from pipeline.models import (
    CharacterProfile,
    ContentBounds,
    CruxMoment,
    SceneEntry,
    StoryAnalysis,
)

log = logging.getLogger(__name__)

_CHUNK_PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "story_analyzer_chunk.txt"
_SYNTH_PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "story_analyzer_synthesis.txt"

_VALID_CATEGORIES: frozenset[str] = frozenset(
    {
        "setup",
        "antagonist_mischief",
        "inciting_offense",
        "emotional_turn",
        "preparation_setup",
        "villain_defeat",
        "comedy_gag",
        "action_setpiece",
        "twist_reveal",
        "climax",
        "resolution_payoff",
        "post_credits_gag",
    }
)

_ALWAYS_IMPORTANT_CATEGORIES: frozenset[str] = frozenset(
    {
        "antagonist_mischief",
        "inciting_offense",
        "emotional_turn",
        "preparation_setup",
        "villain_defeat",
        "twist_reveal",
        "climax",
        "resolution_payoff",
    }
)

_VALID_CHAR_ROLES: frozenset[str] = frozenset(
    {"protagonist", "antagonist", "sidekick", "victim", "catalyst", "supporting"}
)


# Plain-type wire schemas for google-genai constrained JSON output
class _ChunkBeatWire(BaseModel):
    start_sec: float
    end_sec: float
    summary: str
    characters: list[str]
    action_score: int
    funny_score: int
    is_filler: bool


class _ChunkCruxWire(BaseModel):
    start_sec: float
    end_sec: float
    peak_moment_sec: float
    category: str
    title: str
    what_happens: str
    characters_involved: list[str]
    cause: str
    effect: str
    importance_score: int
    funny_score: int
    action_score: int
    must_include: bool
    recommended_min_sec: float


class _ChunkAnalysisWire(BaseModel):
    chunk_summary: str
    characters_seen: list[str]
    beats: list[_ChunkBeatWire]
    crux_moments: list[_ChunkCruxWire]


class _CharacterWire(BaseModel):
    name: str
    role: str
    visual_traits: str
    arc_summary: str
    must_show_fate: bool


class _SynthCruxWire(BaseModel):
    crux_id: int
    start_sec: float
    end_sec: float
    peak_moment_sec: float
    category: str
    title: str
    what_happens: str
    characters_involved: list[str]
    cause: str
    effect: str
    importance_score: int
    funny_score: int
    action_score: int
    must_include: bool
    recommended_min_sec: float


class _StorySynthesisWire(BaseModel):
    genre: Literal["comedy", "horror_comedy", "action_scifi", "emotional_drama"]
    logline: str
    complete_plot_summary: str
    characters: list[_CharacterWire]
    causal_chain: list[str]
    main_twists: list[str]
    crux_moments: list[_SynthCruxWire]


def _normalize_category(raw: str) -> str:
    val = str(raw or "action_setpiece").strip().lower().replace("-", "_").replace(" ", "_")
    if val in _VALID_CATEGORIES:
        return val
    if "post_credit" in val:
        return "post_credits_gag"
    if "mischief" in val or "bully" in val or "prank" in val or "taunt" in val:
        return "antagonist_mischief"
    if "incit" in val or "offense" in val or "kill" in val or "trigger" in val or "betray" in val:
        return "inciting_offense"
    if "snap" in val or "turn" in val or "rage" in val or "emotion" in val or "decision" in val:
        return "emotional_turn"
    if "prep" in val or "trap" in val or "build" in val or "craft" in val or "train" in val or "plan" in val:
        return "preparation_setup"
    if "defeat" in val or "takedown" in val or "revenge" in val or "eliminat" in val or "karma" in val:
        return "villain_defeat"
    if "twist" in val or "reveal" in val or "surprise" in val:
        return "twist_reveal"
    if "climax" in val or "showdown" in val or "final_fight" in val:
        return "climax"
    if "resol" in val or "payoff" in val or "ending" in val or "epilogue" in val:
        return "resolution_payoff"
    if "comedy" in val or "funny" in val or "gag" in val or "joke" in val or "slapstick" in val:
        return "comedy_gag"
    if "setup" in val or "intro" in val or "opening" in val:
        return "setup"
    return "action_setpiece"


def _normalize_char_role(raw: str) -> str:
    val = str(raw or "supporting").strip().lower().replace("-", "_").replace(" ", "_")
    if val in _VALID_CHAR_ROLES:
        return val
    if "hero" in val or "protag" in val or "main" in val:
        return "protagonist"
    if "villain" in val or "antag" in val or "bully" in val or "enemy" in val or "rival" in val:
        return "antagonist"
    if "victim" in val:
        return "victim"
    if "catal" in val or "pet" in val:
        return "catalyst"
    if "side" in val or "friend" in val or "ally" in val:
        return "sidekick"
    return "supporting"


def compute_video_chunks(
    story_start_sec: float,
    story_end_sec: float,
    *,
    target_chunk_sec: float = 175.0,
    overlap_sec: float = 15.0,
    max_chunks: int = 6,
) -> list[tuple[float, float]]:
    """Partition [story_start_sec, story_end_sec] into overlapping chunks so NO scene split is severed."""
    lo = max(0.0, float(story_start_sec))
    hi = max(lo + 5.0, float(story_end_sec))
    span = hi - lo
    if span <= target_chunk_sec + 25.0:
        return [(round(lo, 2), round(hi, 2))]

    eff_overlap = max(4.0, min(overlap_sec, target_chunk_sec * 0.2))
    step = max(30.0, target_chunk_sec - eff_overlap)
    n_chunks = max(2, math.ceil((span - eff_overlap) / step))
    if n_chunks > max_chunks:
        n_chunks = max_chunks
    # Distribute chunk width evenly across the span with eff_overlap between adjacent chunks
    even_step = (span - eff_overlap) / n_chunks
    chunk_len = even_step + eff_overlap

    chunks: list[tuple[float, float]] = []
    for k in range(n_chunks):
        cs = lo + k * even_step
        ce = hi if k == n_chunks - 1 else min(hi, cs + chunk_len)
        chunks.append((round(cs, 2), round(ce, 2)))
    return chunks


def _build_absolute_timecode_vf(
    height: int,
    fps: float,
    chunk_start_sec: float,
    *,
    mode: Literal["mmss_and_sec", "sec_only", "none"] = "mmss_and_sec",
    fontfile: str | None = None,
) -> str:
    """Build FFmpeg filter burning ABSOLUTE source movie time `MM:SS (XXXs)` directly onto every frame."""
    fps_str = f"{fps:g}"
    base = f"scale=-2:{height},fps={fps_str}"
    if mode == "none":
        return base
    font = fontfile if fontfile is not None else chapter_slicer._resolve_timecode_font()
    font_opt = ""
    if font:
        esc_font = str(font).replace("\\", "/").replace(":", "\\:")
        font_opt = f"fontfile='{esc_font}':"
    offset_int = max(0, int(round(chunk_start_sec)))
    tc_expr = (
        f"%{{pts\\:gmtime\\:{offset_int}\\:%M\\:%S}} "
        f"(%{{eif\\:floor(t+{offset_int})\\:d}}s)"
        if mode == "mmss_and_sec"
        else f"%{{eif\\:floor(t+{offset_int})\\:d}}s"
    )
    font_sz = max(18, min(28, round(height * 0.062)))
    draw = (
        f"drawtext={font_opt}text='{tc_expr}':"
        f"x=w-tw-10:y=h-th-8:fontsize={font_sz}:"
        "fontcolor=yellow:box=1:boxcolor=black@0.82:boxborderw=5"
    )
    return f"{base},{draw}"


def build_timecoded_chunk_proxy(
    src_mp4: Path,
    out_mp4: Path,
    chunk_start_sec: float,
    chunk_end_sec: float,
    *,
    height: int = 360,
    fps: float = 2.0,
    audio_bitrate: str = "32k",
) -> Path:
    """Encode a compact native video+audio chunk with burned-in ABSOLUTE source movie timestamps."""
    if out_mp4.exists() and out_mp4.stat().st_size > 25_000:
        log.info(
            "Reusing cached story analysis chunk %s (%.2f MB)",
            out_mp4.name,
            out_mp4.stat().st_size / (1024 * 1024),
        )
        return out_mp4

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    dur = max(1.0, float(chunk_end_sec) - float(chunk_start_sec))
    has_audio = ffutil.has_audio(src_mp4)

    last_exc: Exception | None = None
    for mode in ("mmss_and_sec", "sec_only", "none"):
        vf_str = _build_absolute_timecode_vf(height, fps, chunk_start_sec, mode=mode)
        cmd = [
            "ffmpeg",
            "-y",
            "-ss",
            f"{chunk_start_sec:.2f}",
            "-t",
            f"{dur:.2f}",
            "-i",
            str(src_mp4),
            "-vf",
            vf_str,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "30",
            "-pix_fmt",
            "yuv420p",
        ]
        if has_audio:
            cmd.extend(["-c:a", "aac", "-ac", "1", "-ar", "16000", "-b:a", audio_bitrate])
        else:
            cmd.append("-an")
        cmd.extend(["-movflags", "+faststart", str(out_mp4)])
        try:
            ffutil.run(cmd)
            log.info(
                "Built story analysis chunk %s [%.1fs-%.1fs] (%dp @ %gfps, tc=%s, %.2f MB)",
                out_mp4.name,
                chunk_start_sec,
                chunk_end_sec,
                height,
                fps,
                mode,
                out_mp4.stat().st_size / (1024 * 1024),
            )
            return out_mp4
        except Exception as exc:
            last_exc = exc
            log.warning("Story chunk drawtext mode=%s failed (%s); trying fallback.", mode, exc)

    raise RuntimeError(f"Failed to encode story chunk {out_mp4.name}: {last_exc}")


def _normalize_chunk_timestamps(
    timestamps: list[tuple[float, float, float]],
    chunk_start_sec: float,
    chunk_end_sec: float,
) -> tuple[list[tuple[float, float, float]], bool]:
    """Detect if a VLM returned chunk-relative timestamps (0..dur) and auto-shift to absolute movie seconds."""
    if not timestamps:
        return [], False
    chunk_dur = max(1.0, chunk_end_sec - chunk_start_sec)
    starts = sorted(t[0] for t in timestamps)
    ends = [t[1] for t in timestamps]
    median_s = starts[len(starts) // 2]
    max_e = max(ends)

    looks_relative = (
        chunk_start_sec >= 25.0
        and max_e <= chunk_dur + 8.0
        and median_s < chunk_start_sec * 0.72
    )
    shift = chunk_start_sec if looks_relative else 0.0
    fixed: list[tuple[float, float, float]] = []
    for s, e, p in timestamps:
        ns = max(chunk_start_sec, min(chunk_end_sec - 0.5, float(s) + shift))
        ne = max(ns + 1.0, min(chunk_end_sec, float(e) + shift))
        np_t = float(p) + shift
        if np_t < ns or np_t > ne:
            np_t = 0.5 * (ns + ne)
        fixed.append((round(ns, 2), round(ne, 2), round(np_t, 2)))
    return fixed, looks_relative


def _interval_iou(a_s: float, a_e: float, b_s: float, b_e: float) -> float:
    inter = max(0.0, min(a_e, b_e) - max(a_s, b_s))
    if inter <= 0.0:
        return 0.0
    union = max(a_e, b_e) - min(a_s, b_s)
    return inter / max(1e-6, union)


def deduplicate_and_promote_crux_moments(
    raw_moments: list[CruxMoment],
    bounds: ContentBounds,
) -> list[CruxMoment]:
    """Clamp to ContentBounds, merge overlap duplicates, and auto-promote irreplaceable funny/action/crux beats."""
    clamped: list[CruxMoment] = []
    for m in sorted(raw_moments, key=lambda x: (x.start_sec, x.peak_moment_sec)):
        cs, ce = content_bounds.clamp_range_to_bounds(m.start_sec, m.end_sec, bounds)
        if ce - cs < 1.5:
            continue
        peak = max(cs, min(ce, float(m.peak_moment_sec)))
        cat = _normalize_category(m.category)
        imp = max(1, min(10, int(m.importance_score)))
        funny = max(1, min(10, int(m.funny_score)))
        action = max(1, min(10, int(m.action_score)))
        # Auto-promote critical plot categories, individual villain defeats, and standout comedy/action!
        auto_must = (
            bool(m.must_include)
            or (cat in _ALWAYS_IMPORTANT_CATEGORIES and imp >= 7)
            or cat in {"inciting_offense", "villain_defeat", "climax", "resolution_payoff"}
            or funny >= 8
            or action >= 8
        )
        # Never treat slow setup bloat as overly long
        rec_min = float(m.recommended_min_sec)
        if cat == "setup":
            rec_min = min(rec_min, 6.5)
        rec_min = round(max(3.0, min(rec_min, max(3.0, ce - cs), 12.0)), 2)

        clamped.append(
            CruxMoment(
                crux_id=m.crux_id,
                start_sec=cs,
                end_sec=ce,
                category=cat,  # type: ignore[arg-type]
                title=" ".join(m.title.strip().split())[:80] or f"Crux {len(clamped) + 1}",
                what_happens=" ".join(m.what_happens.strip().split())[:320],
                characters_involved=[c.strip() for c in m.characters_involved if c.strip()][:6],
                cause=" ".join(m.cause.strip().split())[:200],
                effect=" ".join(m.effect.strip().split())[:200],
                peak_moment_sec=round(peak, 2),
                importance_score=imp,
                funny_score=funny,
                action_score=action,
                must_include=auto_must,
                recommended_min_sec=rec_min,
            )
        )

    merged: list[CruxMoment] = []
    for cand in clamped:
        dup_idx: int | None = None
        for idx, ex in enumerate(merged):
            iou = _interval_iou(cand.start_sec, cand.end_sec, ex.start_sec, ex.end_sec)
            peak_delta = abs(cand.peak_moment_sec - ex.peak_moment_sec)
            same_cat = cand.category == ex.category
            # Keep distinct villain_defeats separate unless they strongly overlap (>0.65 IoU)
            if cand.category == "villain_defeat" and ex.category == "villain_defeat":
                if iou >= 0.65 or peak_delta <= 2.5:
                    dup_idx = idx
                    break
            elif iou >= 0.55 or (same_cat and peak_delta <= 4.0):
                dup_idx = idx
                break

        if dup_idx is None:
            merged.append(cand)
        else:
            ex = merged[dup_idx]
            cand_rank = (cand.importance_score + cand.funny_score + cand.action_score, len(cand.what_happens))
            ex_rank = (ex.importance_score + ex.funny_score + ex.action_score, len(ex.what_happens))
            winner, loser = (cand, ex) if cand_rank > ex_rank else (ex, cand)
            merged[dup_idx] = winner.model_copy(
                update={
                    "must_include": bool(winner.must_include or loser.must_include),
                    "importance_score": max(winner.importance_score, loser.importance_score),
                    "funny_score": max(winner.funny_score, loser.funny_score),
                    "action_score": max(winner.action_score, loser.action_score),
                    "cause": winner.cause or loser.cause,
                    "effect": winner.effect or loser.effect,
                }
            )

    merged.sort(key=lambda x: (x.start_sec, x.peak_moment_sec))
    return [m.model_copy(update={"crux_id": i}) for i, m in enumerate(merged, start=1)]


def reconcile_crux_with_beat_log(
    crux_moments: list[CruxMoment],
    beats: list[SceneEntry],
    bounds: ContentBounds,
    *,
    min_score: float = 7.5,
    max_crux_sec: float = 24.0,
) -> list[CruxMoment]:
    """Make sure every high-value funny/action beat seen in the dense beat log is FULLY covered by a crux moment.

    - If a crux overlaps a high-value beat but ends before the beat does (e.g. crux stops at the trigger while the
      beat continues to the actual hit), extend the crux end to the beat end (never into the next crux).
    - If no crux overlaps a high-value beat at all, promote the beat itself to a must-include crux moment.
    """
    out = sorted((m.model_copy() for m in crux_moments), key=lambda m: m.start_sec)
    next_id = max((m.crux_id for m in out), default=0) + 1
    lo_b, hi_b = float(bounds.story_start_sec), float(bounds.story_end_sec)

    for b in sorted(beats or [], key=lambda x: x.start_sec):
        if getattr(b, "is_filler", False):
            continue
        fun = float(getattr(b, "funny_score", 0.0) or 0.0)
        act = float(getattr(b, "action_intensity", 0.0) or 0.0)
        if max(fun, act) < min_score:
            continue
        bs, be = max(lo_b, float(b.start_sec)), min(hi_b, float(b.end_sec))
        b_dur = be - bs
        if b_dur < 1.5:
            continue

        best_i, best_ov = -1, 0.0
        for i, m in enumerate(out):
            ov = max(0.0, min(be, m.end_sec) - max(bs, m.start_sec))
            if ov > best_ov:
                best_i, best_ov = i, ov
        peak_inside = best_i >= 0 and bs <= out[best_i].peak_moment_sec <= be

        if best_i >= 0 and (best_ov >= 0.35 * b_dur or peak_inside):
            m = out[best_i]
            if be > m.end_sec + 0.5:
                nxt_starts = [o.start_sec for o in out if o.start_sec > m.start_sec + 0.5 and o.crux_id != m.crux_id]
                cap_e = min([m.start_sec + max_crux_sec, *[s + 1.0 for s in nxt_starts if s > m.end_sec]])
                new_e = round(min(be, cap_e), 2)
                if new_e > m.end_sec + 0.5:
                    log.info(
                        "Extending crux C%02d '%s' end %.1fs -> %.1fs to cover full high-value beat [%.1f-%.1fs] (fun=%.0f act=%.0f).",
                        m.crux_id,
                        m.title,
                        m.end_sec,
                        new_e,
                        bs,
                        be,
                        fun,
                        act,
                    )
                    out[best_i] = m.model_copy(
                        update={
                            "end_sec": new_e,
                            "funny_score": max(m.funny_score, int(round(fun))),
                            "action_score": max(m.action_score, int(round(act))),
                            "must_include": True,
                            "recommended_min_sec": max(float(m.recommended_min_sec), min(20.0, new_e - m.start_sec)),
                        }
                    )
            continue

        # No crux covers this high-value beat: promote it so the planner can never skip it
        ps = max(bs, be - 18.0)
        summary = str(getattr(b, "summary", "") or "High-value funny/action sequence").strip()
        new_m = CruxMoment(
            crux_id=next_id,
            start_sec=round(ps, 2),
            end_sec=round(be, 2),
            category="comedy_gag" if fun >= act else "action_setpiece",  # type: ignore[arg-type]
            title=summary[:60] or "Action sequence",
            what_happens=summary[:300] or "High-value funny/action sequence",
            characters_involved=list(getattr(b, "characters", []) or [])[:6],
            peak_moment_sec=round(ps + 0.7 * (be - ps), 2),
            importance_score=7,
            funny_score=max(1, min(10, int(round(fun)))),
            action_score=max(1, min(10, int(round(act)))),
            must_include=True,
            recommended_min_sec=max(4.0, min(16.0, be - ps)),
        )
        log.info(
            "Promoting uncovered high-value beat [%.1f-%.1fs] (fun=%.0f act=%.0f) to must-include crux C%02d: %s",
            ps,
            be,
            fun,
            act,
            next_id,
            summary[:90],
        )
        out.append(new_m)
        out.sort(key=lambda m: m.start_sec)
        next_id += 1

    # Story guard: the moment that makes the hero snap must exist. If analysis missed it, rescue it from the beat log.
    if not any(m.category == "inciting_offense" for m in out):
        turn = next((m for m in out if m.category == "emotional_turn"), None)
        if turn is not None:
            window_lo = turn.start_sec - 40.0
            cands = [
                b
                for b in (beats or [])
                if not getattr(b, "is_filler", False)
                and window_lo <= float(b.start_sec) < turn.start_sec + 2.0
                and float(getattr(b, "action_intensity", 0.0) or 0.0) >= 5.0
            ]
            if cands:
                b = max(cands, key=lambda x: (float(x.action_intensity), float(x.start_sec)))
                bs, be = max(lo_b, float(b.start_sec)), min(hi_b, float(b.end_sec))
                if be - bs >= 2.0:
                    summary = str(getattr(b, "summary", "") or "The offense that makes the hero snap").strip()
                    out.append(
                        CruxMoment(
                            crux_id=next_id,
                            start_sec=round(bs, 2),
                            end_sec=round(min(be, bs + 16.0), 2),
                            category="inciting_offense",  # type: ignore[arg-type]
                            title=summary[:60] or "Inciting offense",
                            what_happens=summary[:300] or "The offense that makes the hero snap",
                            characters_involved=list(getattr(b, "characters", []) or [])[:6],
                            peak_moment_sec=round(bs + 0.6 * (min(be, bs + 16.0) - bs), 2),
                            importance_score=10,
                            funny_score=max(1, min(10, int(round(float(getattr(b, "funny_score", 3.0) or 3.0))))),
                            action_score=max(1, min(10, int(round(float(b.action_intensity))))),
                            must_include=True,
                            recommended_min_sec=6.0,
                        )
                    )
                    out.sort(key=lambda m: m.start_sec)
                    log.warning(
                        "No inciting_offense found by analysis; rescued beat [%.1f-%.1fs] as inciting offense: %s",
                        bs,
                        be,
                        summary[:90],
                    )

    return out


def recommend_series_structure(
    crux_moments: list[CruxMoment],
    bounds: ContentBounds,
    *,
    antagonist_count: int = 0,
    config: dict[str, Any] | None = None,
) -> tuple[int, float]:
    """Recommend optimal (part_count, target_part_sec) so ZERO must-include crux/funny/action beats get dropped."""
    sa_cfg = (config or {}).get("story_analysis", {})
    cc_cfg = (config or {}).get("chapter_commentary", {})
    max_parts = max(1, min(4, int(sa_cfg.get("max_parts", 4))))
    base_target = float(cc_cfg.get("target_chapter_sec", 64.0))
    max_ch_sec = float(cc_cfg.get("max_chapter_sec", 90.0))

    usable_dur = max(10.0, float(bounds.story_end_sec) - float(bounds.story_start_sec))
    must_beats = [m for m in crux_moments if m.must_include]
    must_count = len(must_beats)
    villain_defeats = sum(1 for m in must_beats if m.category == "villain_defeat")
    # Estimate clean raw seconds required for every must-include beat to land setup + peak + reaction
    required_raw_sec = sum(
        max(float(m.recommended_min_sec), min(11.0, float(m.end_sec) - float(m.start_sec)))
        for m in must_beats
    )

    # Also account for non-trivial films even if a model tagged fewer beats
    if usable_dur < 210.0 and must_count <= 5 and required_raw_sec <= 58.0:
        rec_parts = 1
    elif (
        usable_dur < 390.0
        and must_count <= 8
        and required_raw_sec <= 108.0
        and villain_defeats <= 2
    ):
        rec_parts = 2
    elif usable_dur <= 760.0 and must_count <= 14 and required_raw_sec <= 178.0:
        rec_parts = 3
    else:
        rec_parts = 4

    # Boost to >=3 parts when a 6+ min film has 3+ distinct villains/defeats (e.g., Big Buck Bunny!)
    if usable_dur >= 360.0 and max(antagonist_count, villain_defeats) >= 3 and must_count >= 7:
        rec_parts = max(rec_parts, 3)

    rec_parts = max(1, min(max_parts, rec_parts))
    # Leave ~9s headroom for 2.5s opening flash-forward hook + 2-3 freeze roasts (~6.5s)
    needed_per_part = (required_raw_sec / rec_parts) + 11.0
    rec_target = round(max(min(base_target, max_ch_sec - 10.0), min(max_ch_sec - 6.0, needed_per_part)), 1)
    return rec_parts, rec_target


def compute_part_duration_budget(
    analysis: StoryAnalysis | None,
    total_parts: int,
    config: dict[str, Any] | None = None,
) -> tuple[float, float, float]:
    """Return (target_part_sec, max_part_sec, max_final_short_sec) scaled dynamically to crux density.

    `target_part_sec` & `max_part_sec` govern the raw assembled video (hook + ordered_clips) before
    2-3 freeze roasts (~7-10s total) expand it toward `max_final_short_sec`.
    """
    cc_cfg = (config or {}).get("chapter_commentary", {})
    cfg_target = float(cc_cfg.get("target_chapter_sec", 72.0))
    cfg_max_final = float(cc_cfg.get("max_chapter_sec", 105.0))
    # Reserve headroom for 2-3 freeze roasts + ending CTA padding
    freeze_headroom = 10.0 if cfg_max_final >= 95.0 else (8.5 if cfg_max_final >= 75.0 else 7.0)
    max_raw_cap = max(48.0, cfg_max_final - freeze_headroom)
    target_raw = max(44.0, min(max_raw_cap - 5.0, cfg_target - 5.0))

    if analysis is not None and analysis.crux_moments and total_parts >= 1:
        must_beats = [m for m in analysis.crux_moments if m.must_include]
        req_raw_total = sum(
            max(float(m.recommended_min_sec), min(18.0, float(m.end_sec) - float(m.start_sec)))
            for m in must_beats
        )
        per_part_need = (req_raw_total / float(total_parts)) + 6.0
        if per_part_need > target_raw:
            target_raw = min(max_raw_cap - 2.0, per_part_need)
        max_part = min(max_raw_cap, max(target_raw + 8.0, per_part_need + 5.0))
    else:
        max_part = min(max_raw_cap, target_raw + 7.0)

    return round(target_raw, 1), round(max_part, 1), round(cfg_max_final, 1)


def _mock_story_analysis(
    bounds: ContentBounds,
    base_slug: str,
    work_title: str,
    config: dict[str, Any],
    dialogue_segments: list[dict[str, Any]] | None = None,
) -> StoryAnalysis:
    """Deterministic rich StoryAnalysis for CI / mock_llm runs covering all crux categories."""
    lo = float(bounds.story_start_sec)
    hi = float(bounds.story_end_sec)
    span = max(20.0, hi - lo)

    def _win(f0: float, f1: float) -> tuple[float, float, float]:
        s, e = content_bounds.clamp_range_to_bounds(lo + span * f0, lo + span * f1, bounds)
        p = round(s + (e - s) * 0.65, 2)
        return s, e, p

    spec = [
        ("setup", "Peaceful morning intro", "Protagonist wakes up and happily greets the bright forest.", 6, 4, 3, False, 0.00, 0.09, 4.0),
        ("antagonist_mischief", "Bullies prank and throw fruit", "Three mischievous rodents taunt smaller creatures and pelt the hero with berries.", 8, 9, 7, True, 0.10, 0.21, 4.5),
        ("inciting_offense", "Bully leader squashes butterfly", "The flying-squirrel leader smashes the hero's favorite butterfly with a rock and laughs.", 10, 4, 8, True, 0.22, 0.34, 5.0),
        ("emotional_turn", "Hero snaps with cold fury", "Seeing his flattened butterfly, the gentle hero's expression hardens into pure resolve.", 8, 6, 6, True, 0.35, 0.43, 3.5),
        ("preparation_setup", "Revenge trap-building montage", "Hero sharpens wooden stakes, bends saplings, and rigs hilarious vine traps across the woods.", 9, 9, 8, True, 0.44, 0.56, 5.0),
        ("villain_defeat", "Takedown #1: Red squirrel launched", "The red squirrel trips a taut vine and gets catapulted sky-high into a tree trunk.", 9, 10, 9, True, 0.57, 0.68, 4.5),
        ("villain_defeat", "Takedown #2: Sidekick bonked flat", "The chinchilla sidekick springs a swinging log trap and gets comically flattened.", 9, 10, 9, True, 0.69, 0.79, 4.5),
        ("climax", "Takedown #3: Leader gauntlet chase", "Hero chases the bully leader through a gauntlet of sharpened spikes and corners him on a branch.", 10, 8, 10, True, 0.80, 0.90, 5.0),
        ("resolution_payoff", "Final twist kite reveal", "Hero peacefully flies a kite until the camera zooms in revealing the bully leader tied to the string.", 10, 10, 7, True, 0.91, 1.00, 4.5),
    ]
    crux_list: list[CruxMoment] = []
    beat_log: list[SceneEntry] = []
    for idx, (cat, title, desc, imp, fun, act, must, f0, f1, rmin) in enumerate(spec, start=1):
        s, e, p = _win(f0, f1)
        eff_rmin = min(rmin, max(2.0, round(e - s, 2)))
        crux_list.append(
            CruxMoment(
                crux_id=idx,
                start_sec=s,
                end_sec=e,
                category=cat,  # type: ignore[arg-type]
                title=title,
                what_happens=desc,
                characters_involved=["Hero", "Bully Leader", "Red Squirrel", "Chinchilla"],
                cause="Previous escalation drives the next reaction.",
                effect="Escalates directly into the following story beat.",
                peak_moment_sec=p,
                importance_score=imp,
                funny_score=fun,
                action_score=act,
                must_include=must,
                recommended_min_sec=eff_rmin,
            )
        )
        beat_log.append(
            SceneEntry(
                scene_id=idx,
                start_sec=s,
                end_sec=e,
                summary=desc,
                characters=["Hero", "Bully Leader", "Red Squirrel", "Chinchilla"],
                action_intensity=float(act),
                funny_score=float(fun),
                mean_luma=120.0,
                motion_score=float(act) * 1.4,
                is_filler=False,
                matched_crux_ids=[idx],
            )
        )

    chars = [
        CharacterProfile(name="Hero", role="protagonist", visual_traits="Gentle giant white hero", arc_summary="Peaceful morning -> betrayed -> turns into trap mastermind -> wins.", must_show_fate=False),
        CharacterProfile(name="Bully Leader", role="antagonist", visual_traits="Ringleader flying squirrel", arc_summary="Leads mischief -> squashes butterfly -> chased through spikes -> tied to kite.", must_show_fate=True),
        CharacterProfile(name="Red Squirrel", role="antagonist", visual_traits="Mischievous red sidekick", arc_summary="Throws berries -> launched by vine trap.", must_show_fate=True),
        CharacterProfile(name="Chinchilla", role="antagonist", visual_traits="Chubby gray sidekick", arc_summary="Mocks hero -> smashed by swinging log trap.", must_show_fate=True),
    ]
    rec_parts, rec_target = recommend_series_structure(
        crux_list, bounds, antagonist_count=3, config=config
    )
    return StoryAnalysis(
        base_slug=base_slug,
        work_title=work_title,
        genre="comedy",
        content_bounds=bounds,
        is_dialogue_free=not bool(dialogue_segments),
        complete_plot_summary=(
            f"In {work_title}, a peaceful hero enjoys the morning until three mischievous bullies "
            "torment him and squash his favorite butterfly. Snapping in rage, he builds clever forest "
            "traps and defeats all three bullies one by one before flying the ringleader as a kite."
        ),
        logline=f"A peaceful hero snaps after three bullies squash his butterfly in {work_title} and takes each one out with clever traps.",
        characters=chars,
        crux_moments=crux_list,
        causal_chain=[
            "1. Three mischievous bullies taunt the hero with fruit -> hero tries to stay calm.",
            "2. Bully leader squashes the hero's butterfly -> hero snaps and vows revenge.",
            "3. Hero builds sharp spike, vine, and log traps -> ready to ambush all three.",
            "4. Red squirrel hits vine trap (Takedown #1) -> first bully eliminated.",
            "5. Chinchilla hits log trap (Takedown #2) -> second bully eliminated.",
            "6. Leader chased through spike gauntlet and caught (Takedown #3) -> tied to a kite in the final twist.",
        ],
        main_twists=["The bully leader is revealed tied directly to the hero's kite in the final shot."],
        antagonist_count=3,
        recommended_parts=rec_parts,
        recommended_part_target_sec=rec_target,
        raw_beat_log=beat_log,
        analysis_method="mock_synthetic",
    )


def analyze_full_story(
    source_path: Path,
    bounds: ContentBounds,
    base_slug: str,
    work_title: str,
    project_dir: Path,
    work_dir: Path,
    config: dict[str, Any],
    *,
    dialogue_segments: list[dict[str, Any]] | None = None,
    mock_llm: bool = False,
    force: bool = False,
) -> StoryAnalysis:
    """Watch the ENTIRE bounded movie via overlapping native video+audio chunks and synthesize StoryAnalysis."""
    cache_path = project_dir / "story_analysis.json"
    if cache_path.exists() and not force:
        try:
            loaded = StoryAnalysis(**json.loads(cache_path.read_text(encoding="utf-8")))
            if loaded.crux_moments and abs(loaded.content_bounds.story_end_sec - bounds.story_end_sec) <= 3.0:
                log.info(
                    "Loaded cached StoryAnalysis from %s (%d crux moments, rec_parts=%d).",
                    cache_path,
                    len(loaded.crux_moments),
                    loaded.recommended_parts,
                )
                return loaded
        except Exception as exc:
            log.warning("Cached %s invalid (%s); regenerating StoryAnalysis.", cache_path, exc)

    if mock_llm:
        analysis = _mock_story_analysis(bounds, base_slug, work_title, config, dialogue_segments)
        project_dir.mkdir(parents=True, exist_ok=True)
        work_dir.mkdir(parents=True, exist_ok=True)
        payload = analysis.model_dump_json(indent=2) + "\n"
        cache_path.write_text(payload, encoding="utf-8")
        (work_dir / "story_analysis.json").write_text(payload, encoding="utf-8")
        return analysis

    sa_cfg = config.get("story_analysis", {})
    target_chunk_sec = float(sa_cfg.get("chunk_duration_sec", 175.0))
    overlap_sec = float(sa_cfg.get("chunk_overlap_sec", 15.0))
    max_chunks = int(sa_cfg.get("max_chunks", 6))
    proxy_h = int(sa_cfg.get("proxy_height", 360))
    span = max(10.0, bounds.story_end_sec - bounds.story_start_sec)
    # Slightly reduce fps only for very long (>14 min) films so chunk payloads stay lean
    proxy_fps = float(sa_cfg.get("proxy_fps", 2.0 if span <= 840.0 else 1.5))

    chunks = compute_video_chunks(
        bounds.story_start_sec,
        bounds.story_end_sec,
        target_chunk_sec=target_chunk_sec,
        overlap_sec=overlap_sec,
        max_chunks=max_chunks,
    )
    log.info(
        "Deep StoryAnalysis watching '%s' [%.1fs-%.1fs] (%.1fs) across %d overlapping native video chunk(s)...",
        work_title,
        bounds.story_start_sec,
        bounds.story_end_sec,
        span,
        len(chunks),
    )

    chunk_prompt_tmpl = _CHUNK_PROMPT_PATH.read_text(encoding="utf-8") if _CHUNK_PROMPT_PATH.exists() else ""
    dlg_list = dialogue_segments or []
    is_dialogue_free = sum(len(str(d.get("text", "")).split()) for d in dlg_list) < 25

    chunk_dir = work_dir / "story_chunks"
    chunk_summaries: list[str] = []
    all_chars_seen: list[str] = []
    raw_beats: list[SceneEntry] = []
    raw_crux: list[CruxMoment] = []

    for c_idx, (cs, ce) in enumerate(chunks, start=1):
        chunk_mp4 = build_timecoded_chunk_proxy(
            source_path,
            chunk_dir / f"chunk_{c_idx:02d}_{int(cs)}s_{int(ce)}s.mp4",
            cs,
            ce,
            height=proxy_h,
            fps=proxy_fps,
        )
        chunk_dlg = [
            f"[{float(d.get('start', 0.0)):.1f}s-{float(d.get('end', 0.0)):.1f}s] {str(d.get('text', '')).strip()}"
            for d in dlg_list
            if float(d.get("end", 0.0)) > cs and float(d.get("start", 0.0)) < ce and str(d.get("text", "")).strip()
        ]
        dlg_block = (
            "\n".join(chunk_dlg[:60])
            if chunk_dlg
            else "(Dialogue-free / physical comedy & sound effects — pay EXTRA attention to visual action, facial expressions, traps, and SFX!)"
        )
        prompt = (
            f"{chunk_prompt_tmpl}\n\n"
            f"WORK_TITLE: {work_title}\n"
            f"CHUNK: {c_idx}/{len(chunks)}\n"
            f"CHUNK_START_SEC: {cs:.1f}\n"
            f"CHUNK_END_SEC: {ce:.1f}\n"
            f"FULL_STORY_BOUNDS: [{bounds.story_start_sec:.1f}s, {bounds.story_end_sec:.1f}s]\n"
            f"DIALOGUE IN THIS CHUNK:\n{dlg_block}\n"
        )
        chunk_dur = max(1.0, ce - cs)
        min_beats_req = max(4, int(chunk_dur // 22.0)) if chunk_dur >= 55.0 else 2
        min_crux_req = 2 if chunk_dur >= 55.0 else 1
        wire: _ChunkAnalysisWire | None = None
        for ch_try in range(1, 3):
            extra_note = ""
            if ch_try == 2 and wire is not None:
                extra_note = (
                    f"\n\nTOO SPARSE ON ATTEMPT 1! You only logged {len(wire.beats)} beat(s) and "
                    f"{len(wire.crux_moments)} crux moment(s) for a {chunk_dur:.0f}-second video chunk "
                    f"[{cs:.1f}s-{ce:.1f}s]. Re-watch EVERY 12-18 seconds carefully and output at least "
                    f"{min_beats_req} chronological beats and EVERY distinct gag, mischievous act, trap/prep step, "
                    "chase beat, INDIVIDUAL villain takedown, and twist/reveal visible on screen!"
                )
            raw_out = chapter_commentator.call_gemini_structured(
                prompt + extra_note,
                [],
                _ChunkAnalysisWire,
                config,
                video_path=chunk_mp4,
                label=f"story_analyzer_{base_slug}_chunk{c_idx}of{len(chunks)}" + ("" if ch_try == 1 else "_retry"),
            )
            cand_wire = _ChunkAnalysisWire(**raw_out)
            if wire is None or (len(cand_wire.crux_moments) * 2 + len(cand_wire.beats)) > (
                len(wire.crux_moments) * 2 + len(wire.beats)
            ):
                wire = cand_wire
            if len(wire.beats) >= min_beats_req and len(wire.crux_moments) >= min_crux_req:
                break
            log.warning(
                "StoryAnalysis chunk %d/%d sparse (%d beats, %d crux for %.0fs); retrying for deeper coverage.",
                c_idx,
                len(chunks),
                len(wire.beats),
                len(wire.crux_moments),
                chunk_dur,
            )
        assert wire is not None
        chunk_summaries.append(f"CHUNK {c_idx} [{cs:.1f}s-{ce:.1f}s]: {wire.chunk_summary.strip()}")
        for ch_name in wire.characters_seen:
            clean_c = ch_name.strip()
            if clean_c and clean_c not in all_chars_seen:
                all_chars_seen.append(clean_c)

        # Normalize chunk beats timestamps (auto-fix relative 0..dur if model ignored offset)
        beat_triples = [(b.start_sec, b.end_sec, 0.5 * (b.start_sec + b.end_sec)) for b in wire.beats]
        norm_beats, shifted_b = _normalize_chunk_timestamps(beat_triples, cs, ce)
        if shifted_b:
            log.info("Chunk %d beats used relative timestamps; auto-shifted by +%.1fs.", c_idx, cs)
        for b_item, (ns, ne, _) in zip(wire.beats, norm_beats):
            raw_beats.append(
                SceneEntry(
                    scene_id=len(raw_beats) + 1,
                    start_sec=ns,
                    end_sec=ne,
                    summary=" ".join(b_item.summary.strip().split())[:280],
                    characters=[c.strip() for c in b_item.characters if c.strip()][:6],
                    action_intensity=float(max(1, min(10, int(b_item.action_score)))),
                    funny_score=float(max(1, min(10, int(b_item.funny_score)))),
                    is_filler=bool(b_item.is_filler),
                )
            )

        # Normalize chunk crux timestamps
        crux_triples = [(m.start_sec, m.end_sec, m.peak_moment_sec) for m in wire.crux_moments]
        norm_crux, shifted_c = _normalize_chunk_timestamps(crux_triples, cs, ce)
        if shifted_c:
            log.info("Chunk %d crux_moments used relative timestamps; auto-shifted by +%.1fs.", c_idx, cs)
        for m_item, (ns, ne, np_t) in zip(wire.crux_moments, norm_crux):
            cat = _normalize_category(m_item.category)
            raw_crux.append(
                CruxMoment(
                    crux_id=len(raw_crux) + 1,
                    start_sec=ns,
                    end_sec=ne,
                    category=cat,  # type: ignore[arg-type]
                    title=m_item.title.strip() or f"Moment {len(raw_crux) + 1}",
                    what_happens=m_item.what_happens.strip() or m_item.title.strip(),
                    characters_involved=[c.strip() for c in m_item.characters_involved if c.strip()][:6],
                    cause=m_item.cause.strip(),
                    effect=m_item.effect.strip(),
                    peak_moment_sec=np_t,
                    importance_score=max(1, min(10, int(m_item.importance_score))),
                    funny_score=max(1, min(10, int(m_item.funny_score))),
                    action_score=max(1, min(10, int(m_item.action_score))),
                    must_include=bool(m_item.must_include),
                    recommended_min_sec=max(2.5, min(16.0, float(m_item.recommended_min_sec))),
                )
            )

        log.info(
            "StoryAnalysis chunk %d/%d [%.1fs-%.1fs]: extracted %d beats, %d crux moments.",
            c_idx,
            len(chunks),
            cs,
            ce,
            len(wire.beats),
            len(wire.crux_moments),
        )

    # Sort & deduplicate raw_beats across overlap regions
    raw_beats.sort(key=lambda b: (b.start_sec, b.end_sec))
    dedup_beats: list[SceneEntry] = []
    for bt in raw_beats:
        if dedup_beats and _interval_iou(bt.start_sec, bt.end_sec, dedup_beats[-1].start_sec, dedup_beats[-1].end_sec) >= 0.55:
            if len(bt.summary) > len(dedup_beats[-1].summary):
                dedup_beats[-1] = bt
        else:
            dedup_beats.append(bt)
    dedup_beats = [b.model_copy(update={"scene_id": i}) for i, b in enumerate(dedup_beats, start=1)]

    # Step 2: Unified Full-Film Story Synthesis & Deduplication Pass
    synth_prompt_tmpl = _SYNTH_PROMPT_PATH.read_text(encoding="utf-8") if _SYNTH_PROMPT_PATH.exists() else ""
    beats_txt = "\n".join(
        f"- [{b.start_sec:05.1f}s-{b.end_sec:05.1f}s] (act={b.action_intensity:.0f} fun={b.funny_score:.0f}"
        f"{' FILLER' if b.is_filler else ''}): {b.summary}"
        for b in dedup_beats[:90]
    )
    crux_txt = "\n".join(
        f"- RAW#{m.crux_id:02d} [{m.start_sec:05.1f}s-{m.end_sec:05.1f}s, peak={m.peak_moment_sec:05.1f}s] "
        f"cat={m.category} imp={m.importance_score} fun={m.funny_score} act={m.action_score} "
        f"must={m.must_include} | '{m.title}': {m.what_happens} "
        f"(chars={', '.join(m.characters_involved)}; cause={m.cause}; effect={m.effect})"
        for m in sorted(raw_crux, key=lambda x: x.start_sec)
    )
    post_note = (
        f"\nNOTE: Post-credits bonus scene detected at {bounds.post_credits_range} (outside main story bounds; mention in main_twists only if relevant, keep all crux_moments strictly inside [{bounds.story_start_sec:.1f}, {bounds.story_end_sec:.1f}])."
        if bounds.has_post_credits_scene and bounds.post_credits_range
        else ""
    )
    synth_input = (
        f"{synth_prompt_tmpl}\n\n"
        f"WORK_TITLE: {work_title}\n"
        f"STORY_START_SEC: {bounds.story_start_sec:.1f}\n"
        f"STORY_END_SEC: {bounds.story_end_sec:.1f}\n"
        f"IS_DIALOGUE_FREE: {is_dialogue_free}{post_note}\n\n"
        "CHARACTERS SPOTTED ACROSS CHUNKS:\n- " + ("\n- ".join(all_chars_seen[:25]) or "See beat log") + "\n\n"
        "CHUNK SUMMARIES:\n" + "\n".join(chunk_summaries) + "\n\n"
        f"CHRONOLOGICAL BEAT LOG ({len(dedup_beats)} beats watched from native video):\n{beats_txt}\n\n"
        f"RAW CANDIDATE CRUX MOMENTS ({len(raw_crux)} items before overlap dedup):\n{crux_txt}\n"
    )

    try:
        synth_raw = chapter_commentator.call_gemini_structured(
            synth_input,
            [],
            _StorySynthesisWire,
            config,
            label=f"story_analyzer_{base_slug}_synthesis",
        )
        synth = _StorySynthesisWire(**synth_raw)
        characters = [
            CharacterProfile(
                name=ch.name.strip() or "Character",
                role=_normalize_char_role(ch.role),  # type: ignore[arg-type]
                visual_traits=ch.visual_traits.strip(),
                arc_summary=ch.arc_summary.strip(),
                must_show_fate=bool(ch.must_show_fate) or (_normalize_char_role(ch.role) == "antagonist"),
            )
            for ch in synth.characters
            if ch.name.strip()
        ]
        synth_crux = [
            CruxMoment(
                crux_id=int(m.crux_id) if int(m.crux_id) >= 1 else idx,
                start_sec=float(m.start_sec),
                end_sec=float(m.end_sec),
                category=_normalize_category(m.category),  # type: ignore[arg-type]
                title=m.title.strip() or f"Crux {idx}",
                what_happens=m.what_happens.strip() or m.title.strip(),
                characters_involved=[c.strip() for c in m.characters_involved if c.strip()][:6],
                cause=m.cause.strip(),
                effect=m.effect.strip(),
                peak_moment_sec=float(m.peak_moment_sec),
                importance_score=max(1, min(10, int(m.importance_score))),
                funny_score=max(1, min(10, int(m.funny_score))),
                action_score=max(1, min(10, int(m.action_score))),
                must_include=bool(m.must_include),
                recommended_min_sec=max(3.0, min(16.0, float(m.recommended_min_sec))),
            )
            for idx, m in enumerate(synth.crux_moments, start=1)
        ]
        # Safeguard: rescue ANY high-value raw beat accidentally collapsed/dropped by synthesis!
        _rescue_cats = {
            "antagonist_mischief",
            "inciting_offense",
            "emotional_turn",
            "preparation_setup",
            "villain_defeat",
            "twist_reveal",
            "climax",
            "resolution_payoff",
        }
        for rc in raw_crux:
            if rc.category in _rescue_cats or rc.funny_score >= 8 or rc.action_score >= 8:
                covered = any(
                    _interval_iou(rc.start_sec, rc.end_sec, sc.start_sec, sc.end_sec) >= 0.30
                    or abs(rc.peak_moment_sec - sc.peak_moment_sec) <= 7.0
                    for sc in synth_crux
                )
                if not covered:
                    log.info(
                        "Rescuing high-value raw crux '%s' [%.1fs-%.1fs] (%s, fun=%d, act=%d) omitted by synthesis.",
                        rc.title,
                        rc.start_sec,
                        rc.end_sec,
                        rc.category,
                        rc.funny_score,
                        rc.action_score,
                    )
                    synth_crux.append(rc.model_copy(update={"must_include": True}))

        final_crux = deduplicate_and_promote_crux_moments(synth_crux or raw_crux, bounds)
        genre = synth.genre
        logline = synth.logline.strip()
        plot_summary = synth.complete_plot_summary.strip()
        causal_chain = [c.strip() for c in synth.causal_chain if c.strip()]
        main_twists = [t.strip() for t in synth.main_twists if t.strip()]
    except Exception as exc:
        log.warning("StoryAnalysis synthesis pass failed (%s); falling back to deduplicated raw chunk observations.", exc)
        final_crux = deduplicate_and_promote_crux_moments(raw_crux, bounds)
        characters = [
            CharacterProfile(name=cn, role="supporting", visual_traits=cn, arc_summary="")
            for cn in all_chars_seen[:12]
        ]
        genre = "comedy"
        logline = f"Complete story recap of {work_title}."
        plot_summary = " ".join(chunk_summaries)
        causal_chain = [f"{m.title}: {m.cause} -> {m.effect}" for m in final_crux if m.cause or m.effect]
        main_twists = [m.title for m in final_crux if m.category in {"twist_reveal", "resolution_payoff"}]

    # Never truncate or drop a high-value funny/action sequence the dense beat log saw end-to-end
    final_crux = reconcile_crux_with_beat_log(final_crux, dedup_beats, bounds)

    antag_count = sum(1 for ch in characters if ch.role == "antagonist" or ch.must_show_fate)
    rec_parts, rec_target = recommend_series_structure(
        final_crux, bounds, antagonist_count=antag_count, config=config
    )
    must_cnt = sum(1 for m in final_crux if m.must_include)

    analysis = StoryAnalysis(
        base_slug=base_slug,
        work_title=work_title,
        genre=genre,
        content_bounds=bounds,
        is_dialogue_free=is_dialogue_free,
        complete_plot_summary=plot_summary,
        logline=logline,
        characters=characters,
        crux_moments=final_crux,
        causal_chain=causal_chain,
        main_twists=main_twists,
        antagonist_count=antag_count,
        recommended_parts=rec_parts,
        recommended_part_target_sec=rec_target,
        raw_beat_log=dedup_beats,
        analysis_method=f"native_video_chunks_{len(chunks)}x_{proxy_h}p_{proxy_fps:g}fps",
    )

    project_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    payload = analysis.model_dump_json(indent=2) + "\n"
    cache_path.write_text(payload, encoding="utf-8")
    (work_dir / "story_analysis.json").write_text(payload, encoding="utf-8")
    log.info(
        "Deep StoryAnalysis COMPLETE for '%s': %d crux moments (%d MUST_INCLUDE), "
        "%d antagonist(s), recommended=%d part(s) @ ~%.0fs. Logline: %s",
        base_slug,
        len(final_crux),
        must_cnt,
        antag_count,
        rec_parts,
        rec_target,
        logline[:100],
    )
    for cm in final_crux:
        log.info(
            "  C%02d [%s] [%5.1f-%5.1fs peak=%5.1fs] must=%s fun=%d act=%d: %s",
            cm.crux_id,
            cm.category,
            cm.start_sec,
            cm.end_sec,
            cm.peak_moment_sec,
            cm.must_include,
            cm.funny_score,
            cm.action_score,
            cm.title[:75],
        )
    return analysis
