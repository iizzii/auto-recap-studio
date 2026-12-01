"""Visual crux localizer: re-anchor each key clip on the window where its action VISIBLY happens in the source.

Story analysis timestamps can drift by several seconds (e.g. a "trap-building montage" clip that actually shows the
hero walking, or a "butterfly smash" clip anchored on a different gag). Before the chapter is cut, we sample frames
across a widened window around every must-include crux clip and ask Gemini to locate where that exact action starts,
lands (payoff) and ends. The clip is then re-framed as [action_start - lead, payoff + aftermath].
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from pipeline import chapter_commentator, content_bounds

log = logging.getLogger(__name__)


class _GeminiCruxLocation(BaseModel):
    crux_id: int
    visible: bool
    action_start_sec: float
    payoff_sec: float
    action_end_sec: float
    what_is_seen: str


class _GeminiCruxLocationReport(BaseModel):
    locations: list[_GeminiCruxLocation]


_SKIP_CATEGORIES = frozenset({"setup"})


def localize_crux_clips(
    source_path: Path,
    part_plan: Any,
    crux_moments: list[Any],
    bounds: Any,
    config: dict[str, Any],
    work_dir: Path,
    *,
    mock_llm: bool = False,
    max_clip_sec: float = 18.0,
    label: str = "crux_localizer",
) -> list[dict[str, Any]]:
    """Re-anchor must-include crux clips in `part_plan.ordered_clips` (in place). Returns a list of change records."""
    if mock_llm or not source_path.exists() or not getattr(part_plan, "ordered_clips", None):
        return []
    by_id = {int(m.crux_id): m for m in crux_moments}
    clips = sorted(part_plan.ordered_clips, key=lambda c: c.src_start_sec)

    targets: list[tuple[Any, Any, float, float]] = []
    seen_crux: set[int] = set()
    drop_fragments: list[Any] = []
    # Longest clip per crux gets localized; shorter fragments of the same crux (e.g. a 1.5s split) are dropped
    for c in sorted(clips, key=lambda x: x.src_end_sec - x.src_start_sec, reverse=True):
        cand = [by_id[i] for i in (c.crux_ids or []) if i in by_id]
        cand = [m for m in cand if m.must_include and m.category not in _SKIP_CATEGORIES]
        if not cand:
            continue
        m = max(cand, key=lambda x: (x.importance_score, x.funny_score + x.action_score))
        if int(m.crux_id) in seen_crux:
            if all(int(i) in seen_crux for i in (c.crux_ids or [])) and (c.src_end_sec - c.src_start_sec) < 6.0:
                drop_fragments.append(c)
            continue
        seen_crux.update(int(i) for i in (c.crux_ids or []))
        lo = max(float(bounds.story_start_sec), min(c.src_start_sec, m.start_sec) - 5.0)
        hi = min(float(bounds.story_end_sec), max(c.src_end_sec, m.end_sec) + 5.0)
        if hi - lo > 34.0:
            ctr = float(m.peak_moment_sec)
            lo, hi = max(lo, ctr - 20.0), min(hi, ctr + 14.0)
        targets.append((c, m, lo, hi))
    targets.sort(key=lambda t: t[0].src_start_sec)
    if drop_fragments:
        part_plan.ordered_clips = [c for c in part_plan.ordered_clips if c not in drop_fragments]
        log.info("Dropped %d duplicate crux fragment clip(s) before localization.", len(drop_fragments))
    if not targets:
        return []

    items: list[tuple[str, float]] = []
    lines: list[str] = []
    per_clip = 12 if len(targets) <= 6 else 9
    for c, m, lo, hi in targets:
        step = max(1.0, (hi - lo) / float(per_clip - 1))
        t = lo
        while t <= hi + 1e-3:
            items.append((f"C{m.crux_id} @ {t:.1f}s", t))
            t += step
        lines.append(
            f"- C{m.crux_id} [{m.category}] \"{m.title}\": {m.what_happens} "
            f"(frames span {lo:.1f}s-{hi:.1f}s; current clip {c.src_start_sec:.1f}-{c.src_end_sec:.1f}s)"
        )
    images = chapter_commentator._extract_labeled_frames(
        source_path, items, work_dir, prefix=label, width=320, height=180
    )
    if not images:
        return []

    prompt = (
        "You are a precise film editor. The attached frames are labeled `C<id> @ <absolute source seconds>s`.\n"
        "For EACH key moment below, find where its action VISIBLY happens in its own labeled frames:\n\n"
        + "\n".join(lines)
        + "\n\nFor each crux_id return:\n"
        "- `visible`: true only if the described action is clearly visible in its frames.\n"
        "- `action_start_sec`: the first labeled timestamp where the setup of THIS action begins "
        "(e.g. the bully picks up the rock; the hero starts sharpening; the arrow is drawn).\n"
        "- `payoff_sec`: the labeled timestamp where the key action LANDS (rock hits the butterfly; stake gets sharpened/trap is rigged; log hits the victim).\n"
        "- `action_end_sec`: the labeled timestamp where the reaction/aftermath of this action ends.\n"
        "- `what_is_seen`: one literal sentence describing what those frames show.\n"
        "Use ONLY timestamps that appear in that crux's frame labels. If the action is not visible, set visible=false and copy the current clip bounds."
    )
    try:
        raw = chapter_commentator.call_gemini_structured(prompt, images, _GeminiCruxLocationReport, config, label=label)
        report = _GeminiCruxLocationReport(**raw)
    except Exception as exc:
        log.warning("Crux visual localization unavailable (%s); keeping planned clip windows.", exc)
        return []

    loc_by_id = {int(x.crux_id): x for x in report.locations}
    changes: list[dict[str, Any]] = []
    for c, m, lo, hi in targets:
        loc = loc_by_id.get(int(m.crux_id))
        if loc is None or not loc.visible:
            continue
        a_s = max(lo, min(hi, float(loc.action_start_sec)))
        p_t = max(lo, min(hi, float(loc.payoff_sec)))
        a_e = max(lo, min(hi, float(loc.action_end_sec)))
        if not (a_s <= p_t <= a_e + 0.5):
            continue
        old_dur = max(3.0, c.src_end_sec - c.src_start_sec)
        # Keep the planned duration budget; allow at most +3s if the visible action genuinely needs it
        target_dur = min(max_clip_sec, max(old_dur, min(old_dur + 3.0, (a_e - a_s) + 1.3)))
        post = min(max(2.8, (a_e - p_t) + 0.5), target_dur * 0.5)
        new_s = max(p_t - (target_dur - post), a_s - 1.5)
        new_e = new_s + target_dur
        if new_e < p_t + 2.8:
            new_e = p_t + 2.8
            new_s = new_e - target_dur
        new_s, new_e = content_bounds.clamp_range_to_bounds(new_s, new_e, bounds)
        crux_pk = float(m.peak_moment_sec)
        if not (new_s - 0.5 <= crux_pk <= new_e + 0.5) and abs(p_t - crux_pk) > 4.0:
            log.info(
                "Rejecting localization for C%02d: window [%.1f-%.1fs] would drop crux peak @%.1fs (seen: %s).",
                m.crux_id,
                new_s,
                new_e,
                crux_pk,
                loc.what_is_seen[:80],
            )
            continue
        if new_e - new_s < 3.0:
            continue
        old = (c.src_start_sec, c.src_end_sec, c.peak_moment_sec)
        if abs(new_s - old[0]) < 0.6 and abs(new_e - old[1]) < 0.6:
            continue
        c.src_start_sec, c.src_end_sec = round(new_s, 2), round(new_e, 2)
        c.peak_moment_sec = round(p_t, 2)
        changes.append(
            {
                "crux_id": m.crux_id,
                "title": m.title,
                "old": [round(old[0], 2), round(old[1], 2), old[2]],
                "new": [c.src_start_sec, c.src_end_sec, c.peak_moment_sec],
                "seen": loc.what_is_seen[:200],
            }
        )
        log.info(
            "Localized C%02d '%s': clip [%.1f-%.1fs] -> [%.1f-%.1fs] payoff@%.1fs (%s)",
            m.crux_id,
            m.title,
            old[0],
            old[1],
            c.src_start_sec,
            c.src_end_sec,
            p_t,
            loc.what_is_seen[:100],
        )

    if changes:
        _resolve_overlaps_after_localization(part_plan, bounds)
    return changes


def _resolve_overlaps_after_localization(part_plan: Any, bounds: Any) -> None:
    """Keep clips chronological with zero repeated footage after re-anchoring (drop slivers < 2s)."""
    clips = sorted(part_plan.ordered_clips, key=lambda c: c.src_start_sec)
    out: list[Any] = []
    for c in clips:
        if out and c.src_start_sec < out[-1].src_end_sec:
            prev = out[-1]
            prev_pk = prev.peak_moment_sec if prev.peak_moment_sec is not None else prev.src_end_sec
            c_pk = c.peak_moment_sec if c.peak_moment_sec is not None else c.src_start_sec
            # Split so each clip keeps its own payoff (prev payoff + 1.8s aftermath when possible)
            split = max(prev.src_start_sec + 2.0, min(c_pk - 1.0, max(prev_pk + 1.8, c.src_start_sec)))
            prev.src_end_sec = round(min(prev.src_end_sec, split), 2)
            c.src_start_sec = round(max(c.src_start_sec, prev.src_end_sec), 2)
        if c.src_end_sec - c.src_start_sec >= 2.0:
            out.append(c)
        elif c.crux_ids and out:
            # Merge crux ids into the previous clip rather than losing them
            out[-1].crux_ids = list(dict.fromkeys([*out[-1].crux_ids, *c.crux_ids]))
    for i, c in enumerate(out, start=1):
        c.clip_id = i
    part_plan.ordered_clips = out


def enforce_part_budget(part_plan: Any, crux_moments: list[Any], max_total_sec: float) -> float:
    """Trim clips (never their payoff peaks) until the part's total clip time fits max_total_sec. Returns new total."""
    from pipeline import story_blueprint

    clips = list(part_plan.ordered_clips or [])
    must_ids = {int(m.crux_id) for m in crux_moments if getattr(m, "must_include", False)}

    def _total() -> float:
        return sum(c.src_end_sec - c.src_start_sec for c in clips)

    before = _total()
    if before <= max_total_sec:
        return before
    protected_roles = {"inciting_incident", "resolution_payoff", "turning_point_cliffhanger"}
    for _ in range(60):
        excess = _total() - max_total_sec
        if excess <= 0.2:
            break

        # Priority: non-crux clips first, then setup, then crux clips; longest first. Never below a sane floor.
        def _prio(c: Any) -> tuple[int, float]:
            is_must = bool(must_ids.intersection(int(i) for i in (c.crux_ids or [])))
            tier = 0 if not is_must else (1 if c.role == "setup" else (3 if c.role in protected_roles else 2))
            return (tier, -(c.src_end_sec - c.src_start_sec))

        trimmed = False
        for c in sorted(clips, key=_prio):
            floor = 4.0 if c.role == "setup" else 6.0
            avail = (c.src_end_sec - c.src_start_sec) - floor
            if avail < 0.4:
                continue
            if story_blueprint._trim_clip_preserving_peak(c, min(excess, avail, 2.0), floor):
                trimmed = True
                break
        if not trimmed:
            break
    after = _total()
    log.info("Part budget: trimmed clip total %.1fs -> %.1fs (cap %.1fs).", before, after, max_total_sec)
    return after
