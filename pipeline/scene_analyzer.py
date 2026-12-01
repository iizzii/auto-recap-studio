"""Multimodal Best-Scene, Funny/Action Highlight & Audio-Impact Pinpointer.

Combines:
1. Real PySceneDetect shot boundaries inside [bounds.story_start_sec, bounds.story_end_sec]
2. Fast FFmpeg 8kHz mono PCM audio energy / local impact-spike envelope (catches slapstick
   thwacks, crashes, shrieks, explosions & orchestral punchline stings in < 1 second!)
3. Dense OpenCV motion & brightness profiling (pinpoints exact peak motion & flags dark/static shots)
4. Cross-matching against `StoryAnalysis.crux_moments` & `raw_beat_log`

Produces:
- `SceneAnalysisReport` (`scene_analysis.json`) with per-scene `funny_score`, `action_score`,
  `story_importance`, `audio_energy_score`, `composite_score`, and `is_filler` flags
- Cut-snapped, peak-preserving `crux_refined_windows` ensuring EVERY crux moment keeps both its
  setup lead-in (`>= 1.8s` before `peak_moment_sec`) AND its payoff/reaction tail (`>= 1.6s` after!)
- Enriched `SceneEntry` log replacing blind 15-second midpoint thumbnails.
"""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from pipeline import chapter_slicer, content_bounds, ffutil
from pipeline.models import (
    ContentBounds,
    CruxMoment,
    SceneAnalysisReport,
    SceneEntry,
    ScoredScene,
    StoryAnalysis,
)

log = logging.getLogger(__name__)


def extract_audio_energy_envelope(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    *,
    bin_sec: float = 0.5,
) -> list[tuple[float, float, float]]:
    """Return [(center_time_sec, rms_dbfs, spike_score_0_to_10), ...] via one fast FFmpeg PCM pipe."""
    lo = max(0.0, float(start_sec))
    hi = max(lo + 0.5, float(end_sec))
    dur = hi - lo
    if not video_path.exists() or not ffutil.has_audio(video_path):
        return []

    sample_rate = 8000
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        f"{lo:.2f}",
        "-t",
        f"{dur:.2f}",
        "-i",
        str(video_path),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "s16le",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, check=False, timeout=60)
        if proc.returncode != 0 or not proc.stdout:
            return []
        samples = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    except Exception as exc:
        log.warning("Audio energy envelope extraction failed (%s); using neutral scores.", exc)
        return []

    bin_samples = max(1, int(round(sample_rate * bin_sec)))
    n_bins = len(samples) // bin_samples
    if n_bins <= 0:
        return []

    trimmed = samples[: n_bins * bin_samples].reshape(n_bins, bin_samples)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-10)
    dbfs = 20.0 * np.log10(np.maximum(rms, 1e-5))

    # Local spike prominence: how strongly each 0.5s bin pops above the surrounding ~8s median
    win_half = max(2, int(round(4.0 / bin_sec)))
    global_p50 = float(np.median(dbfs))
    envelope: list[tuple[float, float, float]] = []
    for i in range(n_bins):
        w_lo = max(0, i - win_half)
        w_hi = min(n_bins, i + win_half + 1)
        local_base = float(np.median(dbfs[w_lo:w_hi]))
        db_val = float(dbfs[i])
        delta_local = max(0.0, db_val - local_base)
        delta_global = max(0.0, db_val - global_p50)
        # Combines transient impact spike (thwack/crash/sting) + elevated action loudness
        score = min(10.0, max(0.0, 3.0 + delta_local * 0.52 + delta_global * 0.22))
        if db_val < -48.0:
            score = min(score, 1.0)
        t_center = round(lo + (i + 0.5) * bin_sec, 2)
        envelope.append((t_center, round(db_val, 1), round(score, 2)))
    return envelope


def _audio_stats_in_range(
    envelope: list[tuple[float, float, float]],
    start_sec: float,
    end_sec: float,
) -> tuple[float, float, float]:
    """Return (peak_dbfs, max_spike_score, peak_time_sec) inside [start_sec, end_sec]."""
    pts = [p for p in envelope if start_sec <= p[0] <= end_sec]
    if not pts:
        return (-24.0, 5.0, round(0.5 * (start_sec + end_sec), 2))
    best = max(pts, key=lambda p: (p[2], p[1]))
    return (float(best[1]), float(best[2]), float(best[0]))


def _snap_to_nearest_cut(
    t: float,
    cuts: list[float],
    max_delta_sec: float = 1.5,
) -> float:
    """Snap timestamp `t` to the nearest real PySceneDetect shot boundary within ±max_delta_sec."""
    if not cuts:
        return round(t, 2)
    nearest = min(cuts, key=lambda c: abs(c - t))
    if abs(nearest - t) <= max_delta_sec:
        return round(nearest, 2)
    return round(t, 2)


_IMPACT_CRUX_CATEGORIES: frozenset[str] = frozenset(
    {
        "villain_defeat",
        "comedy_gag",
        "action_setpiece",
        "inciting_offense",
        "climax",
    }
)


def refine_crux_windows(
    crux_moments: list[CruxMoment],
    scene_cuts: list[float],
    audio_envelope: list[tuple[float, float, float]],
    bounds: ContentBounds,
    *,
    lead_in_sec: float = 2.0,
    reaction_tail_sec: float = 1.8,
    max_window_sec: float = 10.5,
    impact_max_window_sec: float = 18.0,
    impact_tail_sec: float = 4.5,
) -> tuple[list[CruxMoment], dict[str, tuple[float, float]]]:
    """Snap every CruxMoment to shot cuts, anchoring impact beats on the PAYOFF hit while keeping the trigger in frame.

    Chain-reaction gags (arrow fired -> rope released -> log swings -> log HITS squirrel) are often reported with the
    peak on the trigger. The actual punchline is the last big impact, so we anchor `peak_moment_sec` on the latest
    major audio spike inside the window and frame [trigger - lead-in, payoff + aftermath] (up to 18s).
    """
    refined: list[CruxMoment] = []
    window_map: dict[str, tuple[float, float]] = {}

    for m in crux_moments:
        lo_s, hi_e = content_bounds.clamp_range_to_bounds(m.start_sec, m.end_sec, bounds)
        peak = max(lo_s, min(hi_e, float(m.peak_moment_sec)))
        is_impact = m.category in _IMPACT_CRUX_CATEGORIES
        trigger_t = peak

        if audio_envelope and is_impact:
            # 1. If a sharp audio SFX impact spike sits within +-1.6s of the reported peak, lock onto it!
            _, spk, spk_t = _audio_stats_in_range(
                audio_envelope, max(lo_s, peak - 1.6), min(hi_e, peak + 1.6)
            )
            if spk >= 7.5:
                peak = round(spk_t, 2)
            trigger_t = peak

            # 2. Catch major trailing slapstick hits (log smack, crash, slam) landing up to +4.5s past hi_e!
            fwd_hi = min(float(bounds.story_end_sec), hi_e + impact_tail_sec)
            if fwd_hi > hi_e + 0.5:
                _, fwd_spk, fwd_t = _audio_stats_in_range(audio_envelope, hi_e + 0.1, fwd_hi)
                if fwd_spk >= 8.2:
                    hi_e = round(min(float(bounds.story_end_sec), fwd_t + 2.2), 2)

            # 3. Payoff anchoring: the punchline is the LAST major impact, not the trigger that set it off
            cur_spk = _audio_stats_in_range(audio_envelope, peak - 0.5, peak + 0.5)[1]
            later = (
                [p for p in audio_envelope if peak + 1.5 < p[0] <= hi_e and p[2] >= 8.0]
                if m.category in {"villain_defeat", "comedy_gag", "action_setpiece"}
                else []
            )
            if later:
                payoff = max(later, key=lambda p: p[0])
                if payoff[2] >= cur_spk - 0.6:
                    peak = round(payoff[0], 2)
                    hi_e = round(min(float(bounds.story_end_sec), max(hi_e, peak + 3.0)), 2)

        # Snap start/end gently to nearby PySceneDetect boundaries so cuts feel crisp, never mid-motion
        snapped_s = _snap_to_nearest_cut(lo_s, scene_cuts, max_delta_sec=1.5)
        snapped_e = _snap_to_nearest_cut(hi_e, scene_cuts, max_delta_sec=1.5)

        # Guarantee minimum setup lead-in BEFORE peak and reaction/aftermath tail AFTER peak!
        eff_tail = max(reaction_tail_sec, 2.8) if is_impact else reaction_tail_sec
        min_req_s = max(float(bounds.story_start_sec), min(peak, trigger_t) - lead_in_sec)
        min_req_e = min(float(bounds.story_end_sec), peak + eff_tail)
        if snapped_s > min_req_s:
            snapped_s = round(min_req_s, 2)
        if snapped_e < min_req_e:
            snapped_e = round(min_req_e, 2)

        # Window trim when bloated: keep the trigger wind-up (chain gags) + full impact & aftermath after the payoff
        eff_max_win = max(max_window_sec, impact_max_window_sec) if is_impact else max_window_sec
        if snapped_e - snapped_s > eff_max_win:
            if m.category == "resolution_payoff":
                snapped_s = round(max(snapped_s, snapped_e - eff_max_win), 2)
            else:
                if is_impact and peak - trigger_t > 1.5:
                    target_pre = min(eff_max_win - eff_tail, (peak - trigger_t) + lead_in_sec)
                elif is_impact:
                    target_pre = min(3.4, max(lead_in_sec, eff_max_win * 0.25))
                else:
                    target_pre = min(3.8, max(lead_in_sec, eff_max_win * 0.35))
                target_post = max(eff_tail, eff_max_win - target_pre)
                desired_s = max(snapped_s, peak - target_pre)
                desired_e = min(snapped_e, peak + target_post)
                # Redistribute any unused budget toward aftermath tail first, then remaining setup lead-in
                slack = eff_max_win - (desired_e - desired_s)
                if slack > 0.2:
                    add_e = min(slack, max(0.0, snapped_e - desired_e))
                    desired_e += add_e
                    slack -= add_e
                if slack > 0.2:
                    add_s = min(slack, max(0.0, desired_s - snapped_s))
                    desired_s -= add_s
                snapped_s = round(max(float(bounds.story_start_sec), desired_s), 2)
                snapped_e = round(min(float(bounds.story_end_sec), desired_e), 2)

        snapped_s, snapped_e = content_bounds.clamp_range_to_bounds(snapped_s, snapped_e, bounds)
        peak = round(max(snapped_s, min(snapped_e, peak)), 2)
        window_map[str(m.crux_id)] = (snapped_s, snapped_e)
        refined.append(
            m.model_copy(
                update={
                    "start_sec": snapped_s,
                    "end_sec": snapped_e,
                    "peak_moment_sec": peak,
                }
            )
        )

    return refined, window_map


def detect_full_scene_cuts(
    video_path: Path,
    bounds: ContentBounds,
    work_dir: Path,
    *,
    mock_mode: bool = False,
) -> list[float]:
    """Detect real visual shot boundaries across [bounds.story_start_sec, bounds.story_end_sec] via PySceneDetect."""
    if mock_mode or not video_path.exists():
        return []
    cache_path = work_dir / "full_story_scene_cuts.json"
    cuts = chapter_slicer._detect_scene_cuts(
        video_path,
        float(bounds.story_start_sec),
        float(bounds.story_end_sec),
        cache_path=cache_path,
    )
    log.info(
        "PySceneDetect found %d shot cut(s) inside [%.1fs, %.1fs].",
        len(cuts),
        bounds.story_start_sec,
        bounds.story_end_sec,
    )
    return cuts


def _build_scene_intervals(
    bounds: ContentBounds,
    scene_cuts: list[float],
    beat_log: list[SceneEntry],
    crux_moments: list[CruxMoment],
    *,
    min_scene_sec: float = 3.5,
    max_scene_sec: float = 12.0,
    max_scenes: int = 75,
) -> list[tuple[float, float]]:
    """Build shot-aligned chronological scene intervals incorporating PySceneDetect cuts & crux boundaries."""
    lo = float(bounds.story_start_sec)
    hi = float(bounds.story_end_sec)
    span = max(2.0, hi - lo)
    if span <= min_scene_sec * 1.5:
        return [(round(lo, 2), round(hi, 2))]

    anchors = [lo, hi]
    for c in scene_cuts:
        if lo + 1.0 < c < hi - 1.0:
            anchors.append(float(c))
    # Ensure every crux boundary is represented as a clean interval edge
    for m in crux_moments:
        if lo + 0.5 < m.start_sec < hi - 0.5:
            anchors.append(float(m.start_sec))
        if lo + 0.5 < m.end_sec < hi - 0.5:
            anchors.append(float(m.end_sec))
    if len(anchors) <= 4 and beat_log:
        for b in beat_log:
            if lo + 1.0 < b.start_sec < hi - 1.0:
                anchors.append(float(b.start_sec))

    anchors = sorted(anchors)
    merged: list[tuple[float, float]] = []
    cur_s = anchors[0]
    for nxt in anchors[1:]:
        if nxt - cur_s < min_scene_sec and nxt < hi:
            continue
        merged.append((round(cur_s, 2), round(nxt, 2)))
        cur_s = nxt
    if not merged:
        merged = [(round(lo, 2), round(hi, 2))]
    elif merged[-1][1] < hi - 0.5:
        merged[-1] = (merged[-1][0], round(hi, 2))

    # Split overly long continuous intervals so silent action beats inside long takes stay visible
    eff_max = max(max_scene_sec, span / float(max(12, max_scenes - 8)))
    dense: list[tuple[float, float]] = []
    for s, e in merged:
        dur = e - s
        if dur > eff_max:
            n_sub = max(2, int(round(dur / eff_max)))
            step = dur / n_sub
            for k in range(n_sub):
                dense.append((round(s + k * step, 2), round(min(e, s + (k + 1) * step), 2)))
        else:
            dense.append((s, e))

    while len(dense) > max_scenes:
        best_i = min(range(len(dense) - 1), key=lambda i: dense[i + 1][1] - dense[i][0])
        dense[best_i] = (dense[best_i][0], dense[best_i + 1][1])
        dense.pop(best_i + 1)
    return dense


def _overlap_sec(a_s: float, a_e: float, b_s: float, b_e: float) -> float:
    return max(0.0, min(a_e, b_e) - max(a_s, b_s))


def analyze_scenes(
    video_path: Path,
    bounds: ContentBounds,
    story_analysis: StoryAnalysis,
    work_dir: Path,
    project_dir: Path,
    config: dict[str, Any],
    *,
    dialogue_segments: list[dict[str, Any]] | None = None,
    raw_scene_cuts: list[float] | None = None,
    mock_mode: bool = False,
    force: bool = False,
) -> tuple[SceneAnalysisReport, StoryAnalysis]:
    """Score every scene using PySceneDetect + audio impact spikes + OpenCV motion + StoryAnalysis crux moments.

    Returns `(SceneAnalysisReport, refined_story_analysis)` where `refined_story_analysis.crux_moments`
    have cut-snapped, peak-preserving windows.
    """
    cache_path = project_dir / "scene_analysis.json"
    if cache_path.exists() and not force:
        try:
            loaded = SceneAnalysisReport(**json.loads(cache_path.read_text(encoding="utf-8")))
            if loaded.scenes:
                updated_crux = []
                for m in story_analysis.crux_moments:
                    win = loaded.crux_refined_windows.get(str(m.crux_id))
                    if win and win[1] > win[0]:
                        pk = max(win[0], min(win[1], m.peak_moment_sec))
                        updated_crux.append(m.model_copy(update={"start_sec": win[0], "end_sec": win[1], "peak_moment_sec": round(pk, 2)}))
                    else:
                        updated_crux.append(m)
                return loaded, story_analysis.model_copy(update={"crux_moments": updated_crux})
        except Exception as exc:
            log.warning("Cached %s invalid (%s); regenerating SceneAnalysisReport.", cache_path, exc)

    cuts = (
        sorted(float(c) for c in raw_scene_cuts if bounds.story_start_sec < float(c) < bounds.story_end_sec)
        if raw_scene_cuts
        else detect_full_scene_cuts(video_path, bounds, work_dir, mock_mode=mock_mode)
    )
    audio_env = (
        []
        if mock_mode
        else extract_audio_energy_envelope(video_path, bounds.story_start_sec, bounds.story_end_sec, bin_sec=0.5)
    )

    refined_crux, crux_win_map = refine_crux_windows(
        story_analysis.crux_moments,
        cuts,
        audio_env,
        bounds,
    )
    refined_analysis = story_analysis.model_copy(update={"crux_moments": refined_crux})

    intervals = _build_scene_intervals(bounds, cuts, story_analysis.raw_beat_log, refined_crux)
    dlg = dialogue_segments or []
    scored_scenes: list[ScoredScene] = []

    cap = cv2.VideoCapture(str(video_path)) if video_path.exists() else None
    try:
        for idx, (s, e) in enumerate(intervals, start=1):
            dur = max(0.5, round(e - s, 2))
            # OpenCV visual sampling (3-5 frames per scene for accurate motion peak & luma)
            mean_luma = 110.0
            motion_score = 5.0
            peak_motion_sec = round(0.5 * (s + e), 2)
            if cap is not None and cap.isOpened():
                n_samp = 3 if dur <= 5.0 else (4 if dur <= 9.0 else 5)
                ts_list = [s + dur * (k + 0.5) / n_samp for k in range(n_samp)]
                grays: list[tuple[float, np.ndarray]] = []
                for ts in ts_list:
                    cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
                    ok, fr = cap.read()
                    if ok and fr is not None:
                        g = cv2.cvtColor(cv2.resize(fr, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                        grays.append((ts, g))
                if grays:
                    mean_luma = float(np.mean([g.mean() for _, g in grays]))
                if len(grays) >= 2:
                    pair_diffs: list[tuple[float, float]] = []
                    for k in range(len(grays) - 1):
                        d_val = float(
                            np.abs(grays[k + 1][1].astype(np.float32) - grays[k][1].astype(np.float32)).mean()
                        )
                        pair_diffs.append((0.5 * (grays[k][0] + grays[k + 1][0]), d_val))
                    motion_score = float(np.mean([d for _, d in pair_diffs]))
                    peak_motion_sec = round(max(pair_diffs, key=lambda x: x[1])[0], 2)

            peak_db, audio_score, peak_audio_sec = _audio_stats_in_range(audio_env, s, e)

            # Match against refined CruxMoments & raw video-watched beat_log
            matched_crux = [m for m in refined_crux if _overlap_sec(s, e, m.start_sec, m.end_sec) >= 0.8]
            matched_beats = [b for b in story_analysis.raw_beat_log if _overlap_sec(s, e, b.start_sec, b.end_sec) >= 0.8]

            if matched_crux:
                funny_s = float(max(m.funny_score for m in matched_crux))
                action_s = float(max(m.action_score for m in matched_crux))
                imp_s = float(max(m.importance_score for m in matched_crux))
                top_m = max(matched_crux, key=lambda m: (m.must_include, m.importance_score + m.funny_score + m.action_score))
                summary = f"[{top_m.category.upper()}: {top_m.title}] {top_m.what_happens}"
                chars = list(dict.fromkeys(c for m in matched_crux for c in m.characters_involved))[:6]
                best_ws, best_we = top_m.start_sec, top_m.end_sec
                beat_marked_filler = False
            elif matched_beats:
                funny_s = float(max(b.funny_score for b in matched_beats))
                action_s = float(max(b.action_intensity for b in matched_beats))
                imp_s = round(max(2.0, min(7.0, 0.5 * (funny_s + action_s))), 1)
                top_b = max(matched_beats, key=lambda b: _overlap_sec(s, e, b.start_sec, b.end_sec))
                summary = top_b.summary
                chars = list(top_b.characters)[:6]
                best_ws, best_we = s, e
                beat_marked_filler = all(b.is_filler for b in matched_beats)
            else:
                funny_s = 2.0
                action_s = round(min(8.0, max(1.0, motion_score * 0.42)), 1)
                imp_s = 2.5
                summary = f"Transitional shot ({s:.1f}s-{e:.1f}s)"
                chars = []
                best_ws, best_we = s, e
                beat_marked_filler = True

            motion_norm = min(10.0, max(0.0, motion_score * 0.45))
            composite = round(
                min(
                    10.0,
                    0.35 * imp_s
                    + 0.25 * funny_s
                    + 0.25 * action_s
                    + 0.08 * motion_norm
                    + 0.07 * audio_score,
                ),
                2,
            )
            # Flag dead transitional B-roll (walking/grass/sky/static staring) strictly when NO crux overlaps!
            is_filler = (not matched_crux) and (
                beat_marked_filler
                or (funny_s <= 4.0 and action_s <= 4.0 and audio_score < 6.8 and motion_norm < 4.5)
                or (mean_luma < 26.0 and action_s <= 5.0)
            )

            dlg_bits = [
                str(d.get("text", "")).strip()
                for d in dlg
                if _overlap_sec(s, e, float(d.get("start", 0.0)), float(d.get("end", 0.0))) > 0.1
                and str(d.get("text", "")).strip()
            ]
            scored_scenes.append(
                ScoredScene(
                    scene_id=idx,
                    start_sec=s,
                    end_sec=e,
                    duration_sec=dur,
                    mean_luma=round(mean_luma, 1),
                    motion_score=round(motion_score, 2),
                    peak_motion_sec=peak_motion_sec,
                    audio_peak_db=round(peak_db, 1),
                    audio_energy_score=round(audio_score, 2),
                    peak_audio_sec=peak_audio_sec,
                    funny_score=round(funny_s, 1),
                    action_score=round(action_s, 1),
                    story_importance=round(imp_s, 1),
                    composite_score=composite,
                    is_filler=is_filler,
                    matched_crux_ids=[m.crux_id for m in matched_crux],
                    best_window_start_sec=round(best_ws, 2),
                    best_window_end_sec=round(best_we, 2),
                    summary=summary[:300],
                    characters=chars,
                    dialogue_excerpt=" ".join(dlg_bits)[:220],
                )
            )
    finally:
        if cap is not None:
            cap.release()

    top_funny = [
        sc.scene_id
        for sc in sorted(scored_scenes, key=lambda x: (x.funny_score, x.composite_score), reverse=True)
        if sc.funny_score >= 7.0
    ][:12]
    top_action = [
        sc.scene_id
        for sc in sorted(scored_scenes, key=lambda x: (x.action_score, x.audio_energy_score, x.motion_score), reverse=True)
        if sc.action_score >= 7.0
    ][:12]
    filler_ids = [sc.scene_id for sc in scored_scenes if sc.is_filler]

    report = SceneAnalysisReport(
        base_slug=story_analysis.base_slug,
        scene_cuts_sec=[round(c, 2) for c in cuts],
        scenes=scored_scenes,
        top_funny_scene_ids=top_funny,
        top_action_scene_ids=top_action,
        filler_scene_ids=filler_ids,
        crux_refined_windows=crux_win_map,
    )

    project_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    rep_json = report.model_dump_json(indent=2) + "\n"
    cache_path.write_text(rep_json, encoding="utf-8")
    (work_dir / "scene_analysis.json").write_text(rep_json, encoding="utf-8")
    # Update story_analysis.json with the refined cut-snapped crux windows too
    sa_json = refined_analysis.model_dump_json(indent=2) + "\n"
    (project_dir / "story_analysis.json").write_text(sa_json, encoding="utf-8")
    (work_dir / "story_analysis.json").write_text(sa_json, encoding="utf-8")

    log.info(
        "SceneAnalysis COMPLETE for '%s': %d scenes (%d cuts, %d top-funny, %d top-action, %d filler flagged).",
        story_analysis.base_slug,
        len(scored_scenes),
        len(cuts),
        len(top_funny),
        len(top_action),
        len(filler_ids),
    )
    return report, refined_analysis


def build_enriched_scene_log(report: SceneAnalysisReport) -> list[SceneEntry]:
    """Convert a multimodal `SceneAnalysisReport` into rich `SceneEntry` items for `StoryBlueprint`."""
    return [
        SceneEntry(
            scene_id=sc.scene_id,
            start_sec=sc.start_sec,
            end_sec=sc.end_sec,
            summary=sc.summary,
            characters=list(sc.characters),
            action_intensity=round(max(sc.action_score, sc.composite_score), 1),
            funny_score=sc.funny_score,
            audio_energy_score=sc.audio_energy_score,
            mean_luma=sc.mean_luma,
            motion_score=sc.motion_score,
            is_filler=sc.is_filler,
            matched_crux_ids=list(sc.matched_crux_ids),
            dialogue_excerpt=sc.dialogue_excerpt,
        )
        for sc in report.scenes
    ]
