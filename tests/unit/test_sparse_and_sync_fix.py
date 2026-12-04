"""Unit tests for 50% commentary density reduction and early-commentary sync fixes."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import yaml

from pipeline import chapter_commentator
from pipeline.models import ChapterCommentaryScript, CommentaryCue, ScriptBeat

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_cue(
    cid: int,
    start: float,
    text: str,
    emotion: str = "shocked",
    *,
    freeze: bool = False,
) -> CommentaryCue:
    return CommentaryCue(
        cue_id=cid,
        start_sec=start,
        max_duration_sec=2.6,
        text=text,
        emphasis_word="BRO",
        emotion=emotion,  # type: ignore[arg-type]
        pause_emotion="suspicious",
        freeze_frame=freeze,
        freeze_duration_sec=1.9 if freeze else 0.0,
    )


def test_config_yaml_enforces_sparse_commentary_and_post_action_lag() -> None:
    cfg = yaml.safe_load((_REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    cc = cfg["chapter_commentary"]
    assert 0.15 <= float(cc["min_commentary_share"]) <= 0.22
    assert float(cc["max_commentary_share"]) <= 0.40
    assert cc["target_commentary_share_range"] == [0.24, 0.34]
    assert float(cc["max_silent_gap_sec"]) >= 9.0
    assert float(cc["max_impact_gap_sec"]) >= 11.0
    assert float(cc["reaction_lag_sec"]) >= 0.60
    assert int(cc["min_distinct_emotions"]) == 5


def test_validator_accepts_sparse_script_and_rejects_dense_script() -> None:
    sparse_cues = [
        _make_cue(1, 0.0, "Popeye's very own garden trap backfires instantly here.", "shocked"),
        _make_cue(2, 9.5, "That carrot starter cord is pure chaotic sabotage.", "suspicious"),
        _make_cue(3, 19.0, "Wait—it gets way worse around that tree.", "laughing"),
        _make_cue(4, 29.0, "Free lawn haircut nobody ever ordered today.", "smug"),
        _make_cue(5, 39.0, "Bro got upholstered straight onto the barn wall.", "horrified", freeze=True),
        _make_cue(6, 49.0, "Ah yes, fighting underground genius with tap water.", "facepalm"),
        _make_cue(7, 59.5, "Every single sprout became a backyard fountain.", "disgusted"),
        _make_cue(8, 70.0, "Follow right now for Part three dropping tomorrow.", "hyped", freeze=True),
    ]
    silences = [
        ScriptBeat(type="silence", clip_start=14.0, clip_end=16.0, kiko_pose="shocked", sfx="pop"),
        ScriptBeat(type="silence", clip_start=34.0, clip_end=36.0, kiko_pose="laughing", sfx="bonk"),
        ScriptBeat(type="silence", clip_start=54.0, clip_end=56.2, kiko_pose="horrified", sfx="none"),
    ]
    sparse_script = ChapterCommentaryScript(
        part_number=2,
        genre="comedy",
        voice_name="en-US-ChristopherNeural",
        voice_rate="+8%",
        chapter_title="Popeye Part 2",
        top_headline="GOPHER RIGS LAWNMOWER TRAP",
        mid_cta="WHO WON ROUND TWO?",
        end_cta="FOLLOW FOR PART 3 • DROPS TOMORROW",
        cues=sparse_cues,
        beats=silences,
    )
    errs = chapter_commentator.validate_chapter_commentary(
        sparse_script,
        chapter_duration_sec=73.0,
        min_emotions=5,
        require_freeze_frames=True,
        min_commentary_share=0.18,
        max_commentary_share=0.38,
        max_silent_gap_sec=10.5,
        strict_virality=True,
        require_silent_beats=True,
        has_twist=False,
    )
    assert errs == [], f"Unexpected errors on sparse script: {errs}"

    # Dense 18-cue wall-to-wall script (~65% share) MUST be rejected above 38% ceiling.
    emotions = ["shocked", "laughing", "smug", "horrified", "facepalm", "hyped"]
    dense_cues = [
        _make_cue(
            i + 1,
            round(i * 3.9, 2),
            f"Wait—it gets even wilder on beat number {i + 1} with extra chatter today.",
            emotions[i % len(emotions)],
            freeze=(i in (8, 17)),
        )
        for i in range(18)
    ]
    dense_script = sparse_script.model_copy(update={"cues": dense_cues})
    dense_errs = chapter_commentator.validate_chapter_commentary(
        dense_script,
        chapter_duration_sec=73.0,
        min_emotions=5,
        require_freeze_frames=True,
        min_commentary_share=0.18,
        max_commentary_share=0.38,
        max_silent_gap_sec=10.5,
        strict_virality=False,
        require_silent_beats=False,
    )
    assert any("too high" in e.lower() and "38%" in e for e in dense_errs), dense_errs


def test_prune_excess_commentary_cues_preserves_hook_cta_and_freezes() -> None:
    emotions = ["shocked", "laughing", "smug", "horrified", "facepalm", "hyped"]
    cues = [
        _make_cue(
            i + 1,
            round(i * 3.6, 2),
            f"Funny reaction line number {i + 1} with extra talking words right now.",
            emotions[i % len(emotions)],
            freeze=(i in (9, 19)),
        )
        for i in range(20)
    ]
    timings = [
        {
            "cue_id": c.cue_id,
            "start_sec": c.start_sec,
            "end_sec": round(c.start_sec + 2.6, 2),
        }
        for c in cues
    ]
    script = ChapterCommentaryScript(
        part_number=2,
        genre="comedy",
        voice_name="en-US-ChristopherNeural",
        voice_rate="+8%",
        chapter_title="Popeye Part 2",
        top_headline="GOPHER RIGS LAWNMOWER TRAP",
        cues=cues,
    )
    pruned, dropped_ids = chapter_commentator.prune_excess_commentary_cues(
        script,
        73.0,
        max_share=0.38,
        target_share=0.34,
        max_gap_sec=10.5,
        timings=timings,
        expanded_duration_sec=80.0,
    )
    assert dropped_ids, "Expected excess mid-chapter cues to be pruned"
    assert len(pruned.cues) < len(cues)
    # Hook, CTA, and both freeze-frame roasts MUST survive intact.
    assert pruned.cues[0].text == cues[0].text
    assert pruned.cues[-1].text == cues[-1].text
    assert sum(1 for c in pruned.cues if c.freeze_frame) == 2
    assert [c.cue_id for c in pruned.cues] == list(range(1, len(pruned.cues) + 1))
    kept_talk = len(pruned.cues) * 2.6
    assert kept_talk / 80.0 <= 0.38


def test_audit_and_repair_cue_relevance_shifts_early_rewrites_caption_and_drops_unfixable(
    tmp_path: Path,
) -> None:
    dummy_video = tmp_path / "chapter_raw.mp4"
    dummy_video.write_bytes(b"00")
    dummy_img = tmp_path / "f1.jpg"
    dummy_img.write_bytes(b"ff")

    cues = [
        _make_cue(1, 0.0, "Popeye's trap backfires instantly here.", "shocked"),
        _make_cue(2, 10.0, "The gopher pulls the carrot string.", "suspicious"),
        _make_cue(3, 20.0, "Hallucinated rocket ship explodes offscreen.", "laughing"),
        _make_cue(4, 28.0, "The mower hits a barrel of nails!", "horrified"),
        _make_cue(5, 42.0, "Upholstered straight onto the barn wall.", "smug", freeze=True),
        _make_cue(6, 55.0, "Fighting rodents with tap water now.", "facepalm"),
        _make_cue(7, 70.0, "Follow for Part three tomorrow.", "hyped", freeze=True),
    ]
    timings = [
        {"cue_id": c.cue_id, "start_sec": c.start_sec, "placed_raw_sec": c.start_sec, "text": c.text, "freeze_frame": c.freeze_frame}
        for c in cues
    ]
    script = ChapterCommentaryScript(
        part_number=2,
        genre="comedy",
        voice_name="en-US-ChristopherNeural",
        voice_rate="+8%",
        chapter_title="Popeye Part 2",
        top_headline="GOPHER RIGS LAWNMOWER TRAP",
        cues=cues,
    )
    fake_response = {
        "verdicts": [
            # Cue 2: caption -> clean funny rewrite applied
            {
                "cue_id": 2,
                "timing_status": "ON_TIME",
                "visible_at_sec": 10.0,
                "matches": True,
                "is_caption": True,
                "reason": "Describes pulling the string.",
                "rewrite": "Tiny menace just voided that warranty.",
            },
            # Cue 3: NOT_VISIBLE and rewrite triggers screen narration -> DROPPED!
            {
                "cue_id": 3,
                "timing_status": "NOT_VISIBLE",
                "visible_at_sec": 0.0,
                "matches": False,
                "is_caption": False,
                "reason": "No rocket ship anywhere in frames.",
                "rewrite": "Look at that mower going wild in the yard!",
            },
            # Cue 4: TOO_EARLY (nail barrel appears at 31.2s in AFTER1) -> SHIFTED to 31.85s!
            {
                "cue_id": 4,
                "timing_status": "TOO_EARLY",
                "visible_at_sec": 31.2,
                "matches": False,
                "is_caption": False,
                "reason": "Nail barrel not visible until AFTER1 @ 31.2s.",
                "rewrite": "",
            },
            {"cue_id": 5, "timing_status": "ON_TIME", "visible_at_sec": 42.0, "matches": True, "is_caption": False, "reason": "ok", "rewrite": ""},
            {"cue_id": 6, "timing_status": "ON_TIME", "visible_at_sec": 55.0, "matches": True, "is_caption": False, "reason": "ok", "rewrite": ""},
        ]
    }
    with (
        patch.object(chapter_commentator, "_extract_labeled_frames", return_value=[dummy_img, dummy_img]),
        patch.object(chapter_commentator, "call_gemini_structured", return_value=fake_response),
    ):
        patched, rep = chapter_commentator.audit_and_repair_cue_relevance(
            dummy_video,
            script,
            timings,
            [],
            73.0,
            "Popeye",
            {},
            tmp_path,
            reaction_lag_sec=0.65,
        )

    assert rep["shifted"] == 1
    assert rep["rewritten"] == 1
    assert rep["dropped"] == 1
    assert len(patched.cues) == 6
    assert any(c.text == "Tiny menace just voided that warranty." for c in patched.cues)
    assert not any("rocket ship" in c.text for c in patched.cues)
    nail_cue = next(c for c in patched.cues if "barrel of nails" in c.text)
    assert nail_cue.start_sec == 31.85
    assert nail_cue.visual_event_sec == 31.2


def test_sync_audit_promotes_early_on_time_and_detects_parroted_timestamps(tmp_path: Path) -> None:
    dummy_proxy = tmp_path / "proxy.mp4"
    dummy_proxy.write_bytes(b"00")
    timings = [
        {"cue_id": 1, "placed_raw_sec": 0.0, "start_sec": 0.0, "end_sec": 2.0, "text": "Hook"},
        {"cue_id": 2, "placed_raw_sec": 10.12, "start_sec": 10.12, "end_sec": 12.1, "text": "A"},
        {"cue_id": 3, "placed_raw_sec": 20.34, "start_sec": 20.34, "end_sec": 22.3, "text": "B"},
        {"cue_id": 4, "placed_raw_sec": 30.56, "start_sec": 30.56, "end_sec": 32.5, "text": "C"},
        {"cue_id": 5, "placed_raw_sec": 40.78, "start_sec": 40.78, "end_sec": 42.7, "text": "D"},
        {"cue_id": 6, "placed_raw_sec": 70.0, "start_sec": 70.0, "end_sec": 72.0, "text": "CTA"},
    ]
    # 1. Lazy ON_TIME with observed_event_sec > raw_start + 0.45 -> promoted to TOO_EARLY.
    with patch.object(
        chapter_commentator,
        "call_gemini_structured",
        return_value={
            "verdicts": [
                {"cue_id": 2, "status": "ON_TIME", "observed_event_sec": 17.5, "reason": "happens at 17.5s"},
                {"cue_id": 3, "status": "ON_TIME", "observed_event_sec": 20.0, "reason": "ok"},
                {"cue_id": 4, "status": "ON_TIME", "observed_event_sec": 30.2, "reason": "ok"},
                {"cue_id": 5, "status": "ON_TIME", "observed_event_sec": 40.4, "reason": "ok"},
            ]
        },
    ):
        rep = chapter_commentator.audit_narration_scene_alignment(dummy_proxy, timings, 73.0, {})
    assert rep["too_early_count"] == 1
    assert rep["passed"] is False
    assert rep["parroted_timestamps"] is False

    # apply_too_early_shifts supports shifts up to 10.0s (10.12s -> 18.15s = +8.03s).
    script = ChapterCommentaryScript(
        part_number=2,
        genre="comedy",
        voice_name="en-US-ChristopherNeural",
        voice_rate="+8%",
        chapter_title="Test",
        top_headline="GOPHER RIGS TRAP",
        cues=[_make_cue(t["cue_id"], t["placed_raw_sec"], f"Line {t['cue_id']} short text.") for t in timings],
    )
    shifted_script, shifted_ids = chapter_commentator.apply_too_early_shifts(
        script, timings, rep, 73.0, reaction_lag_sec=0.65
    )
    assert shifted_ids == [2]
    assert shifted_script.cues[1].start_sec == 18.15

    # 2. All mid-chapter verdicts copying exact 2-decimal raw_start_sec -> parroted_timestamps=True.
    with patch.object(
        chapter_commentator,
        "call_gemini_structured",
        return_value={
            "verdicts": [
                {"cue_id": 2, "status": "ON_TIME", "observed_event_sec": 10.12, "reason": "ok"},
                {"cue_id": 3, "status": "ON_TIME", "observed_event_sec": 20.34, "reason": "ok"},
                {"cue_id": 4, "status": "ON_TIME", "observed_event_sec": 30.56, "reason": "ok"},
                {"cue_id": 5, "status": "ON_TIME", "observed_event_sec": 40.78, "reason": "ok"},
            ]
        },
    ):
        rep_parrot = chapter_commentator.audit_narration_scene_alignment(dummy_proxy, timings, 73.0, {})
    assert rep_parrot["parroted_timestamps"] is True
