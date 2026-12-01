"""Unit tests for the Story-First refactoring: ContentBounds, StoryBlueprint, 0.0s Viral Hook, QA Validator & Truthful Badges."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from pipeline import chapter_composer, content_bounds, story_blueprint, viral_packager
from pipeline.models import (
    ContentBounds,
    KikoViralHook,
    PartBlueprintPlan,
    PlannedClip,
    StoryBeatRole,
    StoryBlueprint,
)
from scripts.validate_story_pipeline import run_validation, synthesize_test_film


def test_content_bounds_strips_intro_and_scrolling_end_credits(tmp_path: Path) -> None:
    """Visual ContentBounds must strip the 4s dark intro and 14s upward-scrolling end credits."""
    sample_mp4 = synthesize_test_film(tmp_path / "film.mp4", fps=5)
    bounds = content_bounds.detect_visual_content_bounds(
        sample_mp4,
        video_duration_sec=58.0,
        max_head_pct=0.12,
        max_tail_pct=0.35,
    )
    assert 3.0 <= bounds.story_start_sec <= 8.0
    assert bounds.credits_start_sec is not None
    assert 41.0 <= bounds.credits_start_sec <= 47.0
    assert bounds.story_end_sec <= 46.0

    # Clamp helper never allows any timestamp into credits
    cs, ce = content_bounds.clamp_range_to_bounds(38.0, 56.0, bounds)
    assert cs >= bounds.story_start_sec
    assert ce <= bounds.story_end_sec


def test_sanitize_story_blueprint_clamps_bounds_enforces_inciting_resolution_and_strips_lying_badges() -> None:
    """sanitize_story_blueprint hard-clamps credits, forces inciting_incident & resolution_payoff, and strips Part 1 ending badges."""
    bounds = ContentBounds(
        video_duration_sec=600.0,
        story_start_sec=18.0,
        story_end_sec=480.0,
        credits_start_sec=482.0,
        detection_method="hybrid",
    )
    raw_bp = StoryBlueprint(
        base_slug="big_buck_bunny",
        work_title="Big Buck Bunny",
        genre="comedy",
        content_bounds=bounds,
        logline="A gentle giant bunny gets revenge on three forest bullies who squash his butterfly.",
        characters=["Giant Bunny", "Three Forest Bullies"],
        setup=StoryBeatRole(role="setup", start_sec=18.0, end_sec=35.0, description="Bunny enjoys sunny morning."),
        inciting_incident=StoryBeatRole(
            role="inciting_incident", start_sec=120.0, end_sec=134.0, description="Bullies squash bunny's butterfly."
        ),
        rising_action=[
            StoryBeatRole(role="rising_action", start_sec=210.0, end_sec=240.0, description="Bunny builds forest traps."),
        ],
        turning_point_cliffhanger=StoryBeatRole(
            role="turning_point_cliffhanger", start_sec=290.0, end_sec=305.0, description="Bunny locks eyes on bullies."
        ),
        climax=StoryBeatRole(role="climax", start_sec=380.0, end_sec=420.0, description="Traps defeat all three bullies."),
        resolution_payoff=StoryBeatRole(
            role="resolution_payoff", start_sec=465.0, end_sec=479.0, description="Bunny flies the leader as a kite."
        ),
        part_plans=[
            PartBlueprintPlan(
                part_number=1,
                total_parts=2,
                top_headline="HE PICKED THE WRONG BUNNY",
                act_goal="Setup + Inciting Incident + Trap Prep",
                kiko_viral_hook=KikoViralHook(
                    hook_text="These three bullies just ruined the wrong bunny's morning.",
                    hook_visual_clip_start=5.0,  # Inside intro -> MUST be clamped >= 18.0!
                    hook_visual_clip_end=8.0,
                    kiko_emotion_state="shocked",
                    hook_duration_sec=2.4,
                ),
                ordered_clips=[
                    PlannedClip(
                        clip_id=1,
                        role="setup",
                        src_start_sec=18.0,
                        src_end_sec=48.0,  # 30s slow setup bloat -> MUST be trimmed <= 8.5s!
                        visual_description="Bunny wakes up slowly",
                        story_purpose="Setup",
                    ),
                    PlannedClip(
                        clip_id=2,
                        role="turning_point_cliffhanger",
                        src_start_sec=285.0,
                        src_end_sec=305.0,
                        visual_description="Traps armed",
                        story_purpose="Cliffhanger",
                    ),
                ],
                cliffhanger_or_payoff_summary="Traps are ready for Part 2.",
                verified_callout_badge="WAIT FOR THE ENDING",  # LYING BADGE on Part 1 -> MUST be stripped!
                callout_trigger_role="inciting_incident",
            ),
            PartBlueprintPlan(
                part_number=2,
                total_parts=2,
                top_headline="KARMA JUST FLEW A KITE",
                act_goal="Payback + Resolution",
                kiko_viral_hook=KikoViralHook(
                    hook_text="Remember those bullies? Now every trap goes off at once!",
                    hook_visual_clip_start=390.0,
                    hook_visual_clip_end=392.6,
                    kiko_emotion_state="hyped",
                    hook_duration_sec=2.4,
                ),
                ordered_clips=[
                    PlannedClip(
                        clip_id=1,
                        role="climax",
                        src_start_sec=380.0,
                        src_end_sec=420.0,
                        visual_description="Bullies hit traps",
                        story_purpose="Climax",
                    ),
                    PlannedClip(
                        clip_id=2,
                        role="rising_action",
                        src_start_sec=475.0,
                        src_end_sec=560.0,  # LEAKS INTO CREDITS (>480s) -> MUST be hard-clamped <= 480s!
                        visual_description="Credits leak test",
                        story_purpose="Should be clamped",
                    ),
                ],
                cliffhanger_or_payoff_summary="Ringleader becomes a kite.",
                verified_callout_badge="RATE THIS PAYBACK 1-10",
                callout_trigger_role="resolution_payoff",
            ),
        ],
    )

    clean = story_blueprint.sanitize_story_blueprint(raw_bp, total_parts=2)
    p1, p2 = clean.part_plans[0], clean.part_plans[1]

    # 1. Hard bounds clamping across BOTH parts (zero intro/credit leakage)
    for pp in (p1, p2):
        assert pp.kiko_viral_hook.hook_visual_clip_start >= bounds.story_start_sec
        assert pp.kiko_viral_hook.hook_visual_clip_end <= bounds.story_end_sec
        assert not content_bounds.assert_clips_within_bounds(
            [(c.src_start_sec, c.src_end_sec) for c in pp.ordered_clips],
            bounds,
        )

    # 2. Part 1 has mandatory inciting_incident, trimmed setup <= 9s, and NO lying "WAIT FOR THE ENDING" badge
    assert any(c.role == "inciting_incident" for c in p1.ordered_clips)
    setup_dur = sum(c.src_end_sec - c.src_start_sec for c in p1.ordered_clips if c.role == "setup")
    assert setup_dur <= 9.0
    assert p1.verified_callout_badge is None or "ENDING" not in p1.verified_callout_badge.upper()

    # 3. Part 2 has mandatory resolution_payoff and total clips fit tight Short budget (<= 55s)
    assert any(c.role == "resolution_payoff" for c in p2.ordered_clips)
    assert sum(c.src_end_sec - c.src_start_sec for c in p1.ordered_clips) <= 56.0
    assert sum(c.src_end_sec - c.src_start_sec for c in p2.ordered_clips) <= 56.0


def test_viral_packager_omits_lying_opening_pills_and_syncs_verified_badge(tmp_path: Path) -> None:
    """enhance_reel_for_virality must NOT inject lying 'WAIT FOR THE ENDING' pills and must honor verified mid_badge_start_sec."""
    in_mp4 = tmp_path / "in.mp4"
    in_mp4.write_bytes(b"fake")
    out_mp4 = tmp_path / "out.mp4"
    vpkg = viral_packager.generate_viral_package(
        work_title="Big Buck Bunny",
        part=1,
        total_parts=2,
        headline="HE PICKED THE WRONG BUNNY",
        cliffhanger="Traps are ready.",
        cues_text="- Bullies ruined his morning.",
        attribution_text="CC BY",
        genre="comedy",
        config={},
        mock_llm=True,
    )
    captured_cmds: list[list[str]] = []

    def _fake_run(cmd: list[str], **kwargs: object) -> object:
        captured_cmds.append(list(cmd))
        out_mp4.write_bytes(b"rendered")
        return object()

    with (
        patch("pipeline.ffutil.duration", return_value=52.0),
        patch("pipeline.ffutil.run", side_effect=_fake_run),
    ):
        viral_packager.enhance_reel_for_virality(
            in_mp4,
            out_mp4,
            tmp_path / "work",
            part=1,
            total_parts=2,
            genre="comedy",
            viral_pkg=vpkg,
            config={},
            append_spoken_outro=False,
            opening_pill_label=None,
            mid_badge_label="RATE THIS TRAP 1-10",
            mid_badge_start_sec=28.5,
        )

    assert not (tmp_path / "work" / "opening_hook_pill.png").exists()
    assert (tmp_path / "work" / "mid_comment_badge.png").exists()
    assert captured_cmds
    fc_idx = captured_cmds[0].index("-filter_complex") + 1
    fc_str = captured_cmds[0][fc_idx]
    assert "between(t,28.50,32.70)" in fc_str


def test_smart_subject_center_horizontal_crop_in_filtergraph() -> None:
    """_build_movie_stage_filter must emit pure-integer subject-centered crop coordinates (zero unescaped commas)."""
    flt = chapter_composer._build_movie_stage_filter(
        1920, 1080, "", stage_w=1080, stage_h=840, subject_center_x=0.62
    )
    assert "scale=1492:840,crop=1080:840:385:0," in flt
    assert "min(" not in flt and "max(" not in flt


def test_full_dry_run_story_first_validator_script() -> None:
    """scripts/validate_story_pipeline.py passes all positive & negative regression assertions."""
    rep = run_validation()
    assert rep["status"] == "PASSED"
    assert rep["blueprint_parts"] == 2
    assert rep["negative_cases_caught"]["credits_leak"] >= 1
    assert rep["negative_cases_caught"]["bad_hook"] >= 1
    assert rep["negative_cases_caught"]["broken_story_and_lying_badge"] >= 1
    assert rep["negative_cases_caught"]["dead_air_and_bloat"] >= 1


def test_surgical_dead_air_gap_filler_closes_gaps_across_freeze_offset() -> None:
    """fill_dead_air_gaps_surgically maps expanded gaps back to raw seconds and closes >2.5s gaps cleanly."""
    from pipeline import chapter_commentator
    from pipeline.models import ChapterCommentaryScript, CommentaryCue

    script = ChapterCommentaryScript(
        genre="comedy",
        voice_name="en-US-ChristopherNeural",
        voice_rate="+8%",
        chapter_title="Part 1",
        top_headline="HE PICKED THE WRONG BUNNY",
        cues=[
            CommentaryCue(
                cue_id=1, start_sec=0.0, visual_event_sec=0.0, visual_event_end_sec=2.5,
                max_duration_sec=2.5, text="They picked the wrong giant bunny today!",
                emphasis_word="WRONG", emotion="shocked", pause_emotion="suspicious",
            ),
            CommentaryCue(
                cue_id=2, start_sec=10.0, visual_event_sec=9.5, visual_event_end_sec=12.0,
                max_duration_sec=2.5, text="Freeze right there on that butterfly squash.",
                emphasis_word="SQUASH", emotion="horrified", pause_emotion="shocked",
                freeze_frame=True, freeze_duration_sec=3.0,
            ),
            CommentaryCue(
                cue_id=3, start_sec=18.0, visual_event_sec=12.0, visual_event_end_sec=20.0,
                max_duration_sec=2.5, text="Now he marches into the woods for payback.",
                emphasis_word="PAYBACK", emotion="smug", pause_emotion="suspicious",
            ),
        ],
    )
    freezes = [{"raw_time_sec": 10.0, "expanded_start_sec": 10.0, "expanded_end_sec": 13.0, "freeze_dur_sec": 3.0}]
    # Expanded gap between cue 2 (ends 12.6s) and cue 3 (starts 21.0s) is 8.4s -> should insert 2 raw cues in (10..18s)
    timings = [
        {"cue_id": 1, "start_sec": 0.0, "end_sec": 2.3, "text": script.cues[0].text},
        {"cue_id": 2, "start_sec": 10.1, "end_sec": 12.6, "text": script.cues[1].text},
        {"cue_id": 3, "start_sec": 21.0, "end_sec": 23.0, "text": script.cues[2].text},
    ]
    clips_raw = [
        {"role": "setup", "chapter_start_sec": 0.0, "chapter_end_sec": 10.0, "visual_description": "Sunny morning"},
        {"role": "inciting_incident", "chapter_start_sec": 10.0, "chapter_end_sec": 20.0, "visual_description": "Bullies laugh"},
    ]
    clips_exp = [
        {"role": "setup", "chapter_start_sec": 0.0, "chapter_end_sec": 10.0},
        {"role": "inciting_incident", "chapter_start_sec": 13.0, "chapter_end_sec": 23.0},
    ]
    patched, added = chapter_commentator.fill_dead_air_gaps_surgically(
        script=script,
        timings=timings,
        freeze_events=freezes,
        raw_chapter_duration=20.5,
        expanded_duration=23.5,
        ordered_clips_meta=clips_raw,
        expanded_clips_meta=clips_exp,
        work_title="Big Buck Bunny",
        story_logline="A gentle bunny gets payback on forest bullies.",
        config={},
        scene_cuts=[10.0, 14.0],
        mock_llm=True,
    )
    assert added >= 3  # Closes both the 2.3..10.1s (7.8s) gap and 12.6..21.0s (8.4s) gap!
    assert len(patched.cues) == len(script.cues) + added
    # Every newly inserted cue lies strictly inside raw bounds and stays sorted by start_sec
    starts = [c.start_sec for c in patched.cues]
    assert starts == sorted(starts)
    assert all(0.0 <= s < 20.5 for s in starts)

