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


def test_story_analyzer_chunks_timestamp_shift_dedup_and_adaptive_parts() -> None:
    """Verify overlapping video chunking, relative->absolute shift, overlap dedup, and 1/2/3/4 part sizing."""
    from pipeline import story_analyzer
    from pipeline.models import CruxMoment

    bounds = ContentBounds(video_duration_sec=596.0, story_start_sec=12.0, story_end_sec=491.5)
    chunks = story_analyzer.compute_video_chunks(12.0, 491.5, target_chunk_sec=175.0, overlap_sec=15.0)
    assert len(chunks) == 3
    assert chunks[0][0] == 12.0
    assert chunks[-1][1] == 491.5
    # Adjacent chunks overlap cleanly so boundary scenes are never cut in half
    assert chunks[0][1] - chunks[1][0] >= 14.0
    assert chunks[1][1] - chunks[2][0] >= 14.0

    # Relative timestamp auto-shift when model forgets chunk offset
    shifted, did_shift = story_analyzer._normalize_chunk_timestamps(
        [(10.0, 22.0, 18.0), (45.0, 60.0, 54.0)],
        chunk_start_sec=172.0,
        chunk_end_sec=347.0,
    )
    assert did_shift is True
    assert shifted[0] == (182.0, 194.0, 190.0)
    assert shifted[1] == (217.0, 232.0, 226.0)

    # Already-absolute timestamps must NOT be double-shifted
    kept, did_shift2 = story_analyzer._normalize_chunk_timestamps(
        [(205.0, 218.0, 213.0), (326.0, 340.0, 335.0)],
        chunk_start_sec=172.0,
        chunk_end_sec=347.0,
    )
    assert did_shift2 is False
    assert kept[0] == (205.0, 218.0, 213.0)

    # Deduplication preserves distinct villain_defeats and auto-promotes funny/villain beats to must_include=True
    raw_m = [
        CruxMoment(crux_id=1, start_sec=160.0, end_sec=174.0, peak_moment_sec=168.0, category="antagonist_mischief", title="Nut ambush", what_happens="Squirrels hurl berries at bunny.", importance_score=7, funny_score=8, action_score=6, must_include=False),
        CruxMoment(crux_id=2, start_sec=161.0, end_sec=175.0, peak_moment_sec=168.5, category="antagonist_mischief", title="Nut ambush dup", what_happens="Duplicate overlap from chunk 2.", importance_score=6, funny_score=7, action_score=5, must_include=False),
        CruxMoment(crux_id=3, start_sec=325.0, end_sec=338.0, peak_moment_sec=334.0, category="villain_defeat", title="Takedown 1", what_happens="Red squirrel catapulted.", importance_score=8, funny_score=9, action_score=9, must_include=False),
        CruxMoment(crux_id=4, start_sec=350.0, end_sec=364.0, peak_moment_sec=360.0, category="villain_defeat", title="Takedown 2", what_happens="Chinchilla smashed.", importance_score=8, funny_score=9, action_score=9, must_include=False),
        CruxMoment(crux_id=5, start_sec=430.0, end_sec=448.0, peak_moment_sec=442.0, category="villain_defeat", title="Takedown 3", what_happens="Leader caught on branch.", importance_score=9, funny_score=9, action_score=10, must_include=False),
    ]
    dedup = story_analyzer.deduplicate_and_promote_crux_moments(raw_m, bounds)
    assert len(dedup) == 4  # Overlap dup merged, all 3 distinct takedowns preserved!
    assert all(m.must_include for m in dedup)

    # Adaptive part sizing: tiny film -> 1 part; BBB-scale dense film with 3 villains -> >= 3 parts
    tiny_bounds = ContentBounds(video_duration_sec=160.0, story_start_sec=5.0, story_end_sec=140.0)
    tiny_parts, _ = story_analyzer.recommend_series_structure(dedup[:2], tiny_bounds, antagonist_count=1)
    assert tiny_parts == 1

    dense_crux = dedup + [
        CruxMoment(crux_id=i, start_sec=40.0 + i * 22.0, end_sec=50.0 + i * 22.0, peak_moment_sec=46.0 + i * 22.0, category="preparation_setup", title=f"Beat {i}", what_happens="Trap crafting gag.", importance_score=8, funny_score=8, action_score=7, must_include=True, recommended_min_sec=9.0)
        for i in range(6, 12)
    ]
    bbb_parts, _ = story_analyzer.recommend_series_structure(dense_crux, bounds, antagonist_count=3)
    assert bbb_parts >= 3


def test_scene_analyzer_refines_crux_windows_preserving_peak_and_audio_spike() -> None:
    """refine_crux_windows snaps to PySceneDetect cuts, locks onto sharp audio SFX spikes, and protects lead-in & tail."""
    from pipeline import scene_analyzer
    from pipeline.models import CruxMoment

    bounds = ContentBounds(video_duration_sec=500.0, story_start_sec=10.0, story_end_sec=480.0)
    crux = [
        CruxMoment(
            crux_id=1,
            start_sec=205.8,
            end_sec=214.2,
            peak_moment_sec=211.0,
            category="villain_defeat",
            title="Log trap smack",
            what_happens="Swinging log hits villain.",
            importance_score=9,
            funny_score=10,
            action_score=9,
            must_include=True,
        )
    ]
    cuts = [205.0, 215.0, 230.0]
    audio_env = [(210.0, -28.0, 3.5), (212.0, -4.0, 9.2), (213.5, -24.0, 4.0)]
    refined, win_map = scene_analyzer.refine_crux_windows(crux, cuts, audio_env, bounds)
    assert refined[0].peak_moment_sec == 212.0  # Locked onto exact SFX thwack spike!
    assert refined[0].start_sec <= 210.0  # >= 2.0s setup lead-in before peak
    assert refined[0].end_sec >= 213.8  # >= 1.8s reaction tail after peak
    assert win_map["1"] == (refined[0].start_sec, refined[0].end_sec)


def test_sanitizer_auto_injects_missing_villain_defeat_and_preserves_peak_on_trim() -> None:
    """sanitize_story_blueprint must rescue any dropped must_include villain defeat and trim AWAY from peak_moment_sec."""
    from pipeline import qa_validator
    from pipeline.models import CruxMoment, SceneEntry

    bounds = ContentBounds(video_duration_sec=520.0, story_start_sec=12.0, story_end_sec=490.0)
    crux_list = [
        CruxMoment(crux_id=1, start_sec=150.0, end_sec=164.0, peak_moment_sec=160.0, category="antagonist_mischief", title="Squirrels pelt bunny", what_happens="Bullies throw apples.", importance_score=8, funny_score=9, action_score=7, must_include=True, recommended_min_sec=6.0),
        CruxMoment(crux_id=2, start_sec=204.0, end_sec=218.0, peak_moment_sec=215.0, category="inciting_offense", title="Butterfly squashed", what_happens="Leader squashes butterfly with rock.", importance_score=10, funny_score=4, action_score=8, must_include=True, recommended_min_sec=6.0),
        CruxMoment(crux_id=3, start_sec=325.0, end_sec=337.0, peak_moment_sec=334.0, category="villain_defeat", title="Red squirrel catapulted", what_happens="Red squirrel launched into tree.", importance_score=9, funny_score=10, action_score=9, must_include=True, recommended_min_sec=6.0),
        CruxMoment(crux_id=4, start_sec=475.0, end_sec=489.0, peak_moment_sec=486.0, category="resolution_payoff", title="Kite twist reveal", what_happens="Leader revealed tied to kite.", importance_score=10, funny_score=10, action_score=7, must_include=True, recommended_min_sec=6.0),
    ]
    filler_scene = SceneEntry(scene_id=1, start_sec=400.0, end_sec=440.0, summary="Walking across empty grass", action_intensity=2.0, funny_score=1.0, is_filler=True)
    raw_bp = StoryBlueprint(
        base_slug="bbb_test",
        work_title="Big Buck Bunny",
        genre="comedy",
        content_bounds=bounds,
        logline="Giant bunny gets payback on three bullies.",
        characters=["Bunny", "Frank", "Rinky", "Gamera"],
        scene_log=[filler_scene],
        crux_moments=crux_list,
        setup=StoryBeatRole(role="setup", start_sec=12.0, end_sec=24.0, description="Peaceful morning."),
        inciting_incident=StoryBeatRole(role="inciting_incident", start_sec=204.0, end_sec=218.0, description="Butterfly squashed."),
        rising_action=[StoryBeatRole(role="rising_action", start_sec=325.0, end_sec=337.0, description="Trap takedown.")],
        turning_point_cliffhanger=StoryBeatRole(role="turning_point_cliffhanger", start_sec=230.0, end_sec=240.0, description="Bunny snaps."),
        climax=StoryBeatRole(role="climax", start_sec=445.0, end_sec=465.0, description="Final chase."),
        resolution_payoff=StoryBeatRole(role="resolution_payoff", start_sec=475.0, end_sec=489.0, description="Kite reveal."),
        part_plans=[
            PartBlueprintPlan(
                part_number=1,
                total_parts=2,
                top_headline="THEY MESSED WITH THE WRONG BUNNY",
                act_goal="Inciting incident",
                kiko_viral_hook=KikoViralHook(hook_text="Three bullies just crossed the wrong giant bunny.", hook_visual_clip_start=208.0, hook_visual_clip_end=210.5, kiko_emotion_state="shocked", hook_duration_sec=2.5),
                ordered_clips=[
                    PlannedClip(clip_id=1, role="inciting_incident", src_start_sec=190.0, src_end_sec=218.0, peak_moment_sec=215.0, visual_description="Long lead-in before butterfly squash", story_purpose="Inciting"),
                ],
                cliffhanger_or_payoff_summary="Bunny snaps.",
            ),
            PartBlueprintPlan(
                part_number=2,
                total_parts=2,
                top_headline="KARMA JUST FLEW A KITE",
                act_goal="Payoff",
                kiko_viral_hook=KikoViralHook(hook_text="They crushed his butterfly and now payback begins.", hook_visual_clip_start=478.0, hook_visual_clip_end=480.5, kiko_emotion_state="hyped", hook_duration_sec=2.5),
                ordered_clips=[
                    # Deliberately OMITS C01 (mischief) and C03 (villain_defeat), includes 35s walking filler!
                    PlannedClip(clip_id=1, role="rising_action", src_start_sec=400.0, src_end_sec=435.0, visual_description="Walking across grass", story_purpose="Filler"),
                    PlannedClip(clip_id=2, role="resolution_payoff", src_start_sec=475.0, src_end_sec=489.0, peak_moment_sec=486.0, visual_description="Kite reveal", story_purpose="Payoff"),
                ],
                cliffhanger_or_payoff_summary="Frank is the kite.",
            ),
        ],
    )

    # Gate 6 MUST catch the missing mischief & villain_defeat BEFORE sanitization!
    pre_errs, pre_m = qa_validator.check_crux_and_highlights_coverage(raw_bp)
    assert len(pre_errs) >= 1
    assert pre_m["coverage_pct"] < 100.0

    # Gate 7 MUST flag excessive walking filler when highlights were omitted!
    hi_scene = SceneEntry(scene_id=2, start_sec=325.0, end_sec=337.0, summary="Funny catapult", action_intensity=9.0, funny_score=10.0, is_filler=False)
    raw_bp_with_hi = raw_bp.model_copy(update={"scene_log": [filler_scene, hi_scene]})
    f_errs, _, f_m = qa_validator.check_anti_filler_ratio(raw_bp_with_hi, raw_bp_with_hi.part_plans[1])
    assert len(f_errs) == 1
    assert f_m["filler_ratio"] > 0.25

    # After sanitize_story_blueprint, ALL 4 must_include beats (including C01 & C03!) are injected,
    # pure filler is trimmed/dropped, and peak_moment_sec=215.0 / 486.0 remain intact!
    clean = story_blueprint.sanitize_story_blueprint(raw_bp_with_hi, total_parts=2, target_part_sec=42.0, max_part_sec=46.0)
    assert clean.must_include_coverage_pct == 100.0
    post_errs, post_m = qa_validator.check_crux_and_highlights_coverage(clean)
    assert not post_errs, f"Expected 100% crux coverage after sanitize, got {post_errs}"
    assert post_m["must_include_covered"] == 4
    # Even under aggressive trimming, C02 peak (215.0s) was NOT chopped off the end!
    all_clips = [c for pp in clean.part_plans for c in pp.ordered_clips]
    assert any(c.src_start_sec <= 215.0 <= c.src_end_sec for c in all_clips)
    assert any(c.src_start_sec <= 334.0 <= c.src_end_sec for c in all_clips)
    assert any(c.src_start_sec <= 486.0 <= c.src_end_sec for c in all_clips)


def test_semantic_thematic_act_partition_2_part_and_3_part() -> None:
    """Verify 2-part puts mischief+offense+snap+ALL prep in Part 1 and ALL revenge takedowns+climax+twist in Part 2."""
    from pipeline.models import CruxMoment

    crux = [
        CruxMoment(crux_id=1, start_sec=15.0, end_sec=22.0, peak_moment_sec=18.0, category="setup", title="Morning intro", what_happens="Bunny greets forest."),
        CruxMoment(crux_id=2, start_sec=150.0, end_sec=168.0, peak_moment_sec=160.0, category="antagonist_mischief", title="Rats throw apples", what_happens="Squirrels taunt bunny."),
        CruxMoment(crux_id=3, start_sec=204.0, end_sec=218.0, peak_moment_sec=214.0, category="inciting_offense", title="Butterfly squashed", what_happens="Frank smashes butterfly."),
        CruxMoment(crux_id=4, start_sec=225.0, end_sec=236.0, peak_moment_sec=232.0, category="emotional_turn", title="Bunny snaps", what_happens="Bunny turns furious."),
        CruxMoment(crux_id=5, start_sec=250.0, end_sec=285.0, peak_moment_sec=270.0, category="preparation_setup", title="Trap building montage", what_happens="Bunny sharpens stakes & rigs vines."),
        CruxMoment(crux_id=6, start_sec=325.0, end_sec=340.0, peak_moment_sec=334.0, category="villain_defeat", title="Takedown 1", what_happens="Red squirrel launched."),
        CruxMoment(crux_id=7, start_sec=350.0, end_sec=366.0, peak_moment_sec=360.0, category="villain_defeat", title="Takedown 2", what_happens="Chinchilla flattened."),
        CruxMoment(crux_id=8, start_sec=410.0, end_sec=455.0, peak_moment_sec=442.0, category="climax", title="Takedown 3 chase", what_happens="Frank chased through spikes."),
        CruxMoment(crux_id=9, start_sec=475.0, end_sec=490.0, peak_moment_sec=487.0, category="resolution_payoff", title="Kite twist", what_happens="Frank tied to bunny kite."),
    ]

    # 2-part thematic split: Part 1 = setup..prep (1..5), Part 2 = takedowns..kite twist (6..9)!
    b2 = story_blueprint._partition_crux_across_parts(crux, 2)
    assert [m.crux_id for m in b2[0]] == [1, 2, 3, 4, 5]
    assert [m.crux_id for m in b2[1]] == [6, 7, 8, 9]

    # 3-part thematic split: Part 1 = setup..snap (1..4), Part 2 = prep+sidekick takedowns (5..7), Part 3 = climax+twist (8..9)!
    b3 = story_blueprint._partition_crux_across_parts(crux, 3)
    assert [m.crux_id for m in b3[0]] == [1, 2, 3, 4]
    assert [m.crux_id for m in b3[1]] == [5, 6, 7]
    assert [m.crux_id for m in b3[2]] == [8, 9]

    # Regression: preparation_setup MUST normalize to rising_action, NEVER intro 'setup' B-roll!
    assert story_blueprint._normalize_role("preparation_setup") == "rising_action"
    assert story_blueprint._normalize_role("trap_setup") == "rising_action"
    assert story_blueprint._normalize_role("setup") == "setup"


def test_action_first_crux_window_keeps_trailing_slapstick_hit() -> None:
    """refine_crux_windows must NOT chop trailing slapstick impacts (e.g. swinging log hit at 330-334s)."""
    from pipeline import scene_analyzer
    from pipeline.models import CruxMoment

    bounds = ContentBounds(video_duration_sec=520.0, story_start_sec=10.0, story_end_sec=490.0)
    log_trap = CruxMoment(
        crux_id=7,
        start_sec=316.0,
        end_sec=334.3,
        peak_moment_sec=325.0,
        category="villain_defeat",
        title="Swinging log flattens squirrel",
        what_happens="Rigged swinging log smacks thin squirrel off the branch.",
        importance_score=10,
        funny_score=10,
        action_score=10,
        must_include=True,
    )
    refined, _ = scene_analyzer.refine_crux_windows([log_trap], [], [], bounds)
    r = refined[0]
    assert r.end_sec >= 334.0, f"Trailing log hit chopped off! Got end_sec={r.end_sec}"
    assert (r.end_sec - r.start_sec) <= 18.05

    # Also catches a major trailing audio impact spike landing up to +4.5s past reported end_sec
    short_beat = CruxMoment(
        crux_id=8,
        start_sec=340.0,
        end_sec=346.0,
        peak_moment_sec=343.0,
        category="comedy_gag",
        title="Catapult bounce",
        what_happens="Spring trap launches squirrel.",
        importance_score=8,
        funny_score=9,
        action_score=8,
        must_include=True,
    )
    audio_env = [(348.5, -2.0, 9.4)]
    refined2, _ = scene_analyzer.refine_crux_windows([short_beat], [], audio_env, bounds)
    assert refined2[0].end_sec >= 350.0


def test_post_peak_reaction_timing_never_speaks_before_action() -> None:
    """enforce_post_peak_reaction_timing shifts early freeze roasts and impact reactions AFTER peak_chapter_sec."""
    from pipeline import chapter_commentator
    from pipeline.models import ChapterCommentaryScript, CommentaryCue

    ordered_clips = [
        {"chapter_start_sec": 0.0, "chapter_end_sec": 2.5, "role": "hook_flash_forward", "peak_chapter_sec": 1.2},
        {"chapter_start_sec": 2.5, "chapter_end_sec": 14.0, "role": "rising_action", "peak_chapter_sec": 6.0, "action_score": 9},
        {"chapter_start_sec": 14.0, "chapter_end_sec": 26.0, "role": "climax", "peak_chapter_sec": 20.5, "funny_score": 10},
    ]
    script = ChapterCommentaryScript(
        genre="comedy",
        voice_name="en-US-ChristopherNeural",
        voice_rate="+8%",
        chapter_title="Test Short",
        top_headline="PAYBACK TIME",
        cues=[
            CommentaryCue(cue_id=1, start_sec=0.0, max_duration_sec=2.4, text="Watch what happens when revenge kicks off right here.", emotion="shocked"),
            CommentaryCue(cue_id=2, start_sec=2.9, max_duration_sec=2.5, text="Boom, that swinging log just delivered instant lumber service.", emotion="laughing"),
            CommentaryCue(cue_id=3, start_sec=14.3, max_duration_sec=2.2, text="Bro literally evicted that poor innocent bird mid-flight.", emotion="horrified", freeze_frame=True, freeze_duration_sec=2.0),
            CommentaryCue(cue_id=4, start_sec=25.8, max_duration_sec=2.2, text="Rate that comeback one to ten and follow tomorrow.", emotion="hyped", freeze_frame=True, freeze_duration_sec=2.2),
        ],
    )
    fixed = chapter_commentator.enforce_post_peak_reaction_timing(
        script,
        ordered_clips,
        chapter_duration=26.0,
        reaction_lag_sec=0.35,
    )
    assert fixed.cues[0].start_sec == 0.0
    assert fixed.cues[1].start_sec >= 6.30, f"Impact reaction stayed early: {fixed.cues[1].start_sec}"
    assert fixed.cues[2].start_sec >= 20.80, f"Freeze roast stayed early: {fixed.cues[2].start_sec}"
    assert fixed.cues[3].start_sec == 25.8


def test_meme_sfx_planner_and_synthesizer_wav(tmp_path: Path) -> None:
    """All synthesized micro-SFX render clean non-silent 48kHz stereo WAV audio with spacing & cap enforced."""
    import wave

    import numpy as np

    from pipeline import meme_sfx

    assert meme_sfx.normalize_sfx_name("thwack") == "bonk"
    assert meme_sfx.normalize_sfx_name("BOOM!") == "vine_boom"
    assert meme_sfx.normalize_sfx_name("../../etc/passwd") == "none"

    for name in meme_sfx.MEME_SFX_NAMES:
        if name == "none":
            continue
        buf = meme_sfx.load_or_synth_sfx(name, sr=48000)
        assert buf.size > 4000, f"SFX {name} unexpectedly short"
        assert float(np.max(np.abs(buf))) > 0.05, f"SFX {name} unexpectedly silent"
        assert float(np.max(np.abs(buf))) <= 0.95, f"SFX {name} clipped"

    placed = [
        {"cue_id": 1, "start_sec": 0.0, "placed_raw_sec": 0.0, "text": "Wait till he snaps!", "emotion": "shocked", "freeze_frame": False, "sfx": "none"},
        {"cue_id": 2, "start_sec": 8.6, "placed_raw_sec": 8.6, "text": "That log smack hurt my soul.", "emotion": "laughing", "freeze_frame": False, "sfx": "bonk"},
        {"cue_id": 3, "start_sec": 10.2, "placed_raw_sec": 10.2, "text": "Too close for second SFX.", "emotion": "smug", "freeze_frame": False, "sfx": "ding"},
        {"cue_id": 4, "start_sec": 18.0, "placed_raw_sec": 18.0, "text": "HR is opening a file.", "emotion": "facepalm", "freeze_frame": True, "sfx": "record_scratch"},
        {"cue_id": 5, "start_sec": 28.0, "placed_raw_sec": 25.8, "text": "Follow for Part 2 tomorrow.", "emotion": "hyped", "freeze_frame": True, "sfx": "boing"},
    ]
    freezes = [{"cue_id": 4, "raw_time_sec": 18.0, "expanded_start_sec": 17.88, "freeze_dur_sec": 2.2}]
    clips = [{"chapter_start_sec": 5.0, "chapter_end_sec": 14.0, "peak_chapter_sec": 8.0, "role": "rising_action"}]
    events = meme_sfx.plan_sfx_events(placed, freezes, ordered_clips=clips, max_sfx=5, min_spacing_sec=4.5)
    assert [e["cue_id"] for e in events] == [2, 4]
    assert events[0]["sfx"] == "bonk" and events[0]["expanded_sec"] == 8.0  # Snapped directly onto visual peak!
    assert events[1]["sfx"] == "record_scratch" and events[1]["expanded_sec"] == 17.88  # Snapped onto freeze start!

    out_wav = tmp_path / "master_sfx.wav"
    meme_sfx.render_master_sfx_track(freezes, events, 30.0, out_wav, sr=48000)
    with wave.open(str(out_wav), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getframerate() == 48000
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        assert int(np.max(np.abs(pcm))) > 1500


def test_bbb_log_trap_payoff_anchoring_and_beat_reconcile() -> None:
    """Regression: crux peaked on the arrow release (318.25s) must extend to the log HIT (~333.75s) + aftermath."""
    from pipeline import scene_analyzer, story_analyzer
    from pipeline.models import CruxMoment, SceneEntry

    bounds = ContentBounds(video_duration_sec=596.0, story_start_sec=20.0, story_end_sec=490.0)
    crux = [
        CruxMoment(
            crux_id=10,
            start_sec=314.88,
            end_sec=328.38,
            peak_moment_sec=318.25,
            category="villain_defeat",
            title="Log trap",
            what_happens="Rabbit fires an arrow releasing a swinging log trap.",
            importance_score=9,
            funny_score=8,
            action_score=9,
            must_include=True,
        )
    ]
    beats = [
        SceneEntry(
            scene_id=1,
            start_sec=315.0,
            end_sec=335.7,
            summary="Rabbit shoots an arrow, the log swings through and knocks the bullies away.",
            funny_score=8.0,
            action_intensity=9.0,
        )
    ]
    reconciled = story_analyzer.reconcile_crux_with_beat_log(crux, beats, bounds)
    assert len(reconciled) == 1
    assert reconciled[0].end_sec >= 335.0, "Crux must be extended to cover the full high-value beat"

    audio_env = [(321.75, -3.0, 10.0), (322.75, -3.0, 10.0), (333.75, -2.0, 10.0)]
    refined, _ = scene_analyzer.refine_crux_windows(reconciled, [], audio_env, bounds)
    r = refined[0]
    assert r.peak_moment_sec >= 333.0, f"Peak must anchor on the log HIT, got {r.peak_moment_sec}"
    assert r.end_sec >= r.peak_moment_sec + 2.5, "Aftermath after the hit must be kept"
    assert r.start_sec <= 320.0, "Trigger wind-up (arrow + log swing) must stay in frame"
    assert (r.end_sec - r.start_sec) <= 18.05


def test_reconcile_promotes_uncovered_high_value_beat() -> None:
    """A funny/action beat with no overlapping crux must be promoted to a must-include crux."""
    from pipeline import story_analyzer
    from pipeline.models import SceneEntry

    bounds = ContentBounds(video_duration_sec=300.0, story_start_sec=5.0, story_end_sec=290.0)
    beats = [
        SceneEntry(scene_id=1, start_sec=100.0, end_sec=110.0, summary="Hero slips on a banana peel.", funny_score=9.0, action_intensity=4.0),
        SceneEntry(scene_id=2, start_sec=120.0, end_sec=130.0, summary="Walking across a field.", funny_score=2.0, action_intensity=2.0, is_filler=True),
    ]
    out = story_analyzer.reconcile_crux_with_beat_log([], beats, bounds)
    assert len(out) == 1
    assert out[0].must_include and out[0].category == "comedy_gag"
    assert out[0].start_sec <= 100.5 and out[0].end_sec >= 109.5


def test_payoff_coverage_expands_trigger_only_clip() -> None:
    """A planned clip that stops at the trigger must be expanded to show the payoff + aftermath."""
    from pipeline.models import CruxMoment

    bounds = ContentBounds(video_duration_sec=596.0, story_start_sec=20.0, story_end_sec=490.0)
    clips = [
        PlannedClip(clip_id=1, role="rising_action", src_start_sec=314.9, src_end_sec=328.4, visual_description="Log trap", story_purpose="Takedown 1"),
        PlannedClip(clip_id=2, role="rising_action", src_start_sec=339.3, src_end_sec=349.8, visual_description="Sapling trap", story_purpose="Takedown 2"),
    ]
    crux = [
        CruxMoment(
            crux_id=10,
            start_sec=318.5,
            end_sec=336.5,
            peak_moment_sec=333.75,
            category="villain_defeat",
            title="Log hits squirrel",
            what_happens="Swinging log smacks the squirrel.",
            must_include=True,
        )
    ]
    # Peak 333.75 is outside clip 1 (ends 328.4) by >0.6s, so coverage guard can't find a holder;
    # the injection stage handles that case. Here we simulate a clip that barely reaches the peak.
    clips[0].src_end_sec = 333.5
    n = story_blueprint._ensure_crux_payoff_coverage(clips, crux, bounds)
    assert n == 1
    assert clips[0].src_end_sec >= 336.5
    assert clips[1].src_start_sec >= clips[0].src_end_sec
