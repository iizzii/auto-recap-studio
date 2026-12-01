"""Unit tests for 3-Act chapter_commentary mode, freeze roasts, Kiko 3D booth, chroma-key & QA gate."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw
import pytest

from pipeline import chapter_commentator, chapter_composer, chapter_slicer, host_animator, qa_gate
from pipeline.models import (
    ActChapterPlan,
    ChapterCommentaryScript,
    ChapterSlice,
    CommentaryCue,
    RightsRecord,
    SceneSegment,
    ThreeActSeriesPlan,
)
from scripts.generate_host_assets_ai import chroma_key_and_align


def test_plan_chapters_ci_synthetic() -> None:
    slices = chapter_slicer.plan_chapters(
        Path("dummy.mp4"), 10.0, 210.0, 2, {"chapter_commentary": {"target_chapter_sec": 98.0}}, ci_synthetic=True
    )
    assert len(slices) == 2
    assert slices[0].start_sec == 10.0
    assert slices[0].end_sec == slices[1].start_sec
    assert slices[1].end_sec == 210.0


def test_synthesize_timed_commentary_mock(tmp_path: Path) -> None:
    ch = ChapterSlice(part_number=1, total_parts=1, start_sec=0.0, end_sec=15.0, duration_sec=15.0)
    script = chapter_commentator.generate_chapter_commentary(
        tmp_path / "sheet.jpg", ch, "Test Film", {}, mock_llm=True
    )
    wav, timings_p, ass_p = chapter_commentator.synthesize_timed_commentary(
        script, 15.0, tmp_path, {}, mock_tts=True
    )
    assert wav.exists()
    assert timings_p.exists()
    assert ass_p.exists()
    exp_path = tmp_path / "03_timeline_expansion.json"
    assert exp_path.exists()
    exp_meta = json.loads(exp_path.read_text(encoding="utf-8"))
    assert exp_meta["expanded_duration_sec"] >= 15.0


def test_render_host_booth_video_mock(tmp_path: Path) -> None:
    ch = ChapterSlice(part_number=1, total_parts=1, start_sec=0.0, end_sec=15.0, duration_sec=15.0)
    script = chapter_commentator.generate_chapter_commentary(
        tmp_path / "sheet.jpg", ch, "Test Film", {}, mock_llm=True
    )
    wav, _, _ = chapter_commentator.synthesize_timed_commentary(script, 15.0, tmp_path, {}, mock_tts=True)
    timings = [{"start_sec": 0.0, "end_sec": 1.0, "emotion": "shocked", "pause_emotion": "smug"}]
    out_mp4 = tmp_path / "host.mp4"
    cfg = {"host": {"fps": 10, "sprites_dir": "assets/host/sprites", "booths_dir": "assets/host/booths"}}
    with patch("subprocess.Popen") as mock_popen:
        mock_popen.return_value.returncode = 0
        host_animator.render_host_booth_video(wav, timings, "comedy", 2.0, out_mp4, cfg)
        assert mock_popen.called


def test_compose_chapter_short_mock(tmp_path: Path) -> None:
    ch = ChapterSlice(part_number=1, total_parts=1, start_sec=0.0, end_sec=5.0, duration_sec=5.0)
    rights = RightsRecord(
        work_title="Test", creator="Test", year=2022, license="cc_by",
        source_page_url="https://ex.com", commercial_use_allowed=True,
        derivatives_allowed=True, verified_by="test", verified_on="2026-11-27",
    )
    with (
        patch("pipeline.ffutil.probe", return_value={"streams": [{"codec_type": "video", "width": 1920, "height": 1080}]}),
        patch("pipeline.ffutil.run") as mock_run,
    ):
        chapter_composer.compose_chapter_short(
            Path("src.mp4"), ch, Path("host.mp4"), Path("comm.wav"), Path("cap.ass"),
            rights, "comedy", tmp_path / "out.mp4", tmp_path, {},
            top_headline="THEY WOKE UP THE FOREST",
        )
        assert mock_run.called
        assert (tmp_path / "part_1_chrome.png").exists()


def test_generate_commentary_fails_fast_without_api_key(tmp_path: Path) -> None:
    """When mock_llm=False and GEMINI_API_KEY is missing, raise RuntimeError instead of mock fallback."""
    ch = ChapterSlice(part_number=1, total_parts=3, start_sec=0.0, end_sec=80.0, duration_sec=80.0)
    with patch.dict(os.environ, {"GEMINI_API_KEY": "", "GEMINI_API_KEY1": "", "GEMINI_API_KEY2": "", "GEMINI_API_KEY3": ""}, clear=False), pytest.raises(
        RuntimeError, match="GEMINI_API_KEY"
    ):
        chapter_commentator.generate_chapter_commentary(
            tmp_path / "sheet.jpg", ch, "Sprite Fright", {}, mock_llm=False
        )


def test_validate_commentary_rejects_placeholder_cliches_and_overlap() -> None:
    bad_script = ChapterCommentaryScript(
        genre="horror_comedy",
        voice_name="en-US-BrianNeural",
        voice_rate="+9%",
        chapter_title="Sprite Fright Part 1",
        top_headline="BIG MISTAKE IN THE WOODS",
        cues=[
            CommentaryCue(
                cue_id=1, start_sec=0.0, max_duration_sec=3.0,
                text="Watch what happens right here in scene 1!",
                emphasis_word="SCENE", emotion="shocked", pause_emotion="neutral",
            ),
            CommentaryCue(
                cue_id=2, start_sec=8.0, max_duration_sec=3.0,
                text="This camp counselor made a hilarious blunder hiking near glowing mushrooms.",
                emphasis_word="BLUNDER", emotion="laughing", pause_emotion="smug",
            ),
            CommentaryCue(
                cue_id=3, start_sec=16.0, max_duration_sec=3.0,
                text="This camp counselor made a hilarious blunder hiking near glowing mushrooms now.",
                emphasis_word="MUSHROOMS", emotion="laughing", pause_emotion="smug",
            ),
        ],
    )
    errs = chapter_commentator.validate_chapter_commentary(bad_script, min_emotions=5)
    joined = " | ".join(errs)
    assert "placeholder" in joined.lower()
    assert "banned cliche" in joined.lower()
    assert "70% token overlap" in joined.lower()
    assert "distinct emotions" in joined.lower()


def test_snap_scene_segments_cut_and_speech_safe() -> None:
    segs = [
        SceneSegment(start_sec=10.0, end_sec=28.0, why_kept="Setup"),
        SceneSegment(start_sec=45.0, end_sec=63.0, why_kept="Turn"),
    ]
    cuts = [11.2, 27.1, 44.3, 64.2]
    dialogue = [
        {"start": 26.8, "end": 27.4, "text": "Wait don't touch that!", "words": [
            {"word": "Wait", "start": 26.8, "end": 27.0},
            {"word": "touch", "start": 27.0, "end": 27.4},
        ]},
    ]
    snapped = chapter_slicer.snap_scene_segments(segs, cuts, dialogue, allowed_start=5.0, allowed_end=100.0)
    assert len(snapped) == 2
    assert snapped[0].start_sec == 11.2
    # End at 27.1 landed mid-word [27.0, 27.4] -> nudged cleanly past 27.4
    assert snapped[0].end_sec >= 27.4
    assert snapped[1].start_sec == 44.3
    assert snapped[1].end_sec == 64.2


def test_sanitize_three_act_plan_enforces_chronology() -> None:
    raw = ThreeActSeriesPlan(
        base_slug="sprite_fright",
        work_title="Sprite Fright",
        genre="horror_comedy",
        total_parts=3,
        parts=[
            ActChapterPlan(
                part_number=1, total_parts=3, top_headline="they woke up the forest",
                act_goal="Setup", segments=[SceneSegment(start_sec=12.0, end_sec=95.0, why_kept="Intro")],
                cliffhanger_summary="Sprites appear.",
            ),
            ActChapterPlan(
                part_number=2, total_parts=3, top_headline="BIG MISTAKE",
                act_goal="Escalation", segments=[SceneSegment(start_sec=80.0, end_sec=220.0, why_kept="Escalation")],
                cliffhanger_summary="Ambush begins.",
            ),
            ActChapterPlan(
                part_number=3, total_parts=3, top_headline="only one survived this night",
                act_goal="Climax", segments=[SceneSegment(start_sec=350.0, end_sec=440.0, why_kept="Climax")],
                cliffhanger_summary="",
            ),
        ],
    )
    clean = chapter_slicer.sanitize_three_act_plan(raw, 12.0, 570.0, 3, scene_cuts=[], dialogue_segments=[])
    assert len(clean.parts) == 3
    assert clean.parts[0].segments[-1].end_sec <= clean.parts[1].segments[0].start_sec
    assert clean.parts[1].segments[-1].end_sec <= clean.parts[2].segments[0].start_sec
    assert clean.parts[0].top_headline == "THEY WOKE UP THE FOREST"
    # Banned cliché headline in Part 2 replaced by safe clean uppercase default
    assert "BIG MISTAKE" not in clean.parts[1].top_headline


def test_remap_dialogue_to_chapter_busy_and_open_gaps() -> None:
    dialogue = [
        {"start": 102.0, "end": 105.0, "text": "What is that glowing thing?"},
        {"start": 210.0, "end": 213.0, "text": "Run back to the bus!"},
    ]
    mappings = [
        {"src_start_sec": 100.0, "src_end_sec": 120.0, "chapter_start_sec": 0.0, "chapter_end_sec": 20.0},
        {"src_start_sec": 200.0, "src_end_sec": 220.0, "chapter_start_sec": 20.0, "chapter_end_sec": 40.0},
    ]
    mapped, gaps, timeline_str = chapter_slicer.remap_dialogue_to_chapter(dialogue, mappings, 40.0)
    assert len(mapped) == 2
    assert mapped[0]["start_sec"] == 2.0
    assert mapped[1]["start_sec"] == 30.0
    assert len(gaps) >= 3
    assert "BUSY_DIALOGUE" in timeline_str
    assert "OPEN_GAP" in timeline_str


def test_plan_three_act_series_mock_persists_json(tmp_path: Path) -> None:
    proj = tmp_path / "projects" / "sprite_fright"
    work = tmp_path / "work"
    plan = chapter_slicer.plan_three_act_series(
        Path("dummy.mp4"), 12.0, 570.0, 3, "sprite_fright", "Sprite Fright",
        proj, work, {}, dialogue_segments=[], mock_llm=True, force=True,
    )
    assert len(plan.parts) == 3
    assert (proj / "three_act_plan.json").exists()
    # Reload without force
    reloaded = chapter_slicer.plan_three_act_series(
        Path("dummy.mp4"), 12.0, 570.0, 3, "sprite_fright", "Sprite Fright",
        proj, work, {}, dialogue_segments=[], mock_llm=True, force=False,
    )
    assert reloaded.model_dump() == plan.model_dump()


def test_freeze_frame_timeline_expansion_and_gold_captions(tmp_path: Path) -> None:
    ch = ChapterSlice(part_number=1, total_parts=3, start_sec=0.0, end_sec=30.0, duration_sec=30.0)
    script = chapter_commentator.generate_chapter_commentary(
        tmp_path / "sheet.jpg", ch, "Sprite Fright", {}, mock_llm=True
    )
    wav, timings_p, ass_p = chapter_commentator.synthesize_timed_commentary(
        script, 30.0, tmp_path, {}, mock_tts=True
    )
    assert wav.exists()
    exp_meta = json.loads((tmp_path / "03_timeline_expansion.json").read_text(encoding="utf-8"))
    timings = json.loads(timings_p.read_text(encoding="utf-8"))

    assert exp_meta["freeze_count"] >= 2
    assert exp_meta["expanded_duration_sec"] > 30.0
    assert exp_meta["sfx_wav"] and Path(exp_meta["sfx_wav"]).exists()
    # Subsequent cues after first freeze are shifted forward beyond their raw timestamp
    shifted = [t for t in timings if t["start_sec"] > t["raw_start_sec"] + 1.0]
    assert len(shifted) >= 1

    ass_text = ass_p.read_text(encoding="utf-8")
    assert r"\c&H4DD8FF&" in ass_text  # Gold #FFD84D emphasis highlight
    assert r"\fscx95\fscy95" in ass_text  # Pop-in phrase scale animation


def test_chroma_key_protects_enclosed_emerald_eyes() -> None:
    """Border-seeded chroma-key must remove #00FF00 background while keeping Kiko's emerald eyes opaque."""
    img = Image.new("RGB", (512, 512), (0, 255, 0))
    d = ImageDraw.Draw(img)
    # Ginger cat head & torso
    d.ellipse([120, 80, 392, 350], fill=(235, 140, 55))
    d.rounded_rectangle([140, 310, 372, 511], radius=60, fill=(235, 140, 55))
    # Two bright emerald-green eyes fully enclosed inside the head
    d.ellipse([175, 170, 225, 220], fill=(25, 215, 75))
    d.ellipse([287, 170, 337, 220], fill=(25, 215, 75))

    aligned, fg_ratio = chroma_key_and_align(img, target_size=640)
    assert aligned.size == (640, 640)
    assert aligned.mode == "RGBA"
    assert 0.15 < fg_ratio < 0.85

    arr = np.array(aligned)
    # Outer top corners must be 100% transparent
    assert arr[5, 5, 3] == 0
    assert arr[5, 634, 3] == 0
    # Both enclosed emerald eyes must remain 100% opaque (zero punch-through!)
    assert int(arr[200:240, 225:265, 3].min()) == 255
    assert int(arr[200:240, 375:415, 3].min()) == 255


def test_movie_stage_filter_16_9_and_cinemascope() -> None:
    lay_16 = chapter_composer.compute_vertical_layout(1920, 1080)
    assert lay_16["divider_y"] == 1220
    assert lay_16["booth_h"] == 700
    assert lay_16["popout_headroom"] == 110
    assert lay_16["host_overlay_y"] == 1110
    assert lay_16["host_overlay_h"] == 810
    assert lay_16["movie_y"] >= 200 and lay_16["movie_y"] + lay_16["movie_h"] <= 1050

    lay_scope = chapter_composer.compute_vertical_layout(2048, 858)
    assert lay_scope["divider_y"] == 1220
    assert 580 <= lay_scope["movie_h"] <= 660
    assert lay_scope["movie_y"] >= 200 and lay_scope["movie_y"] + lay_scope["movie_h"] <= 1050

    fc = chapter_composer.build_chapter_composite_filter_complex(
        2048,
        858,
        90.0,
        "",
        lay_scope,
        has_host_alpha=True,
        feather_input_idx=4,
        chrome_input_idx=3,
        host_alpha_input_idx=5,
        ass_flt=",ass='cap.ass'",
    )
    assert "crop=1080:1220,boxblur=24:6" in fc
    assert "[mc_rgba][mc_mask]alphamerge=shortest=1[mov_feathered]" in fc
    assert "[host_rgb][host_a]alphamerge=shortest=1[host_rgba]" in fc
    assert "overlay=0:1110:shortest=1,ass='cap.ass'[out]" in fc


def test_chapter_qa_gate_passes_valid_and_rejects_bad(tmp_path: Path) -> None:
    ch = ChapterSlice(part_number=1, total_parts=3, start_sec=0.0, end_sec=80.0, duration_sec=80.0)
    script = chapter_commentator.generate_chapter_commentary(
        tmp_path / "sheet.jpg", ch, "Sprite Fright", {}, mock_llm=True
    )
    # Place 6 cues evenly across 0..79.8s (~13s silent gaps) with >=1.0s CTA tail pad
    step = 79.8 / max(1, len(script.cues) - 1)
    timings = [
        {
            "start_sec": round(idx * step, 2),
            "end_sec": round(min(82.8, idx * step + 3.0), 2),
            "emotion": c.emotion,
            "raw_drift_sec": 0.4,
        }
        for idx, c in enumerate(script.cues)
    ]
    probe_ok = {
        "streams": [
            {
                "codec_type": "video", "width": 1080, "height": 1920,
                "codec_name": "h264", "pix_fmt": "yuv420p", "r_frame_rate": "30/1", "duration": "84.0",
            },
            {"codec_type": "audio", "duration": "84.0"},
        ]
    }
    exp_meta = {
        "active_commentary_sec": 39.0,
        "commentary_share": 0.464,
        "freeze_count": 2,
        "max_raw_drift_sec": 0.4,
        "max_silent_gap_sec": 10.5,
    }
    with (
        patch("pipeline.ffutil.probe", return_value=probe_ok),
        patch("pipeline.qa_gate._measure_lufs", return_value=-14.1),
        patch("pipeline.qa_gate._black_stats", return_value=(0.0, 0.0)),
    ):
        rep = qa_gate.run_chapter_qa_gate(
            tmp_path / "final.mp4", script, timings, exp_meta, tmp_path, {}, strict=True, mock_llm=False
        )
        assert rep["passed"] is True
        assert rep["metrics"]["cta_end_padding_sec"] > 0.35
        assert rep["metrics"]["max_raw_drift_sec"] <= 3.0
        assert rep["metrics"]["max_silent_gap_sec"] <= 16.0
        assert (tmp_path / "qa_report.json").exists()

        # Inject placeholder text -> strict QA gate must exit code 7
        script.cues[0].text = "Watch what happens right here in scene 2!"
        with pytest.raises(SystemExit) as exc_info:
            qa_gate.run_chapter_qa_gate(
                tmp_path / "final.mp4", script, timings, exp_meta, tmp_path, {}, strict=True, mock_llm=False
            )
        assert exc_info.value.code == 7


def test_auto_bleep_profanity_preserves_length_and_bleeps_exact_span(tmp_path: Path) -> None:
    import wave

    sr = 48000
    n_frames = sr * 3  # 3.0s stereo WAV
    src_wav = tmp_path / "movie.wav"
    silence = np.zeros((n_frames, 2), dtype=np.int16)
    with wave.open(str(src_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(silence.tobytes())

    words = [
        {"word": "shiitake", "start": 0.2, "end": 0.55},  # Must NOT false-positive on "shit"!
        {"word": "bitches!", "start": 1.0, "end": 1.4},
        {"word": "bastards,", "start": 2.0, "end": 2.35},
    ]
    out_wav = tmp_path / "movie_bleeped.wav"
    _, bleeped = chapter_composer.auto_bleep_profanity(src_wav, words, out_wav)

    assert len(bleeped) == 2
    assert bleeped[0]["word"] == "bitches!"
    # Surgical timing [w.start + 0.08, max(t_start + 0.12, w.end + 0.10)]
    assert bleeped[0]["start_sec"] == 1.08
    assert bleeped[0]["end_sec"] == 1.50
    assert bleeped[1]["word"] == "bastards,"
    assert bleeped[1]["start_sec"] == 2.08
    assert bleeped[1]["end_sec"] == 2.45
    with wave.open(str(out_wav), "rb") as wf:
        assert wf.getnframes() == n_frames
        assert wf.getnchannels() == 2
        assert wf.getframerate() == sr
        pcm = np.frombuffer(wf.readframes(n_frames), dtype=np.int16).astype(np.float32).reshape(-1, 2) / 32768.0

    # Non-profanity and pre-word region stay silent; surgical profanity regions carry strong 1000 Hz bleep
    assert float(np.sqrt(np.mean(pcm[int(0.2 * sr) : int(0.55 * sr)] ** 2))) < 1e-5
    assert float(np.sqrt(np.mean(pcm[int(1.00 * sr) : int(1.07 * sr)] ** 2))) < 1e-5
    assert float(np.sqrt(np.mean(pcm[int(1.12 * sr) : int(1.46 * sr)] ** 2))) > 0.10
    assert float(np.sqrt(np.mean(pcm[int(2.12 * sr) : int(2.42 * sr)] ** 2))) > 0.10


def test_shift_words_for_freezes() -> None:
    words = [
        {"word": "hey", "start": 5.0, "end": 5.3},
        {"word": "bitches", "start": 20.0, "end": 20.4},
    ]
    freezes = [{"raw_time_sec": 10.0, "freeze_dur_sec": 2.2}]
    shifted = chapter_composer.shift_words_for_freezes(words, freezes)
    assert shifted[0]["start"] == 5.0
    assert shifted[1]["start"] == 22.2
    assert shifted[1]["end"] == 22.6


def test_dialogue_collision_resolver_and_exact_end_cta() -> None:
    script = ChapterCommentaryScript(
        genre="horror_comedy",
        voice_name="en-US-ChristopherNeural",
        voice_rate="+8%",
        chapter_title="Sprite Fright Part 1",
        top_headline="THEY WOKE UP THE FOREST",
        cues=[
            CommentaryCue(
                cue_id=1, start_sec=0.0, max_duration_sec=2.5,
                text="Zero survival instincts on this camping trip already!",
                emphasis_word="SURVIVAL", emotion="smug", pause_emotion="neutral",
            ),
            CommentaryCue(
                cue_id=2, start_sec=16.0, max_duration_sec=2.8,
                text="Bro really dropped his snack wrapper right on a sacred shrine.",
                emphasis_word="SHRINE", emotion="facepalm", pause_emotion="shocked",
                freeze_frame=False,
            ),
            CommentaryCue(
                cue_id=3, start_sec=71.0, max_duration_sec=2.5,
                text="Oh they are cooked—Part 2 is live right now!",
                emphasis_word="COOKED", emotion="hyped", pause_emotion="shocked",
                freeze_frame=False,
            ),
        ],
    )
    busy = [(15.0, 17.5), (73.0, 79.4)]
    open_gaps = [
        {"start_sec": 0.0, "end_sec": 15.0, "duration_sec": 15.0},
        {"start_sec": 17.5, "end_sec": 73.0, "duration_sec": 55.5},
    ]
    resolved = chapter_commentator.resolve_dialogue_collisions_and_cta(
        script,
        chapter_duration=80.0,
        busy_intervals=busy,
        open_gaps=open_gaps,
        part_number=1,
        total_parts=3,
        last_movie_word_end=79.65,
    )
    # Cue 2 either moved cleanly within +-1.5s or promoted to bounded post-line freeze (<= 16.0 + 2.2s)
    c2 = resolved.cues[1]
    assert abs(c2.start_sec - 16.0) <= 2.2
    assert c2.freeze_frame or chapter_commentator.compute_busy_overlap(c2.start_sec, c2.start_sec + 2.5, busy) <= 0.35
    # Final CTA anchored strictly AFTER final spoken movie word (max(79.88, 79.65 + 0.30) = 79.95)
    last = resolved.cues[-1]
    assert last.start_sec == 79.95
    assert last.freeze_frame is True


def test_clean_1word_pop_captions_strip_periods_and_commas(tmp_path: Path) -> None:
    from pipeline import caption_engine

    timings = [
        {
            "start_sec": 0.0,
            "end_sec": 2.4,
            "text": "We left the green woods, stop them. Look! Wait?",
            "emphasis_word": "STOP",
            "emotion": "shocked",
        }
    ]
    # 1. Default Story-First mode: 2-4 word dynamic phrase chunks with active-word gold highlight (76pt, MarginV=805)
    ass_phrase = tmp_path / "phrase.ass"
    caption_engine.build_chapter_pop_captions(
        timings, tmp_path / "missing.wav", ass_phrase, {}, mock_tts=True, seam_y=None
    )
    phrase_text = ass_phrase.read_text(encoding="utf-8")
    assert qa_gate._find_trailing_punct_caption_tokens(ass_phrase) == []
    assert "LOOK!" in phrase_text
    assert "WAIT?" in phrase_text
    assert "THEM." not in phrase_text
    assert "WOODS," not in phrase_text
    assert "WE" in phrase_text and "LEFT" in phrase_text
    assert ",76," in phrase_text
    assert ",2,40,40,805,1" in phrase_text
    assert "Dialogue: 0,0:00:00.00," in phrase_text

    # 2. Explicit single_word mode remains supported when configured
    ass_single = tmp_path / "pop.ass"
    caption_engine.build_chapter_pop_captions(
        timings,
        tmp_path / "missing.wav",
        ass_single,
        {"captions": {"mode": "single_word"}},
        mock_tts=True,
        seam_y=None,
    )
    ass_text = ass_single.read_text(encoding="utf-8")
    assert qa_gate._find_trailing_punct_caption_tokens(ass_single) == []
    assert "WE LEFT" not in ass_text
    assert ",90," in ass_text
    assert ",2,40,40,775,1" in ass_text


def test_sprite_normalization_and_63_5_36_5_layout() -> None:
    # Studio 2.0 63.5/36.5 full-bleed layout with 110px transparent pop-out headroom
    lay = chapter_composer.compute_vertical_layout(1920, 804)
    assert lay["divider_y"] == 1220
    assert lay["booth_h"] == 700
    assert lay["popout_headroom"] == 110
    assert lay["host_overlay_y"] == 1110
    assert lay["host_overlay_h"] == 810
    assert lay["movie_y"] >= 200 and lay["movie_y"] + lay["movie_h"] <= 1050

    # Chest/shoulder anchor normalization aligns torso cleanly WITHOUT squishing raised paws
    ref = Image.new("RGBA", (640, 640), (0, 0, 0, 0))
    ImageDraw.Draw(ref).rounded_rectangle([160, 120, 480, 640], radius=40, fill=(230, 140, 60, 255))

    shifted = Image.new("RGBA", (640, 640), (0, 0, 0, 0))
    d_sh = ImageDraw.Draw(shifted)
    d_sh.rounded_rectangle([210, 150, 500, 600], radius=40, fill=(230, 140, 60, 255))
    # Raised excited paw sticking up/out above head (must NOT shrink shoulder/torso scale)
    d_sh.ellipse([480, 40, 570, 160], fill=(230, 140, 60, 255))

    norm = host_animator.normalize_sprites_to_reference(
        {"neutral_closed": ref, "hyped_open": shifted}, target_size=415
    )
    bb_ref = host_animator._opaque_bbox(norm["neutral_closed"])
    bb_hy = host_animator._opaque_bbox(norm["hyped_open"])
    assert bb_ref is not None and bb_hy is not None
    assert bb_ref[3] == 415 and bb_hy[3] == 415


def test_hardened_chapter_qa_gate_catches_new_failures(tmp_path: Path) -> None:
    ch = ChapterSlice(part_number=1, total_parts=3, start_sec=0.0, end_sec=80.0, duration_sec=80.0)
    script = chapter_commentator.generate_chapter_commentary(
        tmp_path / "sheet.jpg", ch, "Sprite Fright", {}, mock_llm=True
    )
    timings = [
        {
            "start_sec": c.start_sec,
            "end_sec": min(75.0, c.start_sec + 3.0),
            "emotion": c.emotion,
            "dialogue_overlap_sec": 0.72,
            "raw_drift_sec": 4.2,
            "freeze_frame": False,
        }
        for c in script.cues
    ]
    bad_ass = tmp_path / "bad.ass"
    bad_ass.write_text("Dialogue: 0,0:00:00.00,0:00:00.50,Default,,0,0,0,,{\\c&HFFFFFF&}THEM.\n", encoding="utf-8")

    probe_ok = {
        "streams": [
            {
                "codec_type": "video", "width": 1080, "height": 1920,
                "codec_name": "h264", "pix_fmt": "yuv420p", "r_frame_rate": "30/1", "duration": "84.0",
            },
            {"codec_type": "audio", "duration": "84.0"},
        ]
    }
    exp_meta = {
        "active_commentary_sec": 39.0,
        "commentary_share": 0.464,
        "freeze_count": 1,
        "max_dialogue_overlap_sec": 0.72,
        "max_raw_drift_sec": 4.2,
        "max_silent_gap_sec": 19.5,
    }
    with (
        patch("pipeline.ffutil.probe", return_value=probe_ok),
        patch("pipeline.qa_gate._measure_lufs", return_value=-14.1),
        patch("pipeline.qa_gate._black_stats", return_value=(0.0, 0.0)),
    ):
        rep = qa_gate.run_chapter_qa_gate(
            tmp_path / "final.mp4",
            script,
            timings,
            exp_meta,
            tmp_path,
            {},
            strict=False,
            mock_llm=False,
            part_number=1,
            total_parts=3,
            ass_path=bad_ass,
        )
        assert rep["passed"] is False
        joined = " | ".join(rep["failures"]).lower()
        assert "freeze-frame" in joined
        assert "busy_dialogue" in joined
        assert "ending cta" in joined
        assert "trailing '.' or ','" in joined
        assert "raw cue timing drift" in joined
        assert "silent commentary gap" in joined


def test_qa_gate_hard_fails_on_chopped_ending_cta(tmp_path: Path) -> None:
    """QA gate MUST hard fail if last_cue.end_sec > final_video_duration - 0.35."""
    ch = ChapterSlice(part_number=1, total_parts=3, start_sec=0.0, end_sec=80.0, duration_sec=80.0)
    script = chapter_commentator.generate_chapter_commentary(
        tmp_path / "sheet.jpg", ch, "Sprite Fright", {}, mock_llm=True
    )
    step = 80.0 / max(1, len(script.cues))
    timings = [
        {"start_sec": round(i * step, 2), "end_sec": round(min(83.75, i * step + 3.0), 2), "emotion": c.emotion}
        for i, c in enumerate(script.cues)
    ]
    timings[-1]["start_sec"] = 80.5
    timings[-1]["end_sec"] = 83.75  # Only 0.25s before 84.0s EOF (< 0.35s) -> CHOPPED!
    probe_ok = {
        "streams": [
            {
                "codec_type": "video", "width": 1080, "height": 1920,
                "codec_name": "h264", "pix_fmt": "yuv420p", "r_frame_rate": "30/1", "duration": "84.0",
            },
            {"codec_type": "audio", "duration": "84.0"},
        ]
    }
    exp_meta = {"active_commentary_sec": 39.0, "commentary_share": 0.464, "freeze_count": 3}
    with (
        patch("pipeline.ffutil.probe", return_value=probe_ok),
        patch("pipeline.qa_gate._measure_lufs", return_value=-14.1),
        patch("pipeline.qa_gate._black_stats", return_value=(0.0, 0.0)),
    ):
        rep = qa_gate.run_chapter_qa_gate(
            tmp_path / "final.mp4", script, timings, exp_meta, tmp_path, {}, strict=False, mock_llm=False
        )
        assert rep["passed"] is False
        assert any("chopped off" in f.lower() for f in rep["failures"])


def test_kiko_v2_ten_emotions_prosody_and_reactive_rig() -> None:
    all_10 = (
        "neutral", "laughing", "shocked", "horrified", "smug",
        "hyped", "sad", "facepalm", "disgusted", "suspicious",
    )
    for idx, em in enumerate(all_10, start=1):
        cue = CommentaryCue(
            cue_id=idx, start_sec=float(idx), max_duration_sec=2.5,
            text=f"Kiko reacts with {em} energy right here!",
            emphasis_word=em.upper(),
            emotion=em,  # type: ignore[arg-type]
            pause_emotion=em,  # type: ignore[arg-type]
        )
        assert cue.emotion == em
        rate, pitch = chapter_commentator.get_emotion_prosody(em)
        assert rate and pitch == "+0Hz"

    assert chapter_commentator.get_emotion_prosody("laughing") == ("+10%", "+0Hz")
    assert chapter_commentator.get_emotion_prosody("shocked") == ("+10%", "+0Hz")
    assert chapter_commentator.get_emotion_prosody("disgusted") == ("+7%", "+0Hz")
    assert chapter_commentator.get_emotion_prosody("suspicious") == ("+7%", "+0Hz")

    # Reactive rig curves & stuck-facepalm auto-release (>2.2s) + >4.0s attentive watch cycle
    assert len(host_animator.ELASTIC_SNAP_SCALE_Y) == 6
    assert max(host_animator.ELASTIC_SNAP_SCALE_Y) == pytest.approx(1.09)
    assert host_animator.get_target_camera_zoom("neutral") == 1.00
    assert host_animator.get_target_camera_zoom("suspicious") == 1.07
    assert host_animator.get_target_camera_zoom("laughing") == 1.10
    assert host_animator.get_target_camera_zoom("disgusted") == 1.14
    assert host_animator.get_target_camera_zoom("neutral", is_freeze=True) == 1.14

    cues = [
        {"start_sec": 0.0, "end_sec": 2.0, "emotion": "facepalm", "pause_emotion": "facepalm"},
        {"start_sec": 8.0, "end_sec": 10.0, "emotion": "shocked", "pause_emotion": "laughing"},
    ]
    em_early, spk_early, _ = host_animator.resolve_frame_emotion_state(3.5, cues)
    assert em_early == "facepalm" and not spk_early
    em_late, spk_late, _ = host_animator.resolve_frame_emotion_state(4.8, cues)
    assert em_late == "shocked" and not spk_late  # Auto-released after >2.2s!

    # After >4.0s of silence following a laughing pause_emotion, Kiko cycles out of grinning into attentive watch!
    em_smile_hold, _, _ = host_animator.resolve_frame_emotion_state(12.5, cues)
    assert em_smile_hold == "laughing"
    em_watch, _, _ = host_animator.resolve_frame_emotion_state(14.5, cues)
    assert em_watch in ("suspicious", "shocked", "neutral")


def test_gemini_proxy_burned_in_mmss_timecode() -> None:
    vf = chapter_slicer.build_gemini_proxy_vf(height=480, fps=5, burn_timecode=True, fontfile="/tmp/f.ttf")
    assert "scale=-2:480,fps=5" in vf
    assert "drawtext=" in vf
    assert "gmtime" in vf and "%M\\:%S" in vf
    assert "x=w-tw-12:y=h-th-10" in vf
    assert "box=1" in vf


def test_freeze_cap_prevents_overfreezing_under_dense_dialogue(tmp_path: Path) -> None:
    """Even under heavy dialogue density, total freezes stay <=4, drift <=2.5s, and max overlap <=0.45s."""
    cues = [
        CommentaryCue(
            cue_id=i + 1,
            start_sec=round(i * 6.0, 2),
            max_duration_sec=2.5,
            text=f"Hold up look at move {i + 1} right before the chaos hits the campers!",
            emphasis_word="CHAOS",
            emotion=["smug", "shocked", "laughing", "facepalm", "horrified", "hyped", "disgusted", "suspicious"][i % 8],  # type: ignore[arg-type]
            pause_emotion="neutral",
            freeze_frame=(i in (2, 5, 8, 11)),
            freeze_duration_sec=2.0 if i in (2, 5, 8, 11) else 0.0,
        )
        for i in range(12)
    ]
    script = ChapterCommentaryScript(
        genre="horror_comedy",
        voice_name="en-US-ChristopherNeural",
        voice_rate="+8%",
        chapter_title="Sprite Fright Part 1",
        top_headline="THEY WOKE UP THE FOREST",
        cues=cues,
    )
    busy = [(1.0, 4.5), (7.0, 10.5), (13.0, 17.5), (20.0, 25.0), (28.0, 34.0), (38.0, 44.0), (48.0, 54.0), (58.0, 64.0)]
    gaps = [{"start_sec": 4.5, "end_sec": 7.0, "duration_sec": 2.5}, {"start_sec": 25.0, "end_sec": 28.0, "duration_sec": 3.0}, {"start_sec": 34.0, "end_sec": 38.0, "duration_sec": 4.0}]
    resolved = chapter_commentator.resolve_dialogue_collisions_and_cta(
        script, chapter_duration=72.0, busy_intervals=busy, open_gaps=gaps, part_number=1, total_parts=3
    )
    assert sum(1 for c in resolved.cues if c.freeze_frame) <= 4
    chapter_commentator.synthesize_timed_commentary(
        resolved, 72.0, tmp_path, {}, mock_tts=True, busy_intervals=busy
    )
    exp = json.loads((tmp_path / "03_timeline_expansion.json").read_text(encoding="utf-8"))
    assert exp["freeze_count"] <= 4
    assert exp["max_dialogue_overlap_sec"] <= 0.45
    assert exp["max_raw_drift_sec"] <= 2.5
    assert exp["cta_end_padding_sec"] >= 0.40


def test_long_ending_cta_never_chops_at_eof(tmp_path: Path) -> None:
    """Even a long 5.1s ending CTA WAV must speed-fit + hold >= 0.42s before expanded EOF."""
    import wave

    script = ChapterCommentaryScript(
        genre="horror_comedy",
        voice_name="en-US-ChristopherNeural",
        voice_rate="+8%",
        chapter_title="Sprite Fright Part 1",
        top_headline="THEY WOKE UP THE FOREST",
        cues=[
            CommentaryCue(
                cue_id=1, start_sec=0.0, max_duration_sec=2.5,
                text="Hold up these campers brought zero survival instincts into the dark woods!",
                emphasis_word="SURVIVAL", emotion="smug", pause_emotion="suspicious",
            ),
            CommentaryCue(
                cue_id=2, start_sec=29.95, max_duration_sec=4.0,
                text="Wait until you see what these glowing sprites pull out next—Part 2 is live on our profile right now!",
                emphasis_word="LIVE", emotion="hyped", pause_emotion="shocked",
                freeze_frame=True, freeze_duration_sec=2.6,
            ),
        ],
    )

    def _fake_long_synth(text: str, voice: str, rate: str, out_wav: Path, **kwargs: object) -> float:
        sr = 48000
        dur = 5.10 if "Part 2" in text else 1.80
        pcm = np.zeros(round(dur * sr), dtype=np.int16)
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
        return dur

    with patch("pipeline.chapter_commentator._synth_cue_wav", side_effect=_fake_long_synth):
        chapter_commentator.synthesize_timed_commentary(
            script, 30.0, tmp_path, {}, mock_tts=True
        )
    exp = json.loads((tmp_path / "03_timeline_expansion.json").read_text(encoding="utf-8"))
    assert exp["cta_end_padding_sec"] >= 0.42


def test_cue_cascade_hard_cap_drops_instead_of_pushing_30s_late(tmp_path: Path) -> None:
    """A cue buried inside a 30s continuous dialogue wall MUST be dropped, NEVER pushed 30s late!"""
    script = ChapterCommentaryScript(
        genre="horror_comedy",
        voice_name="en-US-ChristopherNeural",
        voice_rate="+8%",
        chapter_title="Sprite Fright Part 1",
        top_headline="THEY WOKE UP THE FOREST",
        cues=[
            CommentaryCue(
                cue_id=1, start_sec=0.0, max_duration_sec=2.2,
                text="Look at this crew wandering right into the haunted woods!",
                emphasis_word="HAUNTED", emotion="smug", pause_emotion="suspicious",
            ),
            CommentaryCue(
                cue_id=2, start_sec=12.0, max_duration_sec=2.5,
                text="He literally threw trash straight onto a glowing forest sprite!",
                emphasis_word="TRASH", emotion="shocked", pause_emotion="shocked",
            ),
            CommentaryCue(
                cue_id=3, start_sec=48.0, max_duration_sec=2.2,
                text="Now those tiny mushrooms are forming an angry battle wall!",
                emphasis_word="BATTLE", emotion="horrified", pause_emotion="shocked",
            ),
        ],
    )
    # Continuous dialogue from 10.0s to 44.0s -> no gap within +-1.5s and post-line is +32s away!
    busy = [(10.0, 44.0)]
    gaps = [
        {"start_sec": 0.0, "end_sec": 10.0, "duration_sec": 10.0},
        {"start_sec": 44.0, "end_sec": 60.0, "duration_sec": 16.0},
    ]
    resolved = chapter_commentator.resolve_dialogue_collisions_and_cta(
        script, chapter_duration=60.0, busy_intervals=busy, open_gaps=gaps, part_number=3, total_parts=3
    )
    # Cue 2 (at 12.0s) MUST be dropped cleanly instead of pushed to 44s!
    texts = [c.text for c in resolved.cues]
    assert not any("threw trash" in t for t in texts)
    assert len(resolved.cues) == 2

    # Also test runtime drift guard directly during synthesize_timed_commentary
    chapter_commentator.synthesize_timed_commentary(
        script, 60.0, tmp_path, {}, mock_tts=True, busy_intervals=busy
    )
    timings = json.loads((tmp_path / "03_cue_timings.json").read_text(encoding="utf-8"))
    exp = json.loads((tmp_path / "03_timeline_expansion.json").read_text(encoding="utf-8"))
    assert exp["max_raw_drift_sec"] <= 2.5
    assert all(float(t["raw_drift_sec"]) <= 2.5 for t in timings)
    assert not any("threw trash" in t["text"] for t in timings)


def test_paw_safe_draw_y_guarantees_8px_top_margin_at_max_zoom_snap() -> None:
    """Even at 1.14x zoom + 1.09x snap peak on a raised-paw sprite, topmost opaque pixel stays >= 8px."""
    anchor_bottom_y = 445 + int(415 * 0.145)  # 505
    max_draw_h = round(415 * 1.14 * 1.09)  # 516
    for top_pad in (0.0, 0.04, 0.10):
        y0 = host_animator.compute_paw_safe_draw_y(
            anchor_bottom_y, max_draw_h, dy_phys=-12.0, top_pad_ratio=top_pad, min_top_margin_px=8
        )
        topmost_px = y0 + int(top_pad * max_draw_h)
        assert topmost_px >= 8


def test_part3_ending_coverage_guard_enforces_final_8_percent() -> None:
    """sanitize_three_act_plan MUST repair a Part 3 that ends prematurely before the final 8%."""
    raw = ThreeActSeriesPlan(
        base_slug="sprite_fright",
        work_title="Sprite Fright",
        genre="horror_comedy",
        total_parts=3,
        parts=[
            ActChapterPlan(
                part_number=1, total_parts=3, top_headline="THEY WOKE UP THE FOREST",
                act_goal="Act 1", segments=[SceneSegment(start_sec=12.0, end_sec=95.0, why_kept="Setup")],
                cliffhanger_summary="First shock turn.",
            ),
            ActChapterPlan(
                part_number=2, total_parts=3, top_headline="THE TRAP JUST SNAPPED SHUT",
                act_goal="Act 2", segments=[SceneSegment(start_sec=180.0, end_sec=265.0, why_kept="Escalation")],
                cliffhanger_summary="Ambush peaks.",
            ),
            ActChapterPlan(
                part_number=3, total_parts=3, top_headline="CAN ANYONE SURVIVE THIS NIGHT?",
                act_goal="Act 3", segments=[SceneSegment(start_sec=360.0, end_sec=430.0, why_kept="Stops way too early!")],
                cliffhanger_summary="",
            ),
        ],
    )
    clean = chapter_slicer.sanitize_three_act_plan(raw, 12.0, 570.0, 3, scene_cuts=[], dialogue_segments=[])
    min_req = chapter_slicer.required_final_end_sec(12.0, 570.0)
    assert clean.parts[-1].segments[-1].end_sec >= min_req
    cov_pct = chapter_slicer.compute_ending_coverage_pct(clean.parts, 12.0, 570.0)
    assert cov_pct >= 92.0


def test_freeze_sfx_normalized_to_minus_8_dbfs(tmp_path: Path) -> None:
    """Freeze transition SFX must be a subtle warm sub-thump (~-19 dBFS / ~0.11 peak) with zero jarring scratch/clipping."""
    import wave

    sfx_wav = tmp_path / "sfx.wav"
    chapter_commentator._synth_freeze_sfx_track(
        [{"expanded_start_sec": 1.0}], total_duration=3.0, out_wav=sfx_wav, sr=48000
    )
    with wave.open(str(sfx_wav), "rb") as wf:
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    peak = float(np.max(np.abs(pcm)))
    assert 0.08 <= peak <= 0.16


def test_generate_host_assets_cli_booths_only_flag() -> None:
    from scripts import generate_host_assets_ai

    ns = generate_host_assets_ai.parse_args(["--booths-only", "--force"])
    assert ns.booths_only is True
    assert ns.force is True
    ns_default = generate_host_assets_ai.parse_args([])
    assert ns_default.booths_only is False


def test_narration_never_pulled_before_scene_and_snaps_after_scene_cut(tmp_path: Path) -> None:
    """Mid-chapter cues must snap AFTER upcoming scene cuts and NEVER be pulled earlier than their scene."""
    script = ChapterCommentaryScript(
        genre="horror_comedy",
        voice_name="en-US-ChristopherNeural",
        voice_rate="+8%",
        chapter_title="Sprite Fright Part 2",
        top_headline="THE CUTE MUSHROOMS JUST SNAPPED",
        cues=[
            CommentaryCue(
                cue_id=1,
                start_sec=0.0,
                max_duration_sec=2.5,
                text="Hold up these campers still have zero survival instincts!",
                emphasis_word="SURVIVAL",
                emotion="smug",
                pause_emotion="suspicious",
            ),
            CommentaryCue(
                cue_id=2,
                start_sec=14.2,
                max_duration_sec=2.5,
                text="Wait a second that tiny mushroom just pulled a full sneak attack!",
                emphasis_word="SNEAK",
                emotion="shocked",
                pause_emotion="shocked",
            ),
            CommentaryCue(
                cue_id=3,
                start_sec=26.0,
                max_duration_sec=2.5,
                text="Why would anyone swing a cricket bat at glowing forest spirits?",
                emphasis_word="SPIRITS",
                emotion="laughing",
                pause_emotion="smug",
            ),
        ],
    )
    busy = [(25.5, 27.0)]
    gaps = [
        {"start_sec": 0.0, "end_sec": 25.5, "duration_sec": 25.5},
        {"start_sec": 27.0, "end_sec": 45.0, "duration_sec": 18.0},
    ]
    resolved = chapter_commentator.resolve_dialogue_collisions_and_cta(
        script,
        chapter_duration=45.0,
        busy_intervals=busy,
        open_gaps=gaps,
        part_number=3,
        total_parts=3,
        scene_cuts=[14.7],
        reaction_lag_sec=0.35,
    )
    # Cue 1 keeps instant 0.0s hook
    assert resolved.cues[0].start_sec == 0.0
    # Cue 2 (placed at 14.2s right before 14.7s scene cut) MUST snap AFTER 14.7 + 0.45 = 15.15s
    assert resolved.cues[1].start_sec >= 15.15
    # Cue 3 (placed at 26.0s inside busy 25.5..27.0) MUST move FORWARD (>= 27.0), NEVER pulled back to 24.5s!
    assert resolved.cues[2].start_sec >= 27.0

    # Also verify synthesize_timed_commentary NEVER pulls a cue earlier than its orig_start_sec
    synth_script = ChapterCommentaryScript(
        genre="horror_comedy",
        voice_name="en-US-ChristopherNeural",
        voice_rate="+8%",
        chapter_title="Test",
        top_headline="TEST HEADLINE HERE",
        cues=[
            CommentaryCue(
                cue_id=1,
                start_sec=0.0,
                max_duration_sec=2.0,
                text="Instant opening hook right at zero seconds!",
                emphasis_word="HOOK",
                emotion="smug",
                pause_emotion="neutral",
            ),
            CommentaryCue(
                cue_id=2,
                start_sec=12.0,
                max_duration_sec=2.5,
                text="This cue collides right before dialogue and must never pull earlier!",
                emphasis_word="NEVER",
                emotion="shocked",
                pause_emotion="shocked",
            ),
        ],
    )
    chapter_commentator.synthesize_timed_commentary(
        synth_script, 30.0, tmp_path, {}, mock_tts=True, busy_intervals=[(12.3, 13.0)]
    )
    timings = json.loads((tmp_path / "03_cue_timings.json").read_text(encoding="utf-8"))
    cue2_placed = [t for t in timings if t["cue_id"] == 2]
    assert cue2_placed
    assert float(cue2_placed[0]["placed_raw_sec"]) >= 12.0


def test_progress_bar_renders_strictly_behind_kiko_head_pixels(tmp_path: Path) -> None:
    """The cyan/blue neon progress bar along y=1220 must ALWAYS render behind Kiko's head pixels."""
    import wave

    # Create synthetic non-uniform dark studio booth (1080x700)
    booths_dir = tmp_path / "booths"
    sprites_dir = tmp_path / "sprites"
    booths_dir.mkdir()
    sprites_dir.mkdir()

    booth_arr = np.zeros((700, 1080, 3), dtype=np.uint8)
    grad = np.linspace(22, 48, 700, dtype=np.uint8)[:, None]
    booth_arr[:, :, 0] = grad
    booth_arr[:, :, 1] = grad
    booth_arr[:, :, 2] = np.clip(grad + 10, 0, 255)
    Image.fromarray(booth_arr, mode="RGB").save(booths_dir / "horror_comedy.png")

    # Create synthetic solid bright-orange Kiko silhouette (415x415) whose head crosses headroom=110
    spr = Image.new("RGBA", (415, 415), (0, 0, 0, 0))
    ImageDraw.Draw(spr).rounded_rectangle([90, 20, 325, 415], radius=60, fill=(235, 140, 55, 255))
    spr.save(sprites_dir / "neutral_closed.png")

    # Create 0.2s silent WAV
    wav_path = tmp_path / "voice.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(48000)
        wf.writeframes(np.zeros(9600, dtype=np.int16).tobytes())

    class _CapturePipe:
        def __init__(self) -> None:
            self.data = bytearray()

        def write(self, b: bytes) -> int:
            self.data.extend(b)
            return len(b)

        def close(self) -> None:
            return None

    class _FakeProc:
        def __init__(self) -> None:
            self.stdin = _CapturePipe()
            self.returncode = 0

        def wait(self) -> int:
            return 0

    rgb_proc = _FakeProc()
    alpha_proc = _FakeProc()
    cfg = {
        "host": {
            "fps": 10,
            "booth_width": 1080,
            "booth_height": 700,
            "popout_headroom_px": 110,
            "sprite_size": 480,
            "character_x_ratio": 0.36,
            "screen_glow_strength": 0.0,
            "sprites_dir": str(sprites_dir),
            "booths_dir": str(booths_dir),
        }
    }
    with patch("subprocess.Popen", side_effect=[rgb_proc, alpha_proc]):
        host_animator.render_host_booth_video(
            wav_path,
            [{"start_sec": 0.0, "end_sec": 0.2, "emotion": "shocked", "pause_emotion": "shocked"}],
            "horror_comedy",
            0.2,
            tmp_path / "host.mp4",
            cfg,
            show_progress_bar=True,
            progress_start_sec=1.0,
            progress_total_sec=1.0,
        )

    raw_rgb = bytes(rgb_proc.stdin.data)
    frame_bytes = 1080 * 810 * 3
    assert len(raw_rgb) >= frame_bytes
    frame0 = np.frombuffer(raw_rgb[:frame_bytes], dtype=np.uint8).reshape(810, 1080, 3)

    # Outside Kiko's head (x=10) at seam rel_y=109: horror_comedy cyan progress bar (46, 230, 197) MUST be visible!
    bg_px = frame0[109, 10]
    assert int(bg_px[1]) > 180 and int(bg_px[2]) > 150 and int(bg_px[0]) < 100

    # Directly across Kiko's head center (x=388) across seam rel_y=107..113: MUST be pure Kiko orange, ZERO cyan!
    head_band = frame0[107:113, 388]
    assert int(head_band[:, 0].min()) > 200
    assert int(head_band[:, 2].max()) < 90


def test_consistent_voice_locked_across_all_cues_and_qa_fails_on_drift(tmp_path: Path) -> None:
    """All cues share ONE locked voice (+0Hz pitch, <=4% rate spread); QA hard-fails on voice or pitch/rate drift."""
    ch = ChapterSlice(part_number=3, total_parts=3, start_sec=0.0, end_sec=80.0, duration_sec=80.0)
    script = chapter_commentator.generate_chapter_commentary(
        tmp_path / "sheet.jpg", ch, "Sprite Fright", {}, mock_llm=True
    )
    chapter_commentator.synthesize_timed_commentary(script, 80.0, tmp_path, {}, mock_tts=True)
    exp_meta = json.loads((tmp_path / "03_timeline_expansion.json").read_text(encoding="utf-8"))
    timings = json.loads((tmp_path / "03_cue_timings.json").read_text(encoding="utf-8"))

    assert len(exp_meta["distinct_voices"]) == 1
    assert exp_meta["voice_pitch_spread_hz"] == 0
    assert exp_meta["voice_rate_spread_pct"] <= 4
    assert exp_meta["max_audio_sync_drift_sec"] <= 0.15
    assert all(t["voice_pitch"] == "+0Hz" for t in timings)

    probe_ok = {
        "streams": [
            {
                "codec_type": "video", "width": 1080, "height": 1920,
                "codec_name": "h264", "pix_fmt": "yuv420p", "r_frame_rate": "30/1", "duration": "86.0",
            },
            {"codec_type": "audio", "duration": "86.0"},
        ]
    }
    bad_timings = [dict(t) for t in timings]
    bad_timings[1]["voice_name"] = "en-US-AndrewNeural"
    bad_timings[1]["voice_pitch"] = "+12Hz"
    bad_timings[1]["voice_rate"] = "+20%"

    with (
        patch("pipeline.ffutil.probe", return_value=probe_ok),
        patch("pipeline.qa_gate._measure_lufs", return_value=-14.0),
        patch("pipeline.qa_gate._black_stats", return_value=(0.0, 0.0)),
    ):
        rep = qa_gate.run_chapter_qa_gate(
            tmp_path / "final.mp4",
            script,
            bad_timings,
            {"active_commentary_sec": 39.0, "commentary_share": 0.45, "freeze_count": 3},
            tmp_path,
            {},
            strict=False,
            mock_llm=False,
        )
    assert rep["passed"] is False
    joined = " | ".join(rep["failures"]).lower()
    assert "inconsistent narration voice" in joined
    assert "pitch swing" in joined
    assert "rate swing" in joined


def test_qa_gate_rejects_narration_before_or_after_actual_scene(tmp_path: Path) -> None:
    """Aligner prevents before/after scene narration, and QA gate hard-fails on early, pre-cut, late-start, spill, or audit errors."""
    # 1. Aligner enforces visual_event_sec (never before) and visual_event_end_sec (snaps inside & freezes instead of starting after!)
    cues = [
        CommentaryCue(
            cue_id=1, start_sec=0.0, max_duration_sec=2.0,
            text="Instant opening hook right at zero seconds!",
            emphasis_word="HOOK", emotion="smug", pause_emotion="neutral",
            visual_event_sec=0.0, visual_event_end_sec=3.5,
        ),
        CommentaryCue(
            cue_id=2, start_sec=9.8, max_duration_sec=2.5,
            text="That improvised snack defense has pure John Wick energy!",
            emphasis_word="WICK", emotion="laughing", pause_emotion="smug",
            visual_event_sec=10.5, visual_event_end_sec=14.0,
        ),
        CommentaryCue(
            cue_id=3, start_sec=22.4, max_duration_sec=2.5,
            text="She really brought a whole picnic basket to a boss fight!",
            emphasis_word="PICNIC", emotion="shocked", pause_emotion="shocked",
            visual_event_sec=20.0, visual_event_end_sec=22.2,
        ),
    ]
    aligned = chapter_commentator.align_cues_after_scene_cuts(
        cues, scene_cuts=[10.5, 20.0, 22.2], busy=[], chapter_duration=40.0, reaction_lag_sec=0.35
    )
    assert aligned[1].start_sec >= 10.85  # Shifted AFTER visual_event_sec=10.5 + 0.35s!
    assert aligned[2].start_sec <= 22.0   # Pulled inside [20.0, 22.2] & frozen so it doesn't start AFTER 22.2s!
    assert aligned[2].freeze_frame is True

    # 2. QA Gate MUST hard-fail on BEFORE (early / pre-cut), AFTER (late start / spill), and multimodal audit failures
    ch = ChapterSlice(part_number=3, total_parts=3, start_sec=0.0, end_sec=80.0, duration_sec=80.0)
    script = chapter_commentator.generate_chapter_commentary(
        tmp_path / "sheet.jpg", ch, "Sprite Fright", {}, mock_llm=True
    )
    bad_timings = [
        {
            "cue_id": 1, "placed_raw_sec": 0.0, "start_sec": 0.0, "end_sec": 2.5,
            "emotion": "smug", "voice_name": "en-US-ChristopherNeural", "voice_pitch": "+0Hz", "voice_rate": "+8%",
        },
        {
            "cue_id": 2, "placed_raw_sec": 14.3, "start_sec": 14.3, "end_sec": 17.5,
            "emotion": "shocked", "voice_name": "en-US-ChristopherNeural", "voice_pitch": "+0Hz", "voice_rate": "+8%",
            "pre_event_early_sec": 0.65,
            "late_start_after_event_end_sec": 0.45,
            "post_event_spill_sec": 2.30,
            "audio_sync_drift_sec": 0.45,
        },
        {
            "cue_id": 3, "placed_raw_sec": 76.0, "start_sec": 76.0, "end_sec": 79.0,
            "emotion": "hyped", "voice_name": "en-US-ChristopherNeural", "voice_pitch": "+0Hz", "voice_rate": "+8%",
        },
    ]
    probe_ok = {
        "streams": [
            {
                "codec_type": "video", "width": 1080, "height": 1920,
                "codec_name": "h264", "pix_fmt": "yuv420p", "r_frame_rate": "30/1", "duration": "84.0",
            },
            {"codec_type": "audio", "duration": "84.0"},
        ]
    }
    bad_audit = {
        "audited": True,
        "passed": False,
        "too_early_count": 1,
        "too_late_count": 1,
        "issues": ["Cue 2 is TOO_EARLY (narrates BEFORE actual visual at 15.00s): spoke early"],
        "verdicts": [],
    }
    with (
        patch("pipeline.ffutil.probe", return_value=probe_ok),
        patch("pipeline.qa_gate._measure_lufs", return_value=-14.0),
        patch("pipeline.qa_gate._black_stats", return_value=(0.0, 0.0)),
    ):
        rep = qa_gate.run_chapter_qa_gate(
            tmp_path / "final.mp4",
            script,
            bad_timings,
            {"active_commentary_sec": 39.0, "commentary_share": 0.46, "freeze_count": 3},
            tmp_path,
            {},
            strict=False,
            mock_llm=False,
            scene_cuts=[14.6],
            narration_sync_audit=bad_audit,
        )
    assert rep["passed"] is False
    joined = " | ".join(rep["failures"]).lower()
    assert "before actual visual event" in joined
    assert "before/at a visual scene cut" in joined
    assert "started after actual visual scene ended" in joined
    assert "spilled after actual visual scene ended" in joined
    assert "audio waveform onset/offset" in joined
    assert "multimodal narration-scene sync audit failed" in joined


def test_speaking_facepalm_auto_releases_and_ai_slop_banned() -> None:
    """Kiko must never stay stuck in facepalm through long narration, and AI-slop clichés stay banned."""
    cues = [
        {"start_sec": 1.0, "end_sec": 4.5, "emotion": "facepalm", "pause_emotion": "facepalm"},
    ]
    # Early in spoken cue (0.8s elapsed <= 1.6s): facepalm briefly allowed
    assert host_animator.resolve_frame_emotion_state(1.8, cues) == ("facepalm", True, False)
    # Later in same spoken cue (2.1s elapsed > 1.6s): auto-releases to unobstructed disgusted rant!
    assert host_animator.resolve_frame_emotion_state(3.1, cues) == ("disgusted", True, False)

    # Anti-AI-slop comedy bans enforced
    for cliche in ("plot twist", "buckle up", "absolute cinema", "pure chaos", "little did"):
        assert cliche in chapter_commentator.BANNED_COMMENTARY_CLICHES

    prompt_text = Path("prompts/chapter_commentary_writer.txt").read_text(encoding="utf-8").lower()
    assert "movie" in prompt_text and "plot twist" in prompt_text


def test_kiko_v3_ingest_raw_sprites_locks_geometry_and_keys_headphone_arch(tmp_path: Path) -> None:
    """ingest_raw_sprites_dir locks mouth geometry to closed base, protects emerald eyes, and keys headphone arch."""
    from scripts.generate_host_assets_ai import EMOTIONS, ingest_raw_sprites_dir

    def _make_synthetic_kiko(open_mouth: bool = False) -> Image.Image:
        img = Image.new("RGB", (200, 200), (0, 255, 0))
        dr = ImageDraw.Draw(img)
        # Black headphone arch across top leaving bright #00FF00 enclosed pocket around y=42..54 (21%..27%)
        dr.arc([44, 24, 156, 130], start=180, end=360, fill=(28, 32, 40), width=10)
        # Orange ginger cat head & dark hoodie torso
        dr.ellipse([54, 58, 146, 140], fill=(225, 132, 48))
        dr.rounded_rectangle([40, 134, 160, 198], radius=16, fill=(38, 42, 50))
        # Vivid emerald-green eyes strictly inside eye_zone (y=33%..55% => 66..110, x=28%..72% => 56..144)
        dr.ellipse([70, 82, 88, 100], fill=(20, 215, 70))
        dr.ellipse([112, 82, 130, 100], fill=(20, 215, 70))
        if open_mouth:
            dr.ellipse([92, 114, 108, 128], fill=(170, 45, 65))
        return img

    raw_dir = tmp_path / "raw_v3"
    out_dir = tmp_path / "sprites"
    raw_dir.mkdir()
    for emo in EMOTIONS:
        _make_synthetic_kiko(False).save(raw_dir / f"{emo}_closed.png")
        _make_synthetic_kiko(True).save(raw_dir / f"{emo}_half.png")
        _make_synthetic_kiko(True).save(raw_dir / f"{emo}_open.png")
    _make_synthetic_kiko(False).save(raw_dir / "neutral_blink.png")

    count = ingest_raw_sprites_dir(raw_dir, out_dir, target_size=256, tone_gain=0.94)
    assert count == 32
    assert (out_dir / "blink.png").exists()
    assert (out_dir / "neutral_blink.png").exists()

    closed_arr = np.array(Image.open(out_dir / "neutral_closed.png").convert("RGBA"))
    open_arr = np.array(Image.open(out_dir / "neutral_open.png").convert("RGBA"))
    assert closed_arr.shape == (256, 256, 4)
    assert open_arr.shape == (256, 256, 4)

    # Identical outer silhouette bounds (0px lip-sync head jitter!)
    cy0, cx0 = np.where(closed_arr[:, :, 3] > 32)
    oy0, ox0 = np.where(open_arr[:, :, 3] > 32)
    assert int(cy0.min()) == int(oy0.min())
    assert int(cx0.min()) == int(ox0.min())

    # Emerald green eye pixels must remain opaque (g > r + 40 and alpha == 255)
    green_opaque = (
        (closed_arr[:, :, 3] == 255)
        & (closed_arr[:, :, 1].astype(int) > closed_arr[:, :, 0].astype(int) + 60)
    )
    assert int(green_opaque.sum()) > 80

    # Pure #00FF00 enclosed pocket inside headphone arch must be keyed out (no neon-green pixels in top 35%)
    top_band = closed_arr[: int(256 * 0.35), :, :]
    neon_leftover = (
        (top_band[:, :, 3] > 32)
        & (top_band[:, :, 1].astype(int) - np.maximum(top_band[:, :, 0], top_band[:, :, 2]).astype(int) > 90)
    )
    assert int(neon_leftover.sum()) == 0
