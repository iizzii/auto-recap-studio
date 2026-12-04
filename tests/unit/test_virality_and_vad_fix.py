"""Unit tests for @KIKOSREEL virality/pacing/anti-cliché overhaul and Whisper VAD phantom-dialogue fix."""

from __future__ import annotations

from pipeline import chapter_commentator, chapter_slicer, meme_sfx
from pipeline.models import ChapterCommentaryScript, CommentaryCue, ScriptBeat


def _make_cue(cid: int, start: float, text: str, emotion: str = "shocked", *, freeze: bool = False) -> CommentaryCue:
    return CommentaryCue(
        cue_id=cid,
        start_sec=start,
        max_duration_sec=2.6,
        text=text,
        emphasis_word="BRO",
        emotion=emotion,  # type: ignore[arg-type]
        pause_emotion="suspicious",
        freeze_frame=freeze,
        freeze_duration_sec=1.8 if freeze else 0.0,
    )


def test_exact_14_virality_banned_phrases_enforced_case_insensitively() -> None:
    expected = [
        "osha",
        "insurance",
        "zero insurance",
        "peace was never an option",
        "what could go wrong",
        "terminal velocity",
        "collective heart attack",
        "plot twist",
        "in pure panic mode",
        "play stupid games",
        "fafo",
        "not on my bingo card",
        "living rent free",
        "let that sink in",
    ]
    for phrase in expected:
        assert phrase in chapter_commentator.VIRALITY_BANNED_PHRASES
        assert chapter_commentator.find_banned_phrase(f"Honestly {phrase.upper()} right here.") is not None

    # Word-boundary guard for short acronyms (`osha`, `fafo`) avoids false positives.
    assert chapter_commentator.find_banned_phrase("Josha brought a fresh spinach crate.") is None
    assert chapter_commentator.find_banned_phrase("That sofaform chair collapsed immediately.") is None


def test_validator_rejects_vague_headline_screen_narration_and_mismatched_twist_cta() -> None:
    script = ChapterCommentaryScript(
        part_number=1,
        genre="comedy",
        voice_name="en-US-ChristopherNeural",
        voice_rate="+8%",
        chapter_title="Wing It Part 1",
        top_headline="THEY MESSED WITH THE WRONG ONE",
        mid_cta="RATE THIS TWIST 1-10",
        end_cta="FOLLOW FOR PART 2 • DROPS TOMORROW",
        cues=[
            _make_cue(1, 0.0, "Total cabin panic as altitude drops fast right now.", "shocked"),
            _make_cue(2, 4.0, "OSHA would shut this entire barn down today.", "laughing"),
            _make_cue(3, 8.0, "Look at those wings flapping on the barn roof.", "facepalm"),
        ],
    )
    errs = chapter_commentator.validate_chapter_commentary(
        script,
        min_emotions=3,
        strict_virality=True,
        has_twist=False,
    )
    joined = " | ".join(errs).lower()
    assert "vague title" in joined
    assert "5 punchy all caps words" in joined
    assert "promises a 'twist'" in joined
    assert "screen narration" in joined
    assert "osha" in joined


def test_structured_beats_schema_and_pop_sfx_alias() -> None:
    cues = [
        _make_cue(1, 0.0, "Bro is literally pinning diapers on spinach leaves.", "shocked"),
        _make_cue(2, 4.2, "Wait—it gets worse when the gopher wakes up.", "laughing"),
        _make_cue(3, 10.5, "And right when you think he's safe, boom.", "horrified", freeze=True),
    ]
    silent_raw = [
        {"clip_start": 6.6, "clip_end": 8.4, "duration": 1.8, "kiko_pose": "shocked", "sfx": "pop"},
        {"clip_start": 12.2, "clip_end": 13.8, "duration": 1.6, "kiko_pose": "pointing", "sfx": "none"},
    ]
    beats = chapter_commentator.build_structured_beats(cues, silent_raw, 18.0, min_silent_beats=2, max_silent_beats=3)
    script = ChapterCommentaryScript(
        part_number=1,
        genre="comedy",
        voice_name="en-US-ChristopherNeural",
        voice_rate="+8%",
        chapter_title="Popeye Part 1",
        top_headline="BRO PUT DIAPERS ON SPINACH",
        mid_cta="WOULD YOU GUARD A GARDEN LIKE THIS?",
        end_cta="FOLLOW FOR PART 2 • DROPS TOMORROW",
        cues=cues,
        beats=beats,
    )
    payload = chapter_commentator.export_structured_part_script(script)
    assert payload["part_number"] == 1
    assert payload["top_headline"] == "BRO PUT DIAPERS ON SPINACH"
    assert payload["mid_cta"] == "WOULD YOU GUARD A GARDEN LIKE THIS?"
    assert payload["end_cta"] == "FOLLOW FOR PART 2 • DROPS TOMORROW"
    silence_items = [b for b in payload["beats"] if b["type"] == "silence"]
    speech_items = [b for b in payload["beats"] if b["type"] == "speech"]
    assert len(silence_items) == 2
    assert len(speech_items) == 3
    assert silence_items[0]["duration"] == 1.8
    assert silence_items[0]["sfx"] == "pop"
    assert silence_items[1]["kiko_pose"] == "pointing"
    assert silence_items[1]["sfx"] is None
    assert "text" not in silence_items[0]
    assert meme_sfx.normalize_sfx_name("pop") == "ding"
    assert chapter_commentator.normalize_kiko_pose_to_emotion("pointing") == "smug"


def test_whisper_vad_gap_splitter_eliminates_phantom_100s_busy_dialogue_wall() -> None:
    # Reproduces Popeye: Gopher Spinach Part 2 bug where faster-whisper stretched one 5-word segment
    # across 100+ seconds of silent slapstick music ([125s..228s]).
    stretched_seg = {
        "start": 125.0,
        "end": 228.5,
        "text": "I fella pulled the trigger.",
        "words": [
            {"word": "I", "start": 125.0, "end": 125.15},
            {"word": "fella,", "start": 125.2, "end": 125.55},
            {"word": "pulled", "start": 227.9, "end": 228.1},
            {"word": "the", "start": 228.12, "end": 228.25},
            {"word": "trigger.", "start": 228.28, "end": 228.5},
        ],
    }
    split = chapter_slicer._split_whisper_segment_by_word_gaps(
        stretched_seg["start"],
        stretched_seg["end"],
        stretched_seg["text"],
        stretched_seg["words"],
    )
    assert len(split) == 2
    assert split[0]["end"] <= 125.6
    assert split[1]["start"] >= 227.8

    # Part 2 covers [148.9s..227.0s] — completely inside the silent desert between those two clusters!
    mappings = [
        {"src_start_sec": 148.9, "src_end_sec": 218.0, "chapter_start_sec": 0.0, "chapter_end_sec": 69.1},
    ]
    mapped, gaps, _ = chapter_slicer.remap_dialogue_to_chapter([stretched_seg], mappings, 69.1)
    assert mapped == []
    assert len(gaps) == 1
    assert gaps[0]["duration_sec"] == 69.1

    # Also verify ScriptBeat sanity model validator
    sb = ScriptBeat(type="silence", clip_start=10.0, clip_end=11.8, kiko_pose="shocked", sfx="none")
    assert sb.duration == 1.8
    assert sb.sfx is None
    assert sb.text is None
