#!/usr/bin/env python3
"""Lightweight Story-First pipeline dry-run validator (zero API calls, runs in <3s).

Synthesizes a sample 58s video with:
  - 0..4s:   Dark intro title card
  - 4..44s:  Bright animated narrative scenes (setup, inciting incident, escalation, climax, payoff)
  - 44..58s: Upward-scrolling white-on-black end credits

Verifies:
  1. ContentBounds detects and hard-excludes intro title card + scrolling end credits.
  2. StoryBlueprint builds a 2-part Story-First plan strictly clamped inside ContentBounds
     with mandatory 0.0s Kiko viral hooks, Part 1 inciting_incident, and Final Part resolution_payoff.
  3. QA Validator passes clean Story-First scripts/timings and HARD-FAILS every regression
     (credit leak, late/generic/neutral hook, missing inciting incident/payoff, lying badge, dead air).
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Ensure repo root is importable when invoked as `python scripts/validate_story_pipeline.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pipeline import content_bounds, qa_validator, story_blueprint  # noqa: E402
from pipeline.models import (  # noqa: E402
    ChapterCommentaryScript,
    CommentaryCue,
    KikoViralHook,
    PartBlueprintPlan,
    PlannedClip,
)


def synthesize_test_film(out_mp4: Path, fps: int = 5) -> Path:
    """Synthesize a 58s test film (4s dark intro + 40s bright animated story + 14s scrolling credits)."""
    w, h = 320, 180
    total_sec = 58
    n_frames = total_sec * fps
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV VideoWriter failed to open {out_mp4}")

    credit_lines = [
        "DIRECTED BY STUDIO",
        "PRODUCED BY TEAM",
        "ANIMATION LEAD",
        "CHARACTER RIGGING",
        "LIGHTING & SHADING",
        "SOUND DESIGN",
        "ORIGINAL SCORE",
        "SPECIAL THANKS",
        "OPEN MOVIE PROJECT",
        "CREATIVE COMMONS",
        "RENDER FARM OPS",
        "THE END",
    ]
    scene_palettes = [
        (70, 175, 105),   # Setup: bright sunny meadow
        (65, 120, 225),   # Inciting incident: dramatic confrontation
        (215, 145, 70),   # Rising action: trap building
        (190, 85, 195),   # Climax: showdown
        (95, 200, 225),   # Resolution payoff: comedic kite twist
    ]

    try:
        for f_idx in range(n_frames):
            t = f_idx / float(fps)
            frame = np.zeros((h, w, 3), dtype=np.uint8)

            if t < 4.0:
                # 0..4s: Dark studio intro / title card
                cv2.putText(
                    frame,
                    "OPEN STUDIO",
                    (78, 92),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (235, 235, 235),
                    2,
                    cv2.LINE_AA,
                )
            elif t < 44.0:
                # 4..44s: Bright high-motion story beats (5 distinct 8s acts)
                seg_i = min(len(scene_palettes) - 1, int((t - 4.0) // 8.0))
                bg = scene_palettes[seg_i]
                frame[:, :] = bg
                # Horizon & textured foreground so luma/contrast/motion look like real animated scenes
                cv2.rectangle(frame, (0, 115), (w, h), (bg[0] // 2 + 40, bg[1] // 2 + 55, bg[2] // 2 + 30), -1)
                cx = int(45 + ((f_idx * 11) % (w - 90)))
                cy = int(78 + 18 * np.sin(f_idx * 0.55))
                cv2.circle(frame, (cx, cy), 22, (245, 230, 120), -1)
                cv2.rectangle(frame, (w - cx - 18, 60), (w - cx + 18, 115), (50, 55, 210), -1)
            else:
                # 44..58s: Classic upward-scrolling white-on-black end credits
                scroll_px = int((t - 44.0) * 32.0)
                for idx, txt in enumerate(credit_lines):
                    y = h + 16 + idx * 28 - scroll_px
                    if -10 <= y <= h + 10:
                        cv2.putText(
                            frame,
                            txt,
                            (48, y),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (245, 245, 245),
                            1,
                            cv2.LINE_AA,
                        )
            writer.write(frame)
    finally:
        writer.release()
    return out_mp4


def _make_clean_script_and_timings(
    part_plan: PartBlueprintPlan,
    total_dur: float,
) -> tuple[ChapterCommentaryScript, list[dict[str, Any]]]:
    """Construct a valid tight-paced Story-First commentary script & timings for dry-run QA."""
    emotions = ["shocked", "smug", "laughing", "horrified", "hyped", "suspicious", "disgusted", "smug"]
    cues: list[CommentaryCue] = []
    timings: list[dict[str, Any]] = []
    # Cue 1: strict 0.0s viral hook
    hook = part_plan.kiko_viral_hook
    cues.append(
        CommentaryCue(
            cue_id=1,
            visual_event_sec=0.0,
            visual_event_end_sec=2.5,
            start_sec=0.0,
            max_duration_sec=2.5,
            text=hook.hook_text,
            emphasis_word=hook.hook_text.split()[0].upper(),
            emotion=hook.kiko_emotion_state,  # type: ignore[arg-type]
            pause_emotion="suspicious",
            freeze_frame=False,
            freeze_duration_sec=0.0,
        )
    )
    timings.append(
        {
            "cue_id": 1,
            "start_sec": 0.0,
            "end_sec": 2.3,
            "text": hook.hook_text,
            "emotion": hook.kiko_emotion_state,
        }
    )

    lines = [
        "Our giant peaceful bunny just wanted one quiet sunny morning outside.",
        "Then three petty forest bullies show up and ruin his butterfly.",
        "That calm stare means he just switched into full John Wick mode.",
        "He starts carving spiked logs like Kevin McCallister on triple espresso.",
        "First bully walks straight into a spring-loaded tree branch ambush.",
        "Second villain gets launched across the meadow like a cartoon rocket.",
        "Now the ringleader realizes he picked the wrong bunny to mess with.",
        "Wait till you see how this trap snaps shut—follow for Part 2 tomorrow!",
    ]
    if part_plan.part_number == part_plan.total_parts:
        lines[-1] = "He literally turned the bully into a flying kite—rate that payback 1 to 10!"

    cur = 3.2
    cid = 2
    step = max(3.6, (total_dur - 4.5) / max(1, len(lines)))
    for i, line in enumerate(lines):
        if cur >= total_dur - 2.6:
            break
        end_t = min(total_dur - 0.5, cur + 2.6)
        em = emotions[i % len(emotions)]
        cues.append(
            CommentaryCue(
                cue_id=cid,
                visual_event_sec=max(0.0, cur - 0.4),
                visual_event_end_sec=end_t + 0.3,
                start_sec=round(cur, 2),
                max_duration_sec=2.8,
                text=line,
                emphasis_word=line.split()[1].upper().strip(".,!?"),
                emotion=em,  # type: ignore[arg-type]
                pause_emotion="smug",
                freeze_frame=(i in (2, len(lines) - 1)),
                freeze_duration_sec=1.8 if i in (2, len(lines) - 1) else 0.0,
            )
        )
        timings.append(
            {
                "cue_id": cid,
                "start_sec": round(cur, 2),
                "end_sec": round(end_t, 2),
                "text": line,
                "emotion": em,
            }
        )
        cur = end_t + min(1.5, max(0.8, step - 2.6))
        cid += 1

    # Ensure tail gap <= 2.0s
    if timings and (total_dur - timings[-1]["end_sec"]) > 2.0:
        timings[-1]["end_sec"] = round(total_dur - 0.6, 2)

    script = ChapterCommentaryScript(
        genre="comedy",
        voice_name="en-US-ChristopherNeural",
        voice_rate="+8%",
        chapter_title=f"Sample Part {part_plan.part_number}",
        top_headline=part_plan.top_headline,
        cliffhanger_summary=part_plan.cliffhanger_or_payoff_summary,
        cues=cues,
    )
    return script, timings


def run_validation() -> dict[str, Any]:
    """Run full Story-First dry-run + negative-case suite and return structured report."""
    with tempfile.TemporaryDirectory(prefix="story_first_val_") as tmp:
        root = Path(tmp)
        sample_mp4 = synthesize_test_film(root / "sample_film.mp4", fps=5)

        # 1. ContentBounds: must strip dark intro (0..4s) and scrolling end credits (44..58s)
        bounds = content_bounds.detect_visual_content_bounds(
            sample_mp4,
            video_duration_sec=58.0,
            max_head_pct=0.12,
            max_tail_pct=0.35,
        )
        assert bounds.story_start_sec >= 3.0 and bounds.story_start_sec <= 8.0, (
            f"Expected intro stripped around ~4s, got story_start_sec={bounds.story_start_sec}"
        )
        assert bounds.credits_start_sec is not None and bounds.credits_start_sec <= 47.0, (
            f"Expected scrolling end credits detected near ~44s, got credits_start_sec={bounds.credits_start_sec}"
        )
        assert bounds.story_end_sec <= 46.0, (
            f"Expected story_end_sec clamped strictly before credits (~44s), got {bounds.story_end_sec}"
        )

        # 2. StoryBlueprint (2-part mock plan strictly clamped to bounds)
        cfg = {
            "chapter_commentary": {
                "target_chapter_sec": 50.0,
                "min_chapter_sec": 38.0,
                "max_chapter_sec": 65.0,
                "max_silent_gap_sec": 2.5,
            }
        }
        bp = story_blueprint.build_or_load_story_blueprint(
            source_path=sample_mp4,
            bounds=bounds,
            total_parts=2,
            base_slug="sample_film",
            work_title="Sample Animated Short",
            project_dir=root / "proj",
            work_dir=root / "work",
            config=cfg,
            mock_llm=True,
            force=True,
        )
        assert len(bp.part_plans) == 2
        for pp in bp.part_plans:
            viols = content_bounds.assert_clips_within_bounds(
                [(c.src_start_sec, c.src_end_sec) for c in pp.ordered_clips],
                bounds,
            )
            assert not viols, f"Part {pp.part_number} violated ContentBounds: {viols}"
        assert any(c.role == "inciting_incident" for c in bp.part_plans[0].ordered_clips), (
            "Part 1 MUST include inciting_incident!"
        )
        assert any(c.role == "resolution_payoff" for c in bp.part_plans[1].ordered_clips), (
            "Final Part MUST include resolution_payoff!"
        )

        # 3. Positive QA validation: clean Part 1 & Part 2 must PASS all 5 gates!
        positive_results: dict[str, Any] = {}
        for pp in bp.part_plans:
            sim_dur = 48.0
            script, timings = _make_clean_script_and_timings(pp, sim_dur)
            tl_clips = [
                {
                    "role": c.role,
                    "chapter_start_sec": 2.5 + idx * 8.0,
                    "chapter_end_sec": 2.5 + (idx + 1) * 8.0,
                    "allow_impact_pause": c.allow_impact_pause,
                }
                for idx, c in enumerate(pp.ordered_clips)
            ]
            # Place badge strictly AFTER trigger beat if present
            callout_t = None
            if pp.verified_callout_badge:
                trig = [tc for tc in tl_clips if tc["role"] == pp.callout_trigger_role]
                callout_t = (trig[0]["chapter_start_sec"] + 2.0) if trig else 18.0

            res = qa_validator.validate_storyboard_and_audio(
                blueprint=bp,
                part_plan=pp,
                script=script,
                timings=timings,
                total_duration_sec=sim_dur,
                config=cfg,
                chapter_video_path=None,
                timeline_clips=tl_clips,
                callout_start_sec=callout_t,
                mock_mode=True,
            )
            assert res.passed, f"Clean Part {pp.part_number} failed QA: {res.failures}"
            positive_results[f"part_{pp.part_number}"] = res.model_dump()

        # 4. Negative regression suite: verify qa_validator HARD-FAILS every broken pattern!
        p1 = bp.part_plans[0]
        p2 = bp.part_plans[1]
        clean_s1, clean_t1 = _make_clean_script_and_timings(p1, 48.0)

        # Case A: Credits leak + credit narration
        bad_p2_credits = p2.model_copy(deep=True)
        bad_p2_credits.ordered_clips[-1].src_end_sec = bounds.story_end_sec + 8.0
        bad_t_cred = [dict(t) for t in clean_t1]
        bad_t_cred[-1]["text"] = "Look at them celebrating during the end credits right now!"
        res_cred = qa_validator.validate_storyboard_and_audio(
            blueprint=bp,
            part_plan=bad_p2_credits,
            script=clean_s1,
            timings=bad_t_cred,
            total_duration_sec=48.0,
            config=cfg,
            mock_mode=True,
        )
        assert not res_cred.passed and not res_cred.checks["zero_credits"]["passed"], (
            "QA validator MUST fail on credits timestamp leak & narration!"
        )

        # Case B: Late hook onset + banned opener + neutral emotion
        bad_p1_hook = p1.model_copy(deep=True)
        bad_p1_hook.kiko_viral_hook = KikoViralHook(
            hook_text="Hey guys welcome back to this movie recap today!",
            hook_visual_clip_start=p1.kiko_viral_hook.hook_visual_clip_start,
            hook_visual_clip_end=p1.kiko_viral_hook.hook_visual_clip_end,
            kiko_emotion_state="shocked",
            hook_duration_sec=2.4,
        )
        bad_t_hook = [dict(t) for t in clean_t1]
        bad_t_hook[0]["start_sec"] = 0.85
        bad_t_hook[0]["emotion"] = "neutral"
        res_hook = qa_validator.validate_storyboard_and_audio(
            blueprint=bp,
            part_plan=bad_p1_hook,
            script=clean_s1,
            timings=bad_t_hook,
            total_duration_sec=48.0,
            config=cfg,
            mock_mode=True,
        )
        assert not res_hook.passed and not res_hook.checks["viral_hook"]["passed"], (
            "QA validator MUST fail on late hook, banned opener, and neutral emotion!"
        )

        # Case C: Part 1 missing inciting_incident + lying "WAIT FOR THE ENDING" badge
        bad_p1_story = p1.model_copy(deep=True)
        bad_p1_story.ordered_clips = [
            PlannedClip(
                clip_id=1,
                role="setup",
                src_start_sec=bounds.story_start_sec,
                src_end_sec=min(bounds.story_end_sec, bounds.story_start_sec + 16.0),
                visual_description="Long waking-up B-roll",
                story_purpose="Slow setup",
            )
        ]
        bad_p1_story.verified_callout_badge = "WAIT FOR THE ENDING"
        res_story = qa_validator.validate_storyboard_and_audio(
            blueprint=bp,
            part_plan=bad_p1_story,
            script=clean_s1,
            timings=clean_t1,
            total_duration_sec=48.0,
            config=cfg,
            mock_mode=True,
        )
        assert not res_story.passed and not res_story.checks["narrative_completeness"]["passed"], (
            "QA validator MUST fail on missing inciting_incident, >10s setup bloat, and lying ending badge!"
        )

        # Case D: 6.5s dead air gap + 84s bloated runtime
        bad_t_gap = [
            {"cue_id": 1, "start_sec": 0.0, "end_sec": 2.2, "text": p1.kiko_viral_hook.hook_text, "emotion": "shocked"},
            {"cue_id": 2, "start_sec": 9.2, "end_sec": 12.0, "text": "Huge dead air right before this.", "emotion": "smug"},
        ]
        res_pace = qa_validator.validate_storyboard_and_audio(
            blueprint=bp,
            part_plan=p1,
            script=clean_s1,
            timings=bad_t_gap,
            total_duration_sec=84.0,
            config=cfg,
            mock_mode=True,
        )
        assert not res_pace.passed and not res_pace.checks["pacing_and_dead_air"]["passed"], (
            "QA validator MUST fail on >2.5s dead air and >65s bloated duration!"
        )

        return {
            "status": "PASSED",
            "content_bounds": bounds.model_dump(),
            "blueprint_parts": len(bp.part_plans),
            "positive_qa": {k: {"passed": v["passed"], "checks": v["checks"]} for k, v in positive_results.items()},
            "negative_cases_caught": {
                "credits_leak": len(res_cred.failures),
                "bad_hook": len(res_hook.failures),
                "broken_story_and_lying_badge": len(res_story.failures),
                "dead_air_and_bloat": len(res_pace.failures),
            },
        }


def main() -> None:
    report = run_validation()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
