#!/usr/bin/env python3
"""Recap-pipeline CLI – 9:16 vertical recap video generator."""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
import typer
import yaml

from pipeline.models import ChapterSlice, Shot

from pipeline import (
    audio_mixer,
    caption_engine,
    chapter_commentator,
    chapter_composer,
    chapter_slicer,
    clip_localizer,
    clip_selector,
    content_bounds,
    ffutil,
    history,
    host_animator,
    instagram_publisher,
    publisher,
    qa_gate,
    qa_validator,
    report,
    rights_guard,
    script_generator,
    source_fetcher,
    srt_parser,
    story_analyzer,
    story_blueprint,
    story_scout,
    transcriber,
    tts_engine,
    video_composer,
    viral_packager,
)
from pipeline.budget import TimeBudget
from pipeline.models import ApprovalRecord, Beat, ProjectManifest, QueueFile, RunReport, SceneAnalysisReport

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("recap")

app = typer.Typer(
    name="recap-pipeline",
    help="9:16 vertical recap video pipeline.",
    add_completion=False,
    no_args_is_help=True,
)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def _load_config(config_path: Path) -> dict[str, Any]:
    """Load *config_path*, merging onto ``config.yaml`` if it is an override."""
    base_path = Path("config.yaml")
    cfg: dict[str, Any] = {}
    if base_path.exists() and config_path.resolve() != base_path.resolve():
        cfg = yaml.safe_load(base_path.read_text(encoding="utf-8")) or {}
    override = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return _deep_merge(cfg, override)


def _ensure_approval_file(project_dir: Path) -> None:
    approval_path = project_dir / "approval.json"
    if not approval_path.exists():
        project_dir.mkdir(parents=True, exist_ok=True)
        approval_path.write_text(
            ApprovalRecord().model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )


@app.command()
def rights(
    slug: str = typer.Option(..., "--slug", help="Project slug to validate."),
    config: Path = typer.Option(Path("config.yaml"), "--config", help="Path to config YAML."),
) -> None:
    """Validate the rights record for a project slug."""
    cfg = _load_config(config)
    strict = bool(cfg.get("rights", {}).get("strict_rights_check", True))
    project_dir = Path("projects") / slug
    record = rights_guard.validate_rights(slug, project_dir, strict=strict)
    rights_guard.capture_evidence(record, project_dir, strict=strict)
    typer.echo(f"Rights OK for '{slug}'.")


@app.command()
def run(
    config: Path = typer.Option(Path("config.yaml"), "--config", help="Config YAML path."),
    slug: str = typer.Option(..., "--slug", help="Project slug."),
    video_source: str = typer.Option(..., "--video-source", help="Video URL or local path."),
    srt_source: Optional[str] = typer.Option(None, "--srt-source", help="Subtitle URL or path."),
    mode: str = typer.Option("full_auto", "--mode", help="plan_only | render_only | full_auto"),
    style: str = typer.Option("commentary", "--style", help="commentary | recap"),
    publish_target: str = typer.Option("all_private", "--publish-target", help="Delivery target."),
    mock_llm: bool = typer.Option(False, "--mock-llm", help="Use mock LLM responses."),
    mock_tts: bool = typer.Option(False, "--mock-tts", help="Use mock TTS audio."),
    mock_vision: bool = typer.Option(False, "--mock-vision", help="Use mock vision scoring."),
    force: bool = typer.Option(False, "--force", help="Regenerate existing script manifest."),
    split_part: int = typer.Option(0, "--split-part", help="0=full, 1..N=part N."),
    total_parts: int = typer.Option(2, "--total-parts", help="Total parts when split_part > 0."),
    max_duration: Optional[int] = typer.Option(None, "--max-duration", help="Max duration sec."),
    allow_reproduce: bool = typer.Option(False, "--allow-reproduce", help="Allow re-producing published story."),
) -> None:
    """Execute the 9:16 recap pipeline."""
    t0 = time.monotonic()
    cfg = _load_config(config)
    if max_duration is not None:
        cfg.setdefault("runtime", {})["max_duration_sec"] = max_duration

    rt = cfg.get("runtime", {})
    budget = TimeBudget(float(rt.get("time_budget_minutes", 55)))
    project_dir = Path("projects") / slug
    work_dir = Path(str(rt.get("work_dir", "/tmp/recap_work"))) / slug
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir = work_dir / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    run_rep = RunReport(slug=slug, status="failed", exit_code=1)

    # 1. Rights Guard (MUST run before any download)
    strict = bool(cfg.get("rights", {}).get("strict_rights_check", True))
    rights_rec = rights_guard.validate_rights(slug, project_dir, strict=strict)

    # 1b. Published History Duplicate Check (skip for synthetic ci_synth)
    if slug != "ci_synth":
        history.check_no_duplicate_or_exit(
            slug=slug,
            work_title=rights_rec.work_title,
            source_url=video_source,
            allow_reproduce=allow_reproduce,
        )
    rights_guard.capture_evidence(rights_rec, project_dir, strict=strict)
    run_rep.stages_completed.append("rights_guard")

    if mode in ("plan_only", "full_auto"):
        _ensure_approval_file(project_dir)

    # 2. Source Fetcher & Subtitles
    budget.check_or_exit("source_fetcher")
    source_path, sha256 = source_fetcher.fetch_source(video_source, work_dir, cfg)
    run_rep.source_sha256 = sha256
    run_rep.stages_completed.append("source_fetcher")

    src_dur = ffutil.duration(source_path)
    src_cfg = cfg.get("source", {})
    cfg_head = float(src_cfg.get("exclude_head_sec", 20))
    allowed_start = float(rights_rec.exclude_head_sec) if rights_rec.exclude_head_sec is not None else cfg_head
    allowed_start = min(allowed_start, max(0.0, src_dur - 10.0))
    tail_pct = float(src_cfg.get("exclude_tail_pct", 8))
    allowed_end = max(allowed_start + 5.0, src_dur * (1.0 - tail_pct / 100.0))
    if rights_rec.exclude_tail_sec is not None and rights_rec.exclude_tail_sec > 0:
        allowed_end = min(allowed_end, max(allowed_start + 5.0, src_dur - float(rights_rec.exclude_tail_sec)))
    full_allowed_range = (allowed_start, allowed_end)

    if split_part > 0 and total_parts > 1:
        ranges = compute_series_ranges(allowed_start, allowed_end, total_parts)
        allowed_range = ranges[min(split_part - 1, len(ranges) - 1)]
    else:
        allowed_range = full_allowed_range

    # Dispatch to 3-Act chapter_commentary mode when configured (skip for ci_synth)
    default_mode = str(cfg.get("pipeline", {}).get("default_mode", "chapter_commentary"))
    if slug != "ci_synth" and (mode == "chapter_commentary" or (mode == "full_auto" and default_mode == "chapter_commentary")):
        final_mp4, ch_script, ch_qa = run_chapter_commentary(
            cfg=cfg,
            slug=slug,
            source_path=source_path,
            rights_rec=rights_rec,
            allowed_range=full_allowed_range,
            split_part=split_part,
            total_parts=total_parts,
            project_dir=project_dir,
            work_dir=work_dir,
            out_dir=out_dir,
            srt_source=srt_source,
            force=force,
            mock_llm=mock_llm,
            mock_tts=mock_tts,
        )
        qa_metrics = ch_qa.get("metrics", {})
        run_rep.warnings.extend(ch_qa.get("warnings", []))
        run_rep.bleeped_words = list(qa_metrics.get("bleeped_words", []))
        run_rep.max_raw_drift_sec = float(qa_metrics.get("max_raw_drift_sec", 0.0))
        run_rep.max_silent_gap_sec = float(qa_metrics.get("max_silent_gap_sec", 0.0))
        run_rep.freeze_sfx_timestamps = [float(x) for x in qa_metrics.get("freeze_sfx_timestamps", [])]
        run_rep.stages_completed.extend(["chapter_commentary", "qa_gate"])

        eff_part = split_part if split_part > 0 else 1
        eff_total = total_parts if split_part > 0 else 1
        cues_text = "\n".join(f"- {c.text}" for c in (ch_script.cues or []))
        has_follow_cta = _has_explicit_follow_cta(ch_script.cues or [], eff_part, eff_total)
        viral_pkg = viral_packager.generate_viral_package(
            work_title=rights_rec.work_title,
            part=eff_part,
            total_parts=eff_total,
            headline=ch_script.top_headline or ch_script.chapter_title or rights_rec.work_title,
            cliffhanger=ch_script.cliffhanger_summary or "",
            cues_text=cues_text,
            attribution_text=rights_rec.attribution_text or "",
            genre=ch_script.genre or "comedy",
            config=cfg,
            mock_llm=mock_llm,
        )
        (out_dir / "viral_package.json").write_text(
            viral_pkg.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        if final_mp4.is_file() and final_mp4.stat().st_size > 100_000:
            try:
                enhanced_mp4 = out_dir / "final_short_viral.mp4"
                base_dur = float(qa_metrics.get("video_duration_sec", 0.0) or 0.0)
                verified_badge = ch_script.mid_cta or qa_metrics.get("verified_callout_badge")
                verified_badge_t = qa_metrics.get("callout_start_sec")
                end_cta_txt = ch_script.end_cta or None
                viral_packager.enhance_reel_for_virality(
                    final_mp4,
                    enhanced_mp4,
                    work_dir / f"viral_p{eff_part}",
                    part=eff_part,
                    total_parts=eff_total,
                    genre=ch_script.genre or "comedy",
                    viral_pkg=viral_pkg,
                    config=cfg,
                    append_spoken_outro=(not has_follow_cta and base_dur <= 60.0),
                    voice_name=ch_script.voice_name or None,
                    mock_tts=mock_tts,
                    opening_pill_label=None,
                    mid_badge_label=str(verified_badge) if verified_badge else None,
                    mid_badge_start_sec=float(verified_badge_t) if verified_badge_t is not None else None,
                    end_cta_label=str(end_cta_txt) if end_cta_txt else None,
                )
                enhanced_mp4.replace(final_mp4)
                part_copy = out_dir / f"part{eff_part}_final_short.mp4"
                if part_copy.exists():
                    shutil.copy2(final_mp4, part_copy)
                (out_dir / f"part{eff_part}_viral_package.json").write_text(
                    viral_pkg.model_dump_json(indent=2) + "\n", encoding="utf-8"
                )
                run_rep.stages_completed.append("viral_packager")
            except Exception as exc:
                log.warning("Viral in-video enhancement failed (%s); publishing QA-passed base render.", exc)

        raw_headline_words = (ch_script.top_headline or "WATCH KIKO REACT NOW").split()
        if len(raw_headline_words) < 3:
            banner_safe = "WATCH KIKO REACT NOW"
        else:
            banner_safe = " ".join(raw_headline_words[:6])
        title_safe = viral_pkg.youtube_title[:98]

        manifest_stub = ProjectManifest(
            project_slug=slug,
            style="commentary",
            part_number=split_part,
            title=title_safe,
            banner_text=banner_safe,
            description=viral_pkg.youtube_description,
            hashtags=viral_pkg.instagram_hashtags,
            source_title=rights_rec.work_title,
            attribution_block=rights_rec.attribution_text or "",
            beats=[
                Beat(
                    beat_id=1,
                    narration=ch_script.cues[0].text if ch_script.cues else "Kiko reacts to the movie.",
                    source_window_start_sec=full_allowed_range[0],
                    source_window_end_sec=full_allowed_range[1],
                    visual_cue=ch_script.top_headline or "movie scene",
                    mood="hook",
                    kind="commentary",
                )
            ],
        )
        pub_res = publisher.publish_outputs(
            slug=slug,
            publish_target=publish_target,
            final_mp4=final_mp4,
            source_path=source_path,
            manifest=manifest_stub,
            rights=rights_rec,
            shots=[
                Shot(
                    beat_id=1,
                    shot_index=0,
                    src_start_sec=full_allowed_range[0],
                    src_end_sec=min(full_allowed_range[1], full_allowed_range[0] + 5.0),
                    speed_factor=1.0,
                    frames=150,
                    match_score=8.0,
                )
            ],
            project_dir=project_dir,
            out_dir=out_dir,
            config=cfg,
            extra_meta={
                "title": viral_pkg.youtube_title,
                "description": viral_pkg.youtube_description,
                "youtube_tags": viral_pkg.youtube_tags,
                "instagram_caption": viral_pkg.instagram_caption,
                "instagram_hashtags": viral_pkg.instagram_hashtags,
                "hashtags": viral_pkg.instagram_hashtags,
                "pinned_comment": viral_pkg.pinned_comment,
                "mid_video_prompt": viral_pkg.mid_video_prompt,
                "outro_spoken_cta": viral_pkg.outro_spoken_cta,
            },
        )
        run_rep.publish_results = pub_res
        run_rep.output_files = [str(p) for p in sorted(out_dir.iterdir())]
        run_rep.status = "success"
        run_rep.exit_code = 0
        run_rep.duration_sec = round(time.monotonic() - t0, 2)
        report.write_run_report(run_rep, project_dir, out_dir)
        report.write_github_summary(run_rep)
        h = history.load()
        hist_slug = f"{slug}_p{split_part}" if (split_part > 0 and total_parts > 1) else slug
        hist_title = (
            f"{rights_rec.work_title} (Part {split_part}/{total_parts})"
            if (split_part > 0 and total_parts > 1)
            else rights_rec.work_title
        )
        history.upsert_rendered(
            h, slug=hist_slug, work_title=hist_title,
            source_url=video_source, source_sha256=run_rep.source_sha256 or "",
        )
        _record_publish_history(h, hist_slug, pub_res)
        history.save(h)
        return

    srt_path = transcriber.resolve_subtitles(source_path, srt_source, work_dir, cfg, budget)
    segments = srt_parser.merge_segments(srt_parser.parse_srt(srt_path))
    speech_density = srt_parser.compute_speech_density(segments, bucket_sec=60.0)
    run_rep.stages_completed.append("subtitles")

    # 3. Script Generation / Load
    budget.check_or_exit("script_generator")
    manifest, script_warnings = script_generator.generate_or_load_script(
        slug=slug,
        project_dir=project_dir,
        work_dir=work_dir,
        segments=segments,
        rights=rights_rec,
        allowed_range=allowed_range,
        config=cfg,
        mode=mode,
        style=style,
        split_part=split_part,
        mock_llm=mock_llm,
        force=force,
        budget=budget,
        source_path=source_path,
    )
    run_rep.warnings.extend(script_warnings)
    run_rep.stages_completed.append("script")

    if mode == "plan_only":
        run_rep.status = "success"
        run_rep.exit_code = 0
        run_rep.duration_sec = round(time.monotonic() - t0, 2)
        report.write_run_report(run_rep, project_dir, out_dir)
        report.write_github_summary(run_rep)
        typer.echo(f"Plan ready at {project_dir / '02_script_manifest.json'}")
        return

    # 4. TTS & Timeline
    budget.check_or_exit("tts_engine")
    stitched_voice = tts_engine.synthesize_beats(
        manifest.beats, work_dir, cfg, mock_tts=mock_tts
    )
    run_rep.stages_completed.append("tts")

    # 5. Clip Selection + Vision
    budget.check_or_exit("clip_selector")
    shots = clip_selector.select_shots(
        manifest=manifest,
        source_path=source_path,
        project_dir=project_dir,
        work_dir=work_dir,
        allowed_range=allowed_range,
        speech_density=speech_density,
        config=cfg,
        mock_vision=mock_vision,
    )
    manifest.shots = shots
    run_rep.stages_completed.append("clip_selector")

    # 6. Captions
    budget.check_or_exit("caption_engine")
    ass_path, match_ratio = caption_engine.generate_captions(
        slug=slug,
        beats=manifest.beats,
        stitched_voice=stitched_voice,
        work_dir=work_dir,
        config=cfg,
        mock_tts=mock_tts,
    )
    run_rep.stages_completed.append("captions")

    # 7. Audio Mix & Video Compose
    budget.check_or_exit("audio_mixer")
    master_audio = audio_mixer.mix_audio(stitched_voice, manifest.beats, work_dir, cfg)
    run_rep.stages_completed.append("audio_mixer")

    budget.check_or_exit("video_composer")
    final_mp4, intermediates = video_composer.compose_video(
        manifest=manifest,
        shots=shots,
        source_path=source_path,
        master_audio=master_audio,
        ass_path=ass_path,
        work_dir=work_dir,
        config=cfg,
        work_year=rights_rec.year,
    )
    run_rep.stages_completed.append("video_composer")

    # 8. QA Gate
    qa_rep = qa_gate.run_qa_gate(
        final_mp4=final_mp4,
        shots=shots,
        intermediates=intermediates,
        caption_match_ratio=match_ratio,
        out_dir=out_dir,
        config=cfg,
    )
    run_rep.warnings.extend(qa_rep.get("warnings", []))
    run_rep.stages_completed.append("qa_gate")

    # 9. Publish
    pub_res = publisher.publish_outputs(
        slug=slug,
        publish_target=publish_target,
        final_mp4=final_mp4,
        source_path=source_path,
        manifest=manifest,
        rights=rights_rec,
        shots=shots,
        project_dir=project_dir,
        out_dir=out_dir,
        config=cfg,
    )
    run_rep.publish_results = pub_res
    run_rep.output_files = [str(p) for p in sorted(out_dir.iterdir())]
    run_rep.stages_completed.append("publish")

    run_rep.status = "success"
    run_rep.exit_code = 0
    run_rep.duration_sec = round(time.monotonic() - t0, 2)
    report.write_run_report(run_rep, project_dir, out_dir)
    report.write_github_summary(run_rep)

    if slug != "ci_synth":
        h = history.load()
        history.upsert_rendered(
            h,
            slug=slug,
            work_title=rights_rec.work_title,
            source_url=video_source,
            source_sha256=run_rep.source_sha256 or "",
        )
        _record_publish_history(h, slug, pub_res)
        history.save(h)


def _record_publish_history(h: Any, slug: str, pub_res: dict[str, Any]) -> None:
    """Record completed YouTube and Instagram URLs into published_history.json."""
    yt_res = pub_res.get("youtube") or {}
    if yt_res.get("status") == "uploaded" and yt_res.get("video_id"):
        yt_url = f"https://www.youtube.com/shorts/{yt_res['video_id']}"
        history.mark_published(h, slug=slug, platform="youtube", url=yt_url)
    ig_res = pub_res.get("instagram") or {}
    if ig_res.get("status") == "published":
        ig_url = str(ig_res.get("permalink") or ig_res.get("media_id") or "")
        history.mark_published(h, slug=slug, platform="instagram", url=ig_url)


@app.command("queue-next")
def queue_next(
    config: Path = typer.Option(Path("config.yaml"), "--config", help="Config YAML path."),
    queue_file: Path = typer.Option(Path("queue.json"), "--queue-file", help="Queue JSON path."),
) -> None:
    """Select and process the next pending item in queue.json."""
    cfg = _load_config(config)
    q = QueueFile(**json.loads(queue_file.read_text(encoding="utf-8")))
    pending = next((item for item in q.items if item.status == "pending"), None)
    if pending is None:
        typer.echo("No pending items in queue.json.")
        return

    if pending.auto_approve:
        warn = f"WARNING: queue item '{pending.slug}' has auto_approve=true!"
        log.warning(warn)
        summary_path = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
        if summary_path:
            with Path(summary_path).open("a", encoding="utf-8") as fh:
                fh.write(f"> [!WARNING]\n> {warn}\n")

    if pending.publish_target == "youtube_public":
        cap = int(cfg.get("publishing", {}).get("max_public_uploads_per_week", 3))
        used = publisher.count_weekly_public_uploads(Path("projects"), queue_file)
        if used >= cap:
            pending.status = "deferred"
            pending.error = f"Weekly cap reached ({used}/{cap})"
            queue_file.write_text(q.model_dump_json(indent=2) + "\n", encoding="utf-8")
            typer.echo(f"Deferred '{pending.slug}': weekly cap reached.")
            return

    try:
        run(
            config=config,
            slug=pending.slug,
            video_source=pending.video_source_url,
            srt_source=pending.srt_source_url,
            mode="full_auto",
            style=pending.style,
            publish_target=pending.publish_target,
            split_part=pending.split_part,
            max_duration=pending.max_duration,
        )
        pending.status = "done"
        pending.completed_on = dt.datetime.now(dt.timezone.utc).isoformat()
    except SystemExit as exc:
        pending.status = "failed"
        pending.error = f"Exit code {exc.code}"
        queue_file.write_text(q.model_dump_json(indent=2) + "\n", encoding="utf-8")
        sys.exit(int(exc.code) if isinstance(exc.code, int) else 1)
    except Exception as exc:
        pending.status = "failed"
        pending.error = str(exc)
        queue_file.write_text(q.model_dump_json(indent=2) + "\n", encoding="utf-8")
        raise

    queue_file.write_text(q.model_dump_json(indent=2) + "\n", encoding="utf-8")


@app.command()
def status() -> None:
    """Show status of queued items and project manifests."""
    q_path = Path("queue.json")
    if q_path.exists():
        q = QueueFile(**json.loads(q_path.read_text(encoding="utf-8")))
        typer.echo(f"Queue items: {len(q.items)}")
        for item in q.items:
            typer.echo(f"  - {item.slug}: {item.status}")
    proj_root = Path("projects")
    if proj_root.exists():
        for p in sorted(proj_root.iterdir()):
            if p.is_dir():
                has_rights = (p / "rights.json").exists()
                has_script = (p / "02_script_manifest.json").exists()
                typer.echo(f"Project {p.name}: rights={has_rights}, script={has_script}")


@app.command()
def scout(
    query: str = typer.Option("", "--query", help="Optional theme/keyword."),
    candidate_count: int = typer.Option(3, "--candidate-count", help="Number of candidates to score."),
    license_scope: str = typer.Option("cc_only", "--license-scope", help="cc_only | cc_and_pd"),
    providers: str = typer.Option(
        "blender_peertube,wikimedia_commons,sepiasearch",
        "--providers",
        help="Comma-separated HD providers.",
    ),
    auto_produce: bool = typer.Option(False, "--auto-produce", help="Auto-render #1 winner if CC0/CC-BY."),
    publish_target: str = typer.Option("telegram", "--publish-target", help="Delivery target."),
    mock_llm: bool = typer.Option(False, "--mock-llm", help="Use deterministic mock LLM scores."),
) -> None:
    """Discover, validate, and score top-N free-to-use stories."""
    gemini_key = os.environ.get("GEMINI_API_KEY", "")
    rep = story_scout.run_scout(
        query=query,
        candidate_count=candidate_count,
        license_scope=license_scope,
        providers=[p.strip() for p in providers.split(",") if p.strip()],
        mock_llm=mock_llm,
        mock_http=False,
        gemini_api_key=gemini_key,
        auto_produce=auto_produce,
    )
    if rep.get("error"):
        typer.echo(f"Scout error: {rep['error']}")
        raise typer.Exit(code=1)

    typer.echo(f"Winner: {rep['winner_slug']} (score={rep['winner']['total_score']}/100)")
    for c in rep.get("candidates", []):
        typer.echo(
            f"  #{c['rank']} {c['title']} ({c['license_key']}) -> "
            f"tech={c['tech_score']} + story={c['story_score']} = {c['total_score']}/100"
        )

    if auto_produce and not rep.get("is_pd"):
        w = rep["winner"]
        typer.echo(f"Auto-producing #1 winner: {rep['winner_slug']}...")
        run(
            config=Path("config.yaml"),
            slug=rep["winner_slug"],
            video_source=w["video_url"],
            srt_source=w.get("srt_url") or None,
            mode="full_auto",
            style="commentary",
            publish_target=publish_target,
            mock_llm=mock_llm,
            mock_tts=False,
            mock_vision=False,
            force=True,
            split_part=0,
            max_duration=175,
            allow_reproduce=False,
        )


@app.command(name="mark-published")
def mark_published(
    slug: str = typer.Option(..., "--slug", help="Project slug."),
    platform: str = typer.Option(..., "--platform", help="youtube | instagram | both"),
    youtube_url: str = typer.Option("", "--youtube-url", help="YouTube URL."),
    instagram_url: str = typer.Option("", "--instagram-url", help="Instagram URL."),
) -> None:
    """Mark a project as published on YouTube and/or Instagram."""
    h = history.load()
    if platform in ("youtube", "both"):
        history.mark_published(h, slug=slug, platform="youtube", url=youtube_url)
    if platform in ("instagram", "both"):
        history.mark_published(h, slug=slug, platform="instagram", url=instagram_url)
    history.save(h)

    cal_path = Path("release_calendar_365.json")
    if cal_path.exists():
        from pipeline.models import ReleaseCalendar365
        cal = ReleaseCalendar365(**json.loads(cal_path.read_text(encoding="utf-8")))
        changed = False
        for s in cal.slots:
            if s.base_slug == slug or s.slot_id == slug:
                s.status = "published"
                changed = True
        if changed:
            cal_path.write_text(cal.model_dump_json(indent=2) + "\n", encoding="utf-8")

    typer.echo(f"Marked '{slug}' as published on {platform}.")


@app.command(name="history")
def show_history() -> None:
    """Print published/rendered story history summary."""
    h = history.load()
    typer.echo(f"Total tracked stories: {len(h.records)}")
    for r in h.records:
        yt = r.platforms.get("youtube")
        ig = r.platforms.get("instagram")
        yt_s = "YT:yes" if yt and yt.published else "YT:no"
        ig_s = "IG:yes" if ig and ig.published else "IG:no"
        typer.echo(f"  - {r.slug} ({r.work_title}) [{r.status}] {yt_s} {ig_s}")


def compute_series_ranges(
    allowed_start: float, allowed_end: float, parts: int
) -> list[tuple[float, float]]:
    """Partition [allowed_start, allowed_end] into N strictly chronological, non-overlapping slices."""
    n = max(1, parts)
    slice_len = max(5.0, (allowed_end - allowed_start) / n)
    return [
        (
            round(allowed_start + k * slice_len, 2),
            round(min(allowed_end, allowed_start + (k + 1) * slice_len), 2),
        )
        for k in range(n)
    ]


def _resolve_series_video_source(slug: str, explicit_source: Optional[str]) -> str:
    """Resolve video URL from CLI option, projects/<slug>/rights.json, calendar, queue, or catalog."""
    if explicit_source and explicit_source.strip():
        return explicit_source.strip()

    rights_path = Path("projects") / slug / "rights.json"
    rights_url = ""
    if rights_path.exists():
        try:
            rd = json.loads(rights_path.read_text(encoding="utf-8"))
            rights_url = str(rd.get("source_page_url") or "").strip()
            if any(
                rights_url.lower().endswith(ext)
                for ext in (".mp4", ".mkv", ".webm", ".mov")
            ) or "/download/videos/" in rights_url:
                return rights_url
        except Exception:
            pass

    cal_path = Path("release_calendar_365.json")
    if cal_path.exists():
        try:
            cal_data = json.loads(cal_path.read_text(encoding="utf-8"))
            for slot in cal_data.get("slots", []):
                if slot.get("base_slug") == slug or slot.get("slot_id") == slug:
                    url = str(slot.get("video_url") or "").strip()
                    if url:
                        return url
        except Exception:
            pass

    q_path = Path("queue.json")
    if q_path.exists():
        try:
            q_data = json.loads(q_path.read_text(encoding="utf-8"))
            for item in q_data.get("items", []):
                if item.get("slug") == slug:
                    url = str(item.get("video_source_url") or "").strip()
                    if url:
                        return url
        except Exception:
            pass

    cat_path = Path("assets/catalogs/open_movies.json")
    if cat_path.exists():
        try:
            cat_data = json.loads(cat_path.read_text(encoding="utf-8"))
            entries = cat_data if isinstance(cat_data, list) else cat_data.get("movies", [])
            for entry in entries:
                if entry.get("slug") == slug:
                    url = str(entry.get("video_url") or "").strip()
                    if url:
                        return url
        except Exception:
            pass

    if rights_url:
        return rights_url
    raise typer.BadParameter(
        f"Could not auto-resolve --video-source for slug '{slug}'. "
        "Pass --video-source explicitly or add a direct video URL to projects/<slug>/rights.json."
    )


def _write_series_github_summary(slug: str, summary: dict[str, Any]) -> None:
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if not summary_path:
        return
    lines = [
        f"## 3-Act Series Render Summary: `{slug}`",
        "",
        f"- **All Parts Passed QA:** {'YES' if summary.get('all_passed') else 'NO'}",
        f"- **Total Parts:** {summary.get('total_parts')}",
        "",
        "| Part | Headline | Duration | Commentary % | Freezes (s) | Bleeped | Max Drift | Max Gap | Max Overlap | CTA Pad | Emotions | LUFS | QA |",
        "| :--- | :--- | ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for p in summary.get("parts", []):
        m = p.get("metrics", {})
        status = "PASS" if p.get("passed") else "FAIL"
        frz_ts = ", ".join(f"{t:.1f}s" for t in m.get("freeze_timestamps", [])) or str(m.get("freeze_count", 0))
        bleeps = ", ".join(f"{b.get('word', '')}@{b.get('start_sec', 0):.1f}s" for b in m.get("bleeped_words", [])) or "none"
        cta_pad = m.get("cta_end_padding_sec", m.get("cta_end_offset_sec", 0.0))
        lines.append(
            f"| Part {p['part_number']}/{summary.get('total_parts')} "
            f"| {m.get('top_headline', '')} "
            f"| {m.get('video_duration_sec', 0):.1f}s "
            f"| {m.get('commentary_share', 0.0) * 100:.1f}% "
            f"| {frz_ts} "
            f"| {bleeps} "
            f"| {m.get('max_raw_drift_sec', 0.0):.2f}s "
            f"| {m.get('max_silent_gap_sec', 0.0):.1f}s "
            f"| {m.get('max_dialogue_overlap_sec', 0.0):.2f}s "
            f"| {cta_pad:.2f}s "
            f"| {m.get('distinct_emotions_count', 0)} "
            f"| {m.get('integrated_lufs', -99):.1f} "
            f"| {status} |"
        )
    lines.append("")
    with Path(summary_path).open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


@app.command(name="run-series")
def run_series(
    slug: str = typer.Option(..., "--slug", help="Base project slug."),
    video_source: Optional[str] = typer.Option(
        None, "--video-source", help="Video URL or local path (auto-resolved from rights/catalog if omitted)."
    ),
    parts: int = typer.Option(
        3, "--parts", help="Number of chronological parts (0 = auto-select 1-4 parts via deep StoryAnalysis)."
    ),
    only_parts: str = typer.Option(
        "", "--only-parts", help="Optional comma-separated 1-indexed part numbers to render (e.g. '2' or '2,3')."
    ),
    mode: str = typer.Option("chapter_commentary", "--mode", help="chapter_commentary | full_auto"),
    srt_source: Optional[str] = typer.Option(None, "--srt-source", help="Optional subtitle URL."),
    style: str = typer.Option("commentary", "--style", help="commentary | recap"),
    publish_target: str = typer.Option("artifact_only", "--publish-target", help="Delivery target."),
    force: bool = typer.Option(True, "--force/--no-force", help="Force regenerate 3-Act plan & scripts."),
    config: Path = typer.Option(Path("config.yaml"), "--config", help="Config YAML path."),
) -> None:
    """Render an N-part chronological 3-Act series sequentially and assert QA on every selected part."""
    resolved_source = _resolve_series_video_source(slug, video_source)
    cfg = _load_config(config)
    work_dir = Path(str(cfg.get("runtime", {}).get("work_dir", "/tmp/recap_work"))) / slug
    out_dir = work_dir / "output"
    project_dir = Path("projects") / slug

    # Adaptive part count (--parts 0): inspect the full film once and pick 1-4 parts so ZERO crux beats get dropped!
    if parts <= 0:
        strict_rights = bool(cfg.get("rights", {}).get("strict_rights_check", True))
        rights_rec = rights_guard.validate_rights(slug, project_dir, strict=strict_rights)
        src_local, _ = source_fetcher.fetch_source(resolved_source, work_dir, cfg)
        bounds_pre = content_bounds.detect_content_bounds(
            src_local,
            work_dir,
            cfg,
            project_dir=project_dir,
            exclude_head_hint_sec=rights_rec.exclude_head_sec,
            exclude_tail_hint_sec=rights_rec.exclude_tail_sec,
            force=force,
        )
        dlg_pre = chapter_slicer.extract_film_dialogue(src_local, work_dir, cfg, srt_source=srt_source)
        analysis_pre = story_analyzer.analyze_full_story(
            source_path=src_local,
            bounds=bounds_pre,
            base_slug=slug,
            work_title=rights_rec.work_title,
            project_dir=project_dir,
            work_dir=work_dir,
            config=cfg,
            dialogue_segments=dlg_pre,
            force=force,
        )
        parts = max(1, min(4, int(analysis_pre.recommended_parts)))
        typer.echo(
            f"Deep StoryAnalysis selected {parts} part(s) for '{slug}' "
            f"({len(analysis_pre.crux_moments)} crux moments, {analysis_pre.antagonist_count} antagonist(s))."
        )

    if only_parts.strip():
        selected_parts = sorted({int(x.strip()) for x in only_parts.split(",") if x.strip()})
        if not selected_parts or any(p < 1 or p > parts for p in selected_parts):
            raise typer.BadParameter(f"--only-parts={only_parts!r} must contain integers in [1, {parts}].")
    else:
        selected_parts = list(range(1, parts + 1))

    for k in selected_parts:
        typer.echo(f"Rendering {slug} Part {k}/{parts} (mode={mode})...")
        run(
            config=config,
            slug=slug,
            video_source=resolved_source,
            srt_source=srt_source,
            mode=mode,
            style=style,
            publish_target=publish_target,
            mock_llm=False,
            mock_tts=False,
            mock_vision=False,
            force=force,
            split_part=k,
            total_parts=parts,
            max_duration=175,
            allow_reproduce=True,
        )

    # Aggregate series QA summary & copy Story-First planning + deep analysis artifacts into output directory
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in (
        "content_bounds.json",
        "story_analysis.json",
        "scene_analysis.json",
        "story_blueprint.json",
        "three_act_plan.json",
    ):
        src_f = project_dir / fname
        if src_f.exists():
            shutil.copy2(src_f, out_dir / fname)

    parts_summary: list[dict[str, Any]] = []
    all_passed = True
    for k in selected_parts:
        mp4_p = out_dir / f"part{k}_final_short.mp4"
        qa_p = out_dir / f"part{k}_qa_report.json"
        if not mp4_p.exists() or not qa_p.exists():
            all_passed = False
            parts_summary.append(
                {
                    "part_number": k,
                    "passed": False,
                    "failures": [f"Missing output video or QA report for Part {k}"],
                    "metrics": {},
                }
            )
            continue
        qa_data = json.loads(qa_p.read_text(encoding="utf-8"))
        qa_data["part_number"] = k
        qa_data["video_file"] = mp4_p.name
        qa_data["video_size_mb"] = round(mp4_p.stat().st_size / (1024 * 1024), 2)
        if not qa_data.get("passed"):
            all_passed = False
        parts_summary.append(qa_data)

    crux_cov_summary: dict[str, Any] = {}
    bp_file = project_dir / "story_blueprint.json"
    if bp_file.exists():
        try:
            from pipeline.models import StoryBlueprint as _SB

            bp_loaded = _SB(**json.loads(bp_file.read_text(encoding="utf-8")))
            cov_errs, cov_metrics = qa_validator.check_crux_and_highlights_coverage(bp_loaded)
            crux_cov_summary = {"passed": not cov_errs, "failures": cov_errs, **cov_metrics}
        except Exception as exc:
            log.warning("Could not compute series crux_coverage summary (%s).", exc)

    qa_summary = {
        "slug": slug,
        "total_parts": parts,
        "selected_parts": selected_parts,
        "all_passed": all_passed,
        "crux_coverage": crux_cov_summary,
        "parts": parts_summary,
    }
    summary_text = json.dumps(qa_summary, indent=2) + "\n"
    (out_dir / "qa_summary.json").write_text(summary_text, encoding="utf-8")
    project_dir.mkdir(parents=True, exist_ok=True)
    (project_dir / "qa_summary.json").write_text(summary_text, encoding="utf-8")
    _write_series_github_summary(slug, qa_summary)

    if not all_passed:
        log.error("Series QA failed for one or more parts of '%s'.", slug)
        sys.exit(7)
    typer.echo(f"All {len(selected_parts)} selected part(s) {selected_parts} of '{slug}' rendered and passed QA!")


def run_chapter_commentary(
    cfg: dict[str, Any],
    slug: str,
    source_path: Path,
    rights_rec: Any,
    allowed_range: tuple[float, float],
    split_part: int,
    total_parts: int,
    project_dir: Path,
    work_dir: Path,
    out_dir: Path,
    *,
    srt_source: Optional[str] = None,
    force: bool = False,
    mock_llm: bool = False,
    mock_tts: bool = False,
) -> tuple[Path, Any, dict[str, Any]]:
    """Execute Story-First chapter_commentary mode: ContentBounds -> StoryBlueprint -> Kiko 0.0s Hook -> QA Critic."""
    out_dir.mkdir(parents=True, exist_ok=True)
    project_dir.mkdir(parents=True, exist_ok=True)
    eff_parts = total_parts if split_part > 0 else 1

    # 0. Mandatory Pre-Processing: Detect & hard-exclude opening logos/title cards and closing credits!
    bounds = content_bounds.detect_content_bounds(
        source_path,
        work_dir,
        cfg,
        project_dir=project_dir,
        exclude_head_hint_sec=rights_rec.exclude_head_sec,
        exclude_tail_hint_sec=rights_rec.exclude_tail_sec,
        mock_llm=mock_llm,
        force=(force and split_part <= 1),
    )
    (out_dir / "content_bounds.json").write_text(
        bounds.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    log.info(
        "ContentBounds locked for %s: story=[%.1fs, %.1fs] credits=%s method=%s",
        slug,
        bounds.story_start_sec,
        bounds.story_end_sec,
        bounds.credits_start_sec,
        bounds.detection_method,
    )

    # 1. Extract/cache full-film timestamped dialogue once per film (works on dialogue-heavy & dialogue-free)
    dialogue_segments = chapter_slicer.extract_film_dialogue(
        source_path, work_dir, cfg, srt_source=srt_source, mock_whisper=mock_llm
    )

    # 2. Story-First Full-Movie Blueprint (Part 1 generates unified plan for ALL parts; Part 2..N reuse it)
    blueprint = story_blueprint.build_or_load_story_blueprint(
        source_path=source_path,
        bounds=bounds,
        total_parts=eff_parts,
        base_slug=slug,
        work_title=rights_rec.work_title,
        project_dir=project_dir,
        work_dir=work_dir,
        config=cfg,
        dialogue_segments=dialogue_segments,
        mock_llm=mock_llm,
        force=(force and split_part <= 1),
    )
    (out_dir / "story_blueprint.json").write_text(
        blueprint.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    scene_analysis_obj: SceneAnalysisReport | None = None
    for aux_name in ("story_analysis.json", "scene_analysis.json"):
        aux_src = project_dir / aux_name
        if aux_src.exists():
            shutil.copy2(aux_src, out_dir / aux_name)
    sa_rep_path = project_dir / "scene_analysis.json"
    if sa_rep_path.exists():
        try:
            scene_analysis_obj = SceneAnalysisReport(**json.loads(sa_rep_path.read_text(encoding="utf-8")))
        except Exception as exc:
            log.warning("Could not load %s for anti-filler QA gate (%s).", sa_rep_path, exc)

    part_idx = max(0, min(len(blueprint.part_plans) - 1, (split_part - 1) if split_part > 0 else 0))
    part_plan = blueprint.part_plans[part_idx]
    prev_cliff = blueprint.part_plans[part_idx - 1].cliffhanger_or_payoff_summary if part_idx > 0 else ""
    next_cliff = part_plan.cliffhanger_or_payoff_summary

    part_work = work_dir / f"part_{part_plan.part_number}"
    part_work.mkdir(parents=True, exist_ok=True)

    # 3. Assemble [0.0s bright high-motion flash-forward hook] + [chronological ordered_clips] strictly inside bounds
    bound_viols = content_bounds.assert_clips_within_bounds(
        [(c.src_start_sec, c.src_end_sec) for c in part_plan.ordered_clips],
        bounds,
    )
    if bound_viols:
        raise RuntimeError(f"{slug} Part {part_plan.part_number} clips violate ContentBounds: {bound_viols}")
    # 2b. Re-anchor every key clip on the window where its action is VISIBLY happening in the source frames
    loc_changes = clip_localizer.localize_crux_clips(
        source_path,
        part_plan,
        list(blueprint.crux_moments or []),
        bounds,
        cfg,
        part_work,
        mock_llm=mock_llm,
        label=f"crux_localizer_p{part_plan.part_number}",
    )
    (out_dir / f"part{part_plan.part_number}_clip_localization.json").write_text(
        json.dumps(loc_changes, indent=2) + "\n", encoding="utf-8"
    )
    # 2c. Keep the final Short inside the duration budget (hook + freezes + CTA headroom reserved)
    cc_budget = cfg.get("chapter_commentary", {})
    max_clip_total = float(cc_budget.get("max_chapter_sec", 115.0)) - 15.0
    clip_localizer.enforce_part_budget(part_plan, list(blueprint.crux_moments or []), max_clip_total)

    chapter_raw, _map_path, timeline_map = chapter_slicer.assemble_blueprint_chapter(
        source_path=source_path,
        part_plan=part_plan,
        bounds=bounds,
        dialogue_segments=dialogue_segments,
        project_dir=project_dir,
        work_dir=part_work,
        config=cfg,
        mock_whisper=mock_llm,
    )
    assembled_dur = float(timeline_map["assembled_duration_sec"])
    busy_intervals = list(timeline_map.get("busy_intervals", []))
    chapter_words = list(timeline_map.get("chapter_words", []))
    ordered_clips_meta = list(timeline_map.get("ordered_clips", []))
    last_movie_word_end = float(timeline_map.get("last_movie_word_end_sec", 0.0))
    ending_cov_pct = timeline_map.get("ending_coverage_pct")
    verified_badge = timeline_map.get("verified_callout_badge")
    callout_start_sec = timeline_map.get("callout_start_sec")
    ch_slice = ChapterSlice(
        part_number=part_plan.part_number,
        total_parts=part_plan.total_parts,
        start_sec=0.0,
        end_sec=assembled_dur,
        duration_sec=assembled_dur,
        top_headline=part_plan.top_headline,
    )

    # 3b. Detect baked-in letterbox bars, smart horizontal subject center & maximized vertical stage layout
    crop_box = None if mock_llm else chapter_composer.detect_active_crop(chapter_raw)
    subject_cx = 0.5 if mock_llm else chapter_composer.detect_subject_center_x(chapter_raw)
    raw_info = ffutil.probe(chapter_raw)
    raw_v = next((s for s in raw_info.get("streams", []) if s.get("codec_type") == "video"), {})
    active_w = crop_box[0] if crop_box else int(raw_v.get("width", 1920))
    active_h = crop_box[1] if crop_box else int(raw_v.get("height", 1080))
    layout = chapter_composer.compute_vertical_layout(active_w, active_h)
    log.info(
        "Part %d/%d layout (active=%dx%d, crop=%s, subject_cx=%.3f): %s",
        part_plan.part_number,
        part_plan.total_parts,
        active_w,
        active_h,
        crop_box,
        subject_cx,
        layout,
    )

    # 4. Native Gemini MP4 video+audio watching (480p 5fps 64k + burned MM:SS) in live mode; sheets ONLY for mock_llm
    video_proxy: Path | None = None
    sheets: list[Path] | None = None
    if mock_llm:
        sheet_interval = float(cfg.get("chapter_commentary", {}).get("contact_sheet_interval_sec", 2.0))
        sheets = chapter_slicer.extract_chapter_contact_sheets(
            chapter_raw, assembled_dur, sheet_interval, part_work, prefix=f"part_{part_plan.part_number}_sheet"
        )
    else:
        video_proxy = chapter_slicer.build_gemini_video_proxy(
            chapter_raw,
            part_work / f"part_{part_plan.part_number}_gemini_proxy.mp4",
            height=480,
            fps=5,
            audio_bitrate="64k",
            burn_timecode=True,
        )
        # 4b. Verify every clip's description against REAL frames (fixes mislabeled characters/actions in plot notes)
        ordered_clips_meta = chapter_commentator.verify_clip_visuals(
            chapter_raw,
            ordered_clips_meta,
            list(getattr(blueprint, "characters", []) or []),
            rights_rec.work_title,
            cfg,
            part_work,
            mock_llm=mock_llm,
            label=f"clip_visual_verify_p{part_plan.part_number}",
        )
        (out_dir / f"part{part_plan.part_number}_verified_clips.json").write_text(
            json.dumps(ordered_clips_meta, indent=2) + "\n", encoding="utf-8"
        )

    cc_cfg = cfg.get("chapter_commentary", {})
    min_share_req = float(cc_cfg.get("min_commentary_share", 0.18))
    max_share_req = float(cc_cfg.get("max_commentary_share", 0.38))
    chapter_scene_cuts = list(timeline_map.get("scene_cuts", []))
    max_synth_passes = 1 if mock_llm else 3
    pre_render_feedback = ""
    prev_script_json = ""
    sync_audit: dict[str, Any] = {
        "audited": False,
        "passed": True,
        "too_early_count": 0,
        "too_late_count": 0,
        "issues": [],
        "verdicts": [],
    }
    qv_report_dict: dict[str, Any] = {"passed": True, "failures": [], "warnings": [], "checks": {}}

    for synth_pass in range(1, max_synth_passes + 1):
        try:
            new_script = chapter_commentator.generate_chapter_commentary(
                sheets,
                ch_slice,
                rights_rec.work_title,
                cfg,
                video_proxy_path=video_proxy,
                dialogue_timeline=str(timeline_map.get("dialogue_timeline_text", "")),
                busy_intervals=busy_intervals,
                open_gaps=list(timeline_map.get("open_gaps", [])),
                scene_cuts=chapter_scene_cuts,
                last_movie_word_end=last_movie_word_end,
                previous_cliffhanger=prev_cliff,
                next_cliffhanger_goal=next_cliff,
                genre_hint=blueprint.genre,
                top_headline=part_plan.top_headline,
                mock_llm=mock_llm,
                extra_feedback=pre_render_feedback,
                previous_script_json=prev_script_json,
                story_blueprint=blueprint,
                part_plan=part_plan,
                ordered_clips=ordered_clips_meta,
            )
        except RuntimeError as exc:
            if synth_pass == 1:
                raise
            # A regeneration pass failed outright: keep the previous pass's synthesized script/audio and finish
            log.warning(
                "Part %d regeneration pass %d failed (%s); keeping pass %d script for final QA.",
                part_plan.part_number,
                synth_pass,
                str(exc)[:200],
                synth_pass - 1,
            )
            break
        script = new_script
        (out_dir / f"part{part_plan.part_number}_script.json").write_text(
            script.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )

        # 5. Synthesize consistent-voice commentary + freeze-frame timeline expansion + meme micro-SFX + phrase captions
        full_wav, timings_json, ass_path = chapter_commentator.synthesize_timed_commentary(
            script,
            assembled_dur,
            part_work,
            cfg,
            mock_tts=mock_tts,
            busy_intervals=busy_intervals,
            scene_cuts=chapter_scene_cuts,
            ordered_clips=ordered_clips_meta,
            seam_y=None,
        )
        timings = json.loads(timings_json.read_text(encoding="utf-8"))
        expansion_meta = json.loads((part_work / "03_timeline_expansion.json").read_text(encoding="utf-8"))
        expanded_dur = float(expansion_meta["expanded_duration_sec"])
        freeze_events = list(expansion_meta.get("freeze_events", []))

        # 5b. Pre-render 5-gate Story-First QA Critic (align clip impact windows to freeze-expanded timeline!)
        expanded_clips_meta: list[dict[str, Any]] = []
        for cm in ordered_clips_meta:
            raw_cs = float(cm.get("chapter_start_sec", 0.0))
            raw_ce = float(cm.get("chapter_end_sec", raw_cs))
            s_shift = sum(float(fe["freeze_dur_sec"]) for fe in freeze_events if float(fe["raw_time_sec"]) <= raw_cs + 1e-4)
            e_shift = sum(float(fe["freeze_dur_sec"]) for fe in freeze_events if float(fe["raw_time_sec"]) <= raw_ce + 1e-4)
            expanded_clips_meta.append(
                {
                    **cm,
                    "chapter_start_sec": round(raw_cs + s_shift, 3),
                    "chapter_end_sec": round(raw_ce + e_shift, 3),
                }
            )
        exp_callout_t = None
        if callout_start_sec is not None:
            cs_val = float(callout_start_sec)
            c_shift = sum(float(fe["freeze_dur_sec"]) for fe in freeze_events if float(fe["raw_time_sec"]) <= cs_val + 1e-4)
            exp_callout_t = round(cs_val + c_shift, 2)

        qv_res = qa_validator.validate_storyboard_and_audio(
            blueprint=blueprint,
            part_plan=part_plan,
            script=script,
            timings=timings,
            total_duration_sec=expanded_dur,
            config=cfg,
            chapter_video_path=None if mock_llm else chapter_raw,
            timeline_clips=expanded_clips_meta,
            callout_start_sec=exp_callout_t,
            scene_analysis=scene_analysis_obj,
            mock_mode=mock_llm,
        )
        qv_report_dict = qv_res.model_dump()
        (out_dir / f"part{part_plan.part_number}_qa_validator.json").write_text(
            json.dumps(qv_report_dict, indent=2) + "\n", encoding="utf-8"
        )

        # 5c. Surgical dead-air gap-fill (up to 2 fast rounds) grounded on REAL extracted JPEG frames
        max_gap_cfg = float(cc_cfg.get("max_silent_gap_sec", 10.5))
        max_imp_cfg = float(cc_cfg.get("max_impact_gap_sec", 13.0))
        reaction_lag_cfg = float(cc_cfg.get("reaction_lag_sec", 0.65))
        for gf_round in range(1, 3):
            if mock_llm:
                break
            bad_gaps = list((qv_res.checks.get("pacing_and_dead_air") or {}).get("bad_gaps", []))
            cur_share = float(expansion_meta.get("commentary_share", 0.0))
            if not bad_gaps or cur_share >= max_share_req - 0.04:
                break
            patched_script, added_cnt = chapter_commentator.fill_dead_air_gaps_surgically(
                script=script,
                timings=timings,
                freeze_events=freeze_events,
                raw_chapter_duration=assembled_dur,
                expanded_duration=expanded_dur,
                ordered_clips_meta=ordered_clips_meta,
                expanded_clips_meta=expanded_clips_meta,
                work_title=rights_rec.work_title,
                story_logline=blueprint.logline,
                config=cfg,
                busy_intervals=busy_intervals,
                scene_cuts=chapter_scene_cuts,
                chapter_video_path=None if mock_llm else chapter_raw,
                work_dir=part_work,
                max_gap_sec=max_gap_cfg,
                max_impact_gap_sec=max_imp_cfg,
                mock_llm=mock_llm,
                label=f"gap_fill_p{part_plan.part_number}_pass{synth_pass}_r{gf_round}",
            )
            if added_cnt <= 0:
                break
            script = patched_script
            (out_dir / f"part{part_plan.part_number}_script.json").write_text(
                script.model_dump_json(indent=2) + "\n", encoding="utf-8"
            )
            full_wav, timings_json, ass_path = chapter_commentator.synthesize_timed_commentary(
                script,
                assembled_dur,
                part_work,
                cfg,
                mock_tts=mock_tts,
                busy_intervals=busy_intervals,
                scene_cuts=chapter_scene_cuts,
                ordered_clips=ordered_clips_meta,
                seam_y=None,
            )
            timings = json.loads(timings_json.read_text(encoding="utf-8"))
            expansion_meta = json.loads((part_work / "03_timeline_expansion.json").read_text(encoding="utf-8"))
            expanded_dur = float(expansion_meta["expanded_duration_sec"])
            freeze_events = list(expansion_meta.get("freeze_events", []))
            expanded_clips_meta = []
            for cm in ordered_clips_meta:
                raw_cs = float(cm.get("chapter_start_sec", 0.0))
                raw_ce = float(cm.get("chapter_end_sec", raw_cs))
                s_shift = sum(float(fe["freeze_dur_sec"]) for fe in freeze_events if float(fe["raw_time_sec"]) <= raw_cs + 1e-4)
                e_shift = sum(float(fe["freeze_dur_sec"]) for fe in freeze_events if float(fe["raw_time_sec"]) <= raw_ce + 1e-4)
                expanded_clips_meta.append(
                    {
                        **cm,
                        "chapter_start_sec": round(raw_cs + s_shift, 3),
                        "chapter_end_sec": round(raw_ce + e_shift, 3),
                    }
                )
            exp_callout_t = None
            if callout_start_sec is not None:
                cs_val = float(callout_start_sec)
                c_shift = sum(float(fe["freeze_dur_sec"]) for fe in freeze_events if float(fe["raw_time_sec"]) <= cs_val + 1e-4)
                exp_callout_t = round(cs_val + c_shift, 2)
            qv_res = qa_validator.validate_storyboard_and_audio(
                blueprint=blueprint,
                part_plan=part_plan,
                script=script,
                timings=timings,
                total_duration_sec=expanded_dur,
                config=cfg,
                chapter_video_path=None if mock_llm else chapter_raw,
                timeline_clips=expanded_clips_meta,
                callout_start_sec=exp_callout_t,
                scene_analysis=scene_analysis_obj,
                mock_mode=mock_llm,
            )
            qv_report_dict = qv_res.model_dump()
            (out_dir / f"part{part_plan.part_number}_qa_validator.json").write_text(
                json.dumps(qv_report_dict, indent=2) + "\n", encoding="utf-8"
            )

        if mock_llm:
            break

        # 5d. Scene-consistency & early-timing repair: check every cue against real BEFORE/START/AFTER frames;
        # shift TOO_EARLY cues forward to when the action actually appears, rewrite captions/mismatches, or drop unfixables.
        script, relevance_report = chapter_commentator.audit_and_repair_cue_relevance(
            chapter_raw,
            script,
            timings,
            ordered_clips_meta,
            assembled_dur,
            rights_rec.work_title,
            cfg,
            part_work,
            mock_llm=mock_llm,
            reaction_lag_sec=reaction_lag_cfg,
            busy_intervals=busy_intervals,
            label=f"cue_relevance_p{part_plan.part_number}_pass{synth_pass}",
        )
        (out_dir / f"part{part_plan.part_number}_cue_relevance.json").write_text(
            json.dumps(relevance_report, indent=2) + "\n", encoding="utf-8"
        )
        log.info(
            "Part %d cue relevance audit: checked=%d mismatches=%d shifted=%d rewritten=%d dropped=%d",
            part_plan.part_number,
            relevance_report.get("checked", 0),
            relevance_report.get("mismatches", 0),
            relevance_report.get("shifted", 0),
            relevance_report.get("rewritten", 0),
            relevance_report.get("dropped", 0),
        )
        rel_changes = (
            int(relevance_report.get("rewritten", 0))
            + int(relevance_report.get("shifted", 0))
            + int(relevance_report.get("dropped", 0))
        )
        if rel_changes > 0:
            (out_dir / f"part{part_plan.part_number}_script.json").write_text(
                script.model_dump_json(indent=2) + "\n", encoding="utf-8"
            )
            full_wav, timings_json, ass_path = chapter_commentator.synthesize_timed_commentary(
                script,
                assembled_dur,
                part_work,
                cfg,
                mock_tts=mock_tts,
                busy_intervals=busy_intervals,
                scene_cuts=chapter_scene_cuts,
                ordered_clips=ordered_clips_meta,
                seam_y=None,
            )
            timings = json.loads(timings_json.read_text(encoding="utf-8"))
            expansion_meta = json.loads((part_work / "03_timeline_expansion.json").read_text(encoding="utf-8"))
            expanded_dur = float(expansion_meta["expanded_duration_sec"])
            freeze_events = list(expansion_meta.get("freeze_events", []))
            expanded_clips_meta = []
            for cm in ordered_clips_meta:
                raw_cs = float(cm.get("chapter_start_sec", 0.0))
                raw_ce = float(cm.get("chapter_end_sec", raw_cs))
                s_shift = sum(float(fe["freeze_dur_sec"]) for fe in freeze_events if float(fe["raw_time_sec"]) <= raw_cs + 1e-4)
                e_shift = sum(float(fe["freeze_dur_sec"]) for fe in freeze_events if float(fe["raw_time_sec"]) <= raw_ce + 1e-4)
                expanded_clips_meta.append(
                    {
                        **cm,
                        "chapter_start_sec": round(raw_cs + s_shift, 3),
                        "chapter_end_sec": round(raw_ce + e_shift, 3),
                    }
                )
            exp_callout_t = None
            if callout_start_sec is not None:
                cs_val = float(callout_start_sec)
                c_shift = sum(float(fe["freeze_dur_sec"]) for fe in freeze_events if float(fe["raw_time_sec"]) <= cs_val + 1e-4)
                exp_callout_t = round(cs_val + c_shift, 2)
            qv_res = qa_validator.validate_storyboard_and_audio(
                blueprint=blueprint,
                part_plan=part_plan,
                script=script,
                timings=timings,
                total_duration_sec=expanded_dur,
                config=cfg,
                chapter_video_path=chapter_raw,
                timeline_clips=expanded_clips_meta,
                callout_start_sec=exp_callout_t,
                scene_analysis=scene_analysis_obj,
                mock_mode=mock_llm,
            )
            qv_report_dict = qv_res.model_dump()
            (out_dir / f"part{part_plan.part_number}_qa_validator.json").write_text(
                json.dumps(qv_report_dict, indent=2) + "\n", encoding="utf-8"
            )
        expansion_meta["cue_relevance_audit"] = relevance_report
        (part_work / "03_timeline_expansion.json").write_text(json.dumps(expansion_meta, indent=2) + "\n", encoding="utf-8")

        # 5e. Final-pass deterministic safety valve: if measured edge-tts share still exceeds max_share_req,
        # drop tightest-spaced non-freeze mid-chapter cues so commentary never ships above the sparse budget.
        cur_rt_share = float(expansion_meta.get("commentary_share", 0.0))
        if synth_pass == max_synth_passes and cur_rt_share > max_share_req and not mock_llm:
            tgt_rng = cc_cfg.get("target_commentary_share_range", [0.24, 0.34])
            tgt_hi = float(tgt_rng[1]) if isinstance(tgt_rng, list | tuple) and len(tgt_rng) >= 2 else max_share_req - 0.04
            pruned_script, pruned_ids = chapter_commentator.prune_excess_commentary_cues(
                script,
                assembled_dur,
                max_share=max_share_req,
                target_share=tgt_hi,
                max_gap_sec=max_gap_cfg,
                timings=timings,
                expanded_duration_sec=expanded_dur,
            )
            if pruned_ids:
                script = pruned_script
                (out_dir / f"part{part_plan.part_number}_script.json").write_text(
                    script.model_dump_json(indent=2) + "\n", encoding="utf-8"
                )
                full_wav, timings_json, ass_path = chapter_commentator.synthesize_timed_commentary(
                    script,
                    assembled_dur,
                    part_work,
                    cfg,
                    mock_tts=mock_tts,
                    busy_intervals=busy_intervals,
                    scene_cuts=chapter_scene_cuts,
                    ordered_clips=ordered_clips_meta,
                    seam_y=None,
                )
                timings = json.loads(timings_json.read_text(encoding="utf-8"))
                expansion_meta = json.loads((part_work / "03_timeline_expansion.json").read_text(encoding="utf-8"))
                expanded_dur = float(expansion_meta["expanded_duration_sec"])
                freeze_events = list(expansion_meta.get("freeze_events", []))
                expanded_clips_meta = []
                for cm in ordered_clips_meta:
                    raw_cs = float(cm.get("chapter_start_sec", 0.0))
                    raw_ce = float(cm.get("chapter_end_sec", raw_cs))
                    s_shift = sum(float(fe["freeze_dur_sec"]) for fe in freeze_events if float(fe["raw_time_sec"]) <= raw_cs + 1e-4)
                    e_shift = sum(float(fe["freeze_dur_sec"]) for fe in freeze_events if float(fe["raw_time_sec"]) <= raw_ce + 1e-4)
                    expanded_clips_meta.append(
                        {
                            **cm,
                            "chapter_start_sec": round(raw_cs + s_shift, 3),
                            "chapter_end_sec": round(raw_ce + e_shift, 3),
                        }
                    )
                qv_res = qa_validator.validate_storyboard_and_audio(
                    blueprint=blueprint,
                    part_plan=part_plan,
                    script=script,
                    timings=timings,
                    total_duration_sec=expanded_dur,
                    config=cfg,
                    chapter_video_path=chapter_raw,
                    timeline_clips=expanded_clips_meta,
                    callout_start_sec=exp_callout_t,
                    scene_analysis=scene_analysis_obj,
                    mock_mode=mock_llm,
                )
                qv_report_dict = qv_res.model_dump()
                (out_dir / f"part{part_plan.part_number}_qa_validator.json").write_text(
                    json.dumps(qv_report_dict, indent=2) + "\n", encoding="utf-8"
                )
                expansion_meta["cue_relevance_audit"] = relevance_report
                (part_work / "03_timeline_expansion.json").write_text(
                    json.dumps(expansion_meta, indent=2) + "\n", encoding="utf-8"
                )

        # Fast pre-render real-TTS + Story-First QA Critic + narration-sync gate (BEFORE 1080p FFmpeg render!)
        rt_issues: list[str] = list(qv_res.failures)
        unresolved_rel = [
            d
            for d in relevance_report.get("details", [])
            if not d.get("applied") and d.get("kind", "mismatch") in ("mismatch", "too_early")
        ]
        if len(unresolved_rel) >= 1:
            rt_issues.append(
                "SCENE MISMATCH: these cues do not match what is visible on screen when spoken — "
                + "; ".join(f"cue {d['cue_id']} '{d['old']}' ({d['reason'][:80]})" for d in unresolved_rel[:5])
                + ". React ONLY AFTER the visual moment is visibly on screen at each cue's timestamp."
            )
        rt_share = float(expansion_meta.get("commentary_share", 0.0))
        rt_gap = float(expansion_meta.get("max_silent_gap_sec", 0.0))
        rt_drift = float(expansion_meta.get("max_raw_drift_sec", 0.0))
        rt_ov = float(expansion_meta.get("max_dialogue_overlap_sec", 0.0))
        rt_frz = int(expansion_meta.get("freeze_count", 0))
        rt_pre_early = float(expansion_meta.get("max_pre_event_early_sec", 0.0))
        rt_late_start = float(expansion_meta.get("max_late_start_after_event_end_sec", 0.0))
        rt_post_spill = float(expansion_meta.get("max_post_event_spill_sec", 0.0))

        if rt_share < min_share_req:
            need_extra_w = max(10, round((min_share_req + 0.08 - rt_share) * expanded_dur * 3.4))
            rt_issues.append(
                f"Real edge-tts measured only {rt_share:.1%} active commentary (< {min_share_req:.0%} floor)! "
                f"ADD ~{need_extra_w} MORE WORDS (1-2 crisp 5-8 word reaction cues) to keep momentum."
            )
        elif rt_share > max_share_req:
            cut_pct = max(15, min(60, round((1.0 - (max_share_req - 0.08) / max(0.01, rt_share)) * 100.0)))
            rt_issues.append(
                f"Real edge-tts measured {rt_share:.1%} active commentary (> {max_share_req:.0%} ceiling)! "
                f"DROP the weakest filler cues and cut talk time by ~{cut_pct}% (target 24%-34%, 5-8 words per cue)."
            )
        if rt_drift > 2.9:
            rt_issues.append(
                f"Real edge-tts raw cue drift {rt_drift:.2f}s (> 2.9s); place cues strictly inside OPEN_GAPs or freeze_frame=true."
            )
        if rt_ov > 0.44:
            rt_issues.append(f"Real edge-tts dialogue overlap {rt_ov:.2f}s (> 0.44s); avoid BUSY_DIALOGUE windows.")
        if rt_frz < 2:
            rt_issues.append(f"Only {rt_frz} freeze roasts rendered (need >= 2).")
        if rt_pre_early > 0.05:
            rt_issues.append(
                f"Narration started {rt_pre_early:.2f}s BEFORE visual_event_sec; ALWAYS set start_sec >= visual_event_sec + {reaction_lag_cfg:.2f}s."
            )
        if rt_late_start > 0.10:
            rt_issues.append(
                f"Narration started {rt_late_start:.2f}s AFTER visual_event_end_sec; place cue earlier inside the shot or set freeze_frame=true."
            )
        if rt_post_spill > 1.45:
            rt_issues.append(
                f"Narration spilled {rt_post_spill:.2f}s AFTER visual_event_end_sec; tighten to 5-8 words or set freeze_frame=true on that shot."
            )

        # Independent multimodal visual-audio sync audit on the 480p timecode proxy BEFORE full 1080p render!
        if not rt_issues or synth_pass == max_synth_passes:
            sync_audit = chapter_commentator.audit_narration_scene_alignment(
                video_proxy,
                timings,
                assembled_dur,
                cfg,
                mock_llm=mock_llm,
                label=f"narration_sync_audit_p{part_plan.part_number}_pass{synth_pass}",
            )
            expansion_meta["narration_sync_audit"] = sync_audit
            (part_work / "03_timeline_expansion.json").write_text(
                json.dumps(expansion_meta, indent=2) + "\n", encoding="utf-8"
            )
            # Auto-fix: move lines that start before their action to just after it, then re-check once
            if int(sync_audit.get("too_early_count", 0)) > 0 and not mock_llm:
                script, shifted_ids = chapter_commentator.apply_too_early_shifts(
                    script,
                    timings,
                    sync_audit,
                    assembled_dur,
                    reaction_lag_sec=reaction_lag_cfg,
                    max_shift_sec=10.0,
                )
                if shifted_ids:
                    (out_dir / f"part{part_plan.part_number}_script.json").write_text(
                        script.model_dump_json(indent=2) + "\n", encoding="utf-8"
                    )
                    full_wav, timings_json, ass_path = chapter_commentator.synthesize_timed_commentary(
                        script,
                        assembled_dur,
                        part_work,
                        cfg,
                        mock_tts=mock_tts,
                        busy_intervals=busy_intervals,
                        scene_cuts=chapter_scene_cuts,
                        ordered_clips=ordered_clips_meta,
                        seam_y=None,
                    )
                    timings = json.loads(timings_json.read_text(encoding="utf-8"))
                    expansion_meta = json.loads((part_work / "03_timeline_expansion.json").read_text(encoding="utf-8"))
                    expanded_dur = float(expansion_meta["expanded_duration_sec"])
                    freeze_events = list(expansion_meta.get("freeze_events", []))
                    rt_share = float(expansion_meta.get("commentary_share", rt_share))
                    rt_gap = float(expansion_meta.get("max_silent_gap_sec", rt_gap))
                    rt_drift = float(expansion_meta.get("max_raw_drift_sec", rt_drift))
                    rt_ov = float(expansion_meta.get("max_dialogue_overlap_sec", rt_ov))
                    rt_frz = int(expansion_meta.get("freeze_count", rt_frz))
                    sync_audit = chapter_commentator.audit_narration_scene_alignment(
                        video_proxy,
                        timings,
                        assembled_dur,
                        cfg,
                        mock_llm=mock_llm,
                        label=f"narration_sync_audit_p{part_plan.part_number}_pass{synth_pass}_fix",
                    )
                    sync_audit["auto_shifted_cue_ids"] = shifted_ids
                    expansion_meta["narration_sync_audit"] = sync_audit
                    (part_work / "03_timeline_expansion.json").write_text(
                        json.dumps(expansion_meta, indent=2) + "\n", encoding="utf-8"
                    )
            for audit_err in sync_audit.get("issues", []):
                rt_issues.append(
                    f"VISUAL TIMING AUDIT FAILED: {audit_err} "
                    f"(Fix start_sec strictly AFTER visual_event_sec + {reaction_lag_cfg:.2f}s, NEVER before the action, and rewrite any NOT_VISIBLE action to match ONLY what is visibly in the video frames!)"
                )

        if not rt_issues:
            log.info(
                "Part %d/%d pre-render Story-First QA Critic & visual-sync PASSED "
                "(dur=%.1fs, share=%.1f%%, max_gap=%.2fs, drift=%.2fs, voice=%s, freezes=%d, visual_audit=%s).",
                part_plan.part_number,
                part_plan.total_parts,
                expanded_dur,
                rt_share * 100.0,
                rt_gap,
                rt_drift,
                expansion_meta.get("voice_used", ""),
                rt_frz,
                "PASS" if sync_audit.get("audited") else "SKIP",
            )
            break

        if synth_pass == max_synth_passes:
            log.warning(
                "Part %d/%d pre-render Story-First QA exhausted %d passes with remaining issues (QA gate will verify): %s",
                part_plan.part_number,
                part_plan.total_parts,
                max_synth_passes,
                rt_issues,
            )
            break

        log.warning(
            "Part %d/%d pre-render Story-First QA (pass %d/%d) failed before video render: %s",
            part_plan.part_number,
            part_plan.total_parts,
            synth_pass,
            max_synth_passes,
            rt_issues,
        )
        pre_render_feedback = " ".join(rt_issues)
        prev_script_json = script.model_dump_json(indent=2)

    # 6. Expand chapter video with ease-out 1.00x->1.12x zoom freeze-frame roasts
    chapter_expanded = chapter_composer.expand_movie_with_freezes(
        chapter_raw,
        freeze_events,
        part_work,
        cfg,
        crop_box=crop_box,
    )

    # 7. Render 1080x810 Kiko 3.0 reactive host overlay (instant t=0.0s entrance pop + progress bar behind head!)
    host_mp4 = host_animator.render_host_booth_video(
        full_wav,
        timings,
        script.genre,
        expanded_dur,
        part_work / "host_booth.mp4",
        cfg,
        movie_path=chapter_expanded,
        booth_height=layout["booth_h"],
        freeze_events=freeze_events,
        show_progress_bar=True,
        progress_start_sec=0.0,
        progress_total_sec=expanded_dur,
    )
    host_alpha_mp4 = host_animator.host_alpha_path_for(host_mp4)

    # 8. Single-pass 63.5/36.5 full-bleed composite + smart subject-centered crop + smooth audio ducking
    final_mp4 = out_dir / "final_short.mp4"
    chapter_composer.compose_chapter_short(
        chapter_expanded,
        ch_slice,
        host_mp4,
        full_wav,
        ass_path,
        rights_rec,
        script.genre,
        final_mp4,
        part_work,
        cfg,
        top_headline=script.top_headline or part_plan.top_headline,
        expansion_meta=expansion_meta,
        source_is_assembled=True,
        chapter_words=chapter_words,
        layout=layout,
        crop_box=crop_box,
        host_alpha_mp4=host_alpha_mp4,
        subject_center_x=subject_cx,
    )

    # 9. Hard QA gate (Story-First QA Critic + sync + voice consistency + pacing + loudness)
    qa_rep = qa_gate.run_chapter_qa_gate(
        final_mp4=final_mp4,
        script=script,
        timings=timings,
        expansion_meta=expansion_meta,
        out_dir=out_dir,
        config=cfg,
        strict=True,
        mock_llm=mock_llm,
        part_number=part_plan.part_number,
        total_parts=part_plan.total_parts,
        ass_path=ass_path,
        bleeped_words=list(expansion_meta.get("bleeped_words", [])),
        ending_coverage_pct=float(ending_cov_pct) if ending_cov_pct is not None else None,
        scene_cuts=chapter_scene_cuts,
        narration_sync_audit=sync_audit,
        qa_validator_report=qv_report_dict,
    )
    # Attach verified callout badge metadata & bounds summary for viral_packager & observability
    final_callout_t = None
    if callout_start_sec is not None:
        cs_v = float(callout_start_sec)
        c_sh = sum(float(fe["freeze_dur_sec"]) for fe in freeze_events if float(fe["raw_time_sec"]) <= cs_v + 1e-4)
        final_callout_t = round(cs_v + c_sh, 2)
    qa_rep.setdefault("metrics", {})["verified_callout_badge"] = verified_badge
    qa_rep["metrics"]["callout_start_sec"] = final_callout_t
    qa_rep["metrics"]["content_bounds"] = {
        "story_start_sec": bounds.story_start_sec,
        "story_end_sec": bounds.story_end_sec,
        "credits_start_sec": bounds.credits_start_sec,
    }
    qa_rep["metrics"]["kiko_viral_hook"] = part_plan.kiko_viral_hook.hook_text
    qa_rep["metrics"]["subject_center_x"] = subject_cx
    vr_rep = expansion_meta.get("video_restoration")
    if isinstance(vr_rep, dict):
        qa_rep["metrics"]["video_restoration"] = {
            "tier": vr_rep.get("tier"),
            "tone_regime": vr_rep.get("tone_regime"),
            "degradation_score": (vr_rep.get("profile") or {}).get("degradation_score"),
            "overscan_trim_pct": vr_rep.get("overscan_trim_pct"),
            "recommended_crf": vr_rep.get("recommended_crf"),
            "reasons": (vr_rep.get("profile") or {}).get("reasons", []),
        }
        (out_dir / f"part{part_plan.part_number}_restore_report.json").write_text(
            json.dumps(vr_rep, indent=2) + "\n", encoding="utf-8"
        )
    proof_str = str(expansion_meta.get("restore_before_after_jpg") or "").strip()
    if proof_str and Path(proof_str).is_file():
        shutil.copy2(Path(proof_str), out_dir / f"part{part_plan.part_number}_restore_before_after.jpg")

    # Export per-part artifacts for multi-part series upload
    log.info(
        "Part %d/%d PASSED QA GATE: %s",
        part_plan.part_number,
        part_plan.total_parts,
        json.dumps(qa_rep.get("metrics", {})),
    )
    part_mp4 = out_dir / f"part{part_plan.part_number}_final_short.mp4"
    shutil.copy2(final_mp4, part_mp4)
    (out_dir / f"part{part_plan.part_number}_qa_report.json").write_text(
        json.dumps(qa_rep, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / f"part{part_plan.part_number}_cue_timings.json").write_text(
        json.dumps(timings, indent=2) + "\n", encoding="utf-8"
    )
    existing_silences = [
        {
            "clip_start": b.clip_start,
            "clip_end": b.clip_end,
            "duration": b.duration,
            "kiko_pose": b.kiko_pose or "shocked",
            "sfx": b.sfx or "none",
        }
        for b in (getattr(script, "beats", []) or [])
        if b.type == "silence"
    ]
    script.beats = chapter_commentator.build_structured_beats(
        script.cues,
        existing_silences,
        assembled_dur,
        min_silent_beats=int(cc_cfg.get("min_silent_reaction_beats", 3)) if (assembled_dur >= 35.0 and not mock_llm) else 0,
        max_silent_beats=int(cc_cfg.get("max_silent_reaction_beats", 4)),
    )
    (out_dir / f"part{part_plan.part_number}_beats.json").write_text(
        json.dumps(chapter_commentator.export_structured_part_script(script), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return final_mp4, script, qa_rep


@app.command(name="build-calendar")
def build_calendar_cmd(
    target_days: int = typer.Option(365, "--target-days", help="Target number of daily slots."),
    include_youtube_cc: bool = typer.Option(False, "--include-youtube-cc", help="Include yt-dlp CC-BY."),
    mock_llm: bool = typer.Option(False, "--mock-llm", help="Use deterministic scores."),
) -> None:
    """Build release_calendar_365.json and RELEASE_CALENDAR_365.md."""
    from scripts.build_365_calendar import build_calendar
    cal = build_calendar(
        target_days=target_days,
        include_youtube_cc=include_youtube_cc,
        mock_llm=mock_llm,
    )
    typer.echo(f"Generated {cal.total_slots} calendar slots in release_calendar_365.json.")


_IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
_BROADCAST_DAY_ROLLOVER_HOUR_IST = 6


def _broadcast_day_ist(ts_utc: dt.datetime) -> dt.date:
    """Return logical IST broadcast date (rolls over at 06:00 IST so late-night fixes don't block 4 PM IST)."""
    if ts_utc.tzinfo is None:
        ts_utc = ts_utc.replace(tzinfo=dt.timezone.utc)
    return (ts_utc.astimezone(_IST) - dt.timedelta(hours=_BROADCAST_DAY_ROLLOVER_HOUR_IST)).date()


def _has_explicit_follow_cta(cues: list[Any], part: int, total_parts: int) -> bool:
    """Return True if the final cues already contain an explicit spoken Follow/Subscribe CTA."""
    if not cues:
        return False
    tail_texts: list[str] = []
    for c in cues[-2:]:
        txt = c.get("text", "") if isinstance(c, dict) else getattr(c, "text", "")
        tail_texts.append(str(txt or "").lower())
    joined = " ".join(tail_texts)
    if total_parts > 1 and part < total_parts:
        has_follow = "follow" in joined or "subscribe" in joined
        has_next = (
            f"part {part + 1}" in joined
            or "next part" in joined
            or "tomorrow" in joined
            or "kikosreel" in joined
        )
        return has_follow and has_next
    return ("follow" in joined or "subscribe" in joined) and (
        "comment" in joined or "rate" in joined or "tomorrow" in joined
    )


def _published_today_ist(h: Any, *, now_utc: dt.datetime | None = None) -> list[str]:
    """Return list of slugs already published on today's IST broadcast day (06:00 IST rollover)."""
    cur_utc = now_utc or dt.datetime.now(dt.timezone.utc)
    today_broadcast = _broadcast_day_ist(cur_utc)
    hits: list[str] = []
    for rec in getattr(h, "records", []):
        for p_status in (getattr(rec, "platforms", {}) or {}).values():
            if not getattr(p_status, "published", False):
                continue
            ts_raw = getattr(p_status, "published_at", None)
            if not ts_raw:
                continue
            try:
                ts = dt.datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00"))
                if _broadcast_day_ist(ts) == today_broadcast:
                    if rec.slug not in hits:
                        hits.append(rec.slug)
                    break
            except ValueError:
                continue
    return hits


def _build_rendered_part_metadata(
    slug: str,
    part: int,
    total_parts: int,
    artifact_dir: Path,
    rights_rec: Any,
    cfg: dict[str, Any] | None = None,
    *,
    mock_llm: bool = False,
) -> tuple[dict[str, Any], viral_packager.ViralPackage, str, bool]:
    """Assemble AI-powered Viral Engine 3.0 metadata from rendered part JSONs + rights.json."""
    script_data: dict[str, Any] = {}
    for cand in (
        artifact_dir / f"part{part}_script.json",
        artifact_dir / "output" / f"part{part}_script.json",
        Path("projects") / slug / f"part{part}_script.json",
    ):
        if cand.exists():
            try:
                script_data = json.loads(cand.read_text(encoding="utf-8"))
                break
            except Exception as exc:
                log.debug("Skipping unreadable script JSON %s: %s", cand, exc)

    plan_part: dict[str, Any] = {}
    plan_genre = ""
    for cand in (
        artifact_dir / "three_act_plan.json",
        artifact_dir / "output" / "three_act_plan.json",
        Path("projects") / slug / "three_act_plan.json",
    ):
        if cand.exists():
            try:
                plan = json.loads(cand.read_text(encoding="utf-8"))
                plan_genre = str(plan.get("genre") or "").strip()
                for p in plan.get("parts", []):
                    if int(p.get("part_number", 0)) == part:
                        plan_part = p
                        break
                if plan_part:
                    break
            except Exception as exc:
                log.debug("Skipping unreadable three_act_plan %s: %s", cand, exc)

    work_title = str(getattr(rights_rec, "work_title", "") or slug.replace("_", " ").title())
    genre = str(script_data.get("genre") or plan_genre or "horror_comedy").strip()
    headline = str(
        script_data.get("top_headline")
        or plan_part.get("top_headline")
        or script_data.get("chapter_title")
        or f"{work_title} Explained"
    ).strip()
    cliff = str(
        script_data.get("cliffhanger_summary")
        or plan_part.get("cliffhanger_summary")
        or ""
    ).strip()
    cues = list(script_data.get("cues") or [])
    cues_text = "\n".join(
        f"- {c.get('text', '')}" for c in cues if isinstance(c, dict) and c.get("text")
    )
    has_follow_cta = _has_explicit_follow_cta(cues, part, total_parts)
    attribution = str(getattr(rights_rec, "attribution_text", "") or "").strip()

    pkg = viral_packager.generate_viral_package(
        work_title=work_title,
        part=part,
        total_parts=total_parts,
        headline=headline,
        cliffhanger=cliff,
        cues_text=cues_text,
        attribution_text=attribution,
        genre=genre,
        config=cfg or {},
        mock_llm=mock_llm,
    )

    meta: dict[str, Any] = {
        "title": pkg.youtube_title,
        "description": pkg.youtube_description,
        "youtube_tags": pkg.youtube_tags,
        "instagram_hook_line": pkg.instagram_hook_line,
        "instagram_caption": pkg.instagram_caption,
        "instagram_hashtags": pkg.instagram_hashtags,
        "hashtags": pkg.instagram_hashtags,
        "pinned_comment": pkg.pinned_comment,
        "mid_video_prompt": pkg.mid_video_prompt,
        "outro_spoken_cta": pkg.outro_spoken_cta,
        "source_title": work_title,
        "license": str(getattr(rights_rec, "license", "cc_by")),
        "attribution_block": attribution,
        "contains_synthetic_media": True,
    }
    return meta, pkg, genre, has_follow_cta


def _find_part_mp4(artifact_dir: Path, part: int) -> Path | None:
    """Locate ``part{part}_final_short.mp4`` (or ``final_short.mp4``) inside *artifact_dir*."""
    candidates = [
        artifact_dir / f"part{part}_final_short.mp4",
        artifact_dir / "output" / f"part{part}_final_short.mp4",
        artifact_dir / "final_short.mp4",
    ]
    for c in candidates:
        if c.is_file() and c.stat().st_size > 100_000:
            return c
    for found in sorted(artifact_dir.rglob(f"part{part}_final_short.mp4")):
        if found.is_file() and found.stat().st_size > 100_000:
            return found
    return None


def _publish_rendered_part_files(
    *,
    slug: str,
    part: int,
    total_parts: int,
    artifact_dir: Path,
    publish_target: str,
    cfg: dict[str, Any],
    wait_ist: str = "",
    mark_calendar: bool = True,
    retire_youtube_id: str = "",
    viral_enhance: bool = True,
    viral_package_path: str = "",
    mock_llm: bool = False,
    mock_tts: bool = False,
) -> dict[str, Any]:
    """Upgrade a pre-rendered series part with Viral Engine 3.0, optionally retire old YT upload, and publish."""
    from pipeline.models import ReleaseCalendar365

    mp4 = _find_part_mp4(artifact_dir, part)
    if mp4 is None:
        raise FileNotFoundError(f"Could not locate part{part}_final_short.mp4 inside {artifact_dir}")

    project_dir = Path("projects") / slug
    strict = bool(cfg.get("rights", {}).get("strict_rights_check", True))
    rights_rec = rights_guard.validate_rights(slug, project_dir, strict=strict)

    saved_pkg_path: Path | None = None
    if viral_package_path.strip():
        repo_root = Path.cwd().resolve()
        override_cand = (repo_root / viral_package_path.strip()).resolve()
        try:
            override_cand.relative_to(repo_root)
        except ValueError as exc:
            raise ValueError(f"Refusing viral_package_path outside workspace: {viral_package_path!r}") from exc
        if not override_cand.is_file() or override_cand.stat().st_size <= 20:
            raise FileNotFoundError(f"SEO override viral package not found: {viral_package_path}")
        saved_pkg_path = override_cand
        log.info("Using explicit SEO override viral package: %s", override_cand.relative_to(repo_root))

    if saved_pkg_path is None:
        saved_pkg_path = next(
            (
                c
                for c in (
                    artifact_dir / f"part{part}_viral_package.json",
                    artifact_dir / "output" / f"part{part}_viral_package.json",
                )
                if c.is_file() and c.stat().st_size > 20
            ),
            None,
        )
    if saved_pkg_path is None:
        saved_pkg_path = next(
            (p for p in sorted(artifact_dir.rglob(f"part{part}_viral_package.json")) if p.is_file()),
            None,
        )
    already_viral_enhanced = False
    if saved_pkg_path is not None:
        try:
            raw_pkg = json.loads(saved_pkg_path.read_text(encoding="utf-8"))
            for field in (
                "youtube_title",
                "youtube_description",
                "instagram_hook_line",
                "instagram_caption",
                "pinned_comment",
                "outro_spoken_cta",
            ):
                if isinstance(raw_pkg.get(field), str):
                    raw_pkg[field] = chapter_commentator.strip_release_clock_time(raw_pkg[field])
            for desc_field in ("youtube_description", "instagram_caption"):
                if isinstance(raw_pkg.get(desc_field), str):
                    raw_pkg[desc_field] = instagram_publisher.strip_license_and_source_links(raw_pkg[desc_field])
            if isinstance(raw_pkg.get("pinned_comment"), str):
                raw_pkg["pinned_comment"] = instagram_publisher.sanitize_first_comment(raw_pkg["pinned_comment"])
            viral_pkg = viral_packager.ViralPackage(**raw_pkg)
            work_title = str(getattr(rights_rec, "work_title", "") or slug.replace("_", " ").title())
            attribution = str(getattr(rights_rec, "attribution_text", "") or "").strip()
            meta = {
                "title": viral_pkg.youtube_title,
                "description": viral_pkg.youtube_description,
                "youtube_tags": viral_pkg.youtube_tags,
                "instagram_hook_line": viral_pkg.instagram_hook_line,
                "instagram_caption": viral_pkg.instagram_caption,
                "instagram_hashtags": viral_pkg.instagram_hashtags,
                "hashtags": viral_pkg.instagram_hashtags,
                "pinned_comment": viral_pkg.pinned_comment,
                "mid_video_prompt": viral_pkg.mid_video_prompt,
                "outro_spoken_cta": viral_pkg.outro_spoken_cta,
                "source_title": work_title,
                "license": str(getattr(rights_rec, "license", "cc_by")),
                "attribution_block": attribution,
                "contains_synthetic_media": True,
            }
            genre = "horror_comedy"
            has_follow_cta = True
            already_viral_enhanced = True
            log.info(
                "Reusing saved Viral Engine 3.0 package %s for %s Part %d; skipping duplicate overlay pass.",
                saved_pkg_path.name,
                slug,
                part,
            )
        except Exception as exc:
            log.warning("Could not load %s (%s); regenerating viral package.", saved_pkg_path, exc)

    if not already_viral_enhanced:
        meta, viral_pkg, genre, has_follow_cta = _build_rendered_part_metadata(
            slug, part, total_parts, artifact_dir, rights_rec, cfg, mock_llm=mock_llm
        )
    out_dir = Path(str(cfg.get("runtime", {}).get("work_dir", "/tmp/recap_work"))) / slug / f"publish_p{part}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "viral_package.json").write_text(
        viral_pkg.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )

    publish_mp4 = mp4
    if viral_enhance and not already_viral_enhanced:
        enhanced_mp4 = out_dir / f"part{part}_viral_short.mp4"
        publish_mp4 = viral_packager.enhance_reel_for_virality(
            mp4,
            enhanced_mp4,
            out_dir / "viral_work",
            part=part,
            total_parts=total_parts,
            genre=genre,
            viral_pkg=viral_pkg,
            config=cfg,
            append_spoken_outro=(not has_follow_cta),
            mock_tts=mock_tts,
        )

    retire_res: dict[str, Any] | None = None
    if retire_youtube_id.strip():
        retire_res = publisher.retire_youtube_video(retire_youtube_id.strip())

    pub_res = publisher.publish_existing_reel(
        slug=slug,
        publish_target=publish_target,
        final_mp4=publish_mp4,
        meta=meta,
        project_dir=project_dir,
        out_dir=out_dir,
        config=cfg,
        wait_ist_time=wait_ist,
    )
    if retire_res is not None:
        pub_res["retired_youtube"] = retire_res
    pub_res["viral_package"] = {
        "youtube_title": viral_pkg.youtube_title,
        "instagram_hook_line": viral_pkg.instagram_hook_line,
        "outro_spoken_cta": viral_pkg.outro_spoken_cta,
        "mid_video_prompt": viral_pkg.mid_video_prompt,
        "appended_spoken_outro": (viral_enhance and not already_viral_enhanced and not has_follow_cta),
    }

    hist_slug = f"{slug}_p{part}" if total_parts > 1 else slug
    hist_title = f"{rights_rec.work_title} (Part {part}/{total_parts})" if total_parts > 1 else rights_rec.work_title
    h = history.load()
    history.upsert_rendered(
        h,
        slug=hist_slug,
        work_title=hist_title,
        source_url=str(rights_rec.source_page_url or ""),
    )
    _record_publish_history(h, hist_slug, pub_res)
    history.save(h)

    if mark_calendar:
        cal_path = Path("release_calendar_365.json")
        if cal_path.exists():
            cal = ReleaseCalendar365(**json.loads(cal_path.read_text(encoding="utf-8")))
            changed = False
            for slot in cal.slots:
                if slot.base_slug == slug and slot.part_number == part:
                    slot.status = "published"
                    changed = True
            if changed:
                cal_path.write_text(cal.model_dump_json(indent=2) + "\n", encoding="utf-8")

    return pub_res


@app.command(name="publish-rendered-part")
def publish_rendered_part_cmd(
    slug: str = typer.Option(..., "--slug", help="Project slug (e.g. sprite_fright)."),
    part: int = typer.Option(1, "--part", help="1-indexed part number to publish."),
    total_parts: int = typer.Option(3, "--total-parts", help="Total parts in series."),
    artifact_dir: Path = typer.Option(..., "--artifact-dir", help="Directory containing downloaded series artifact."),
    publish_target: str = typer.Option("all_socials", "--publish-target", help="Delivery target."),
    wait_ist: str = typer.Option("", "--wait-ist", help="Optional IST HH:MM publish gate (e.g. 18:00)."),
    mark_calendar: bool = typer.Option(True, "--mark-calendar/--no-mark-calendar", help="Mark matching calendar slot published."),
    retire_youtube_id: str = typer.Option("", "--retire-youtube-id", help="Optional previous YouTube video ID to delete/private before republishing."),
    viral_enhance: bool = typer.Option(True, "--viral-enhance/--no-viral-enhance", help="Apply Viral Engine 3.0 spoken Kiko outro CTA, hook pill, comment badge & progress bar."),
    viral_package: str = typer.Option("", "--viral-package", help="Optional repo-relative JSON path overriding YouTube/IG SEO viral package."),
    config: Path = typer.Option(Path("config.yaml"), "--config", help="Config YAML path."),
) -> None:
    """Publish an already-rendered series part MP4 to YouTube Shorts, Instagram Reels, and Telegram."""
    cfg = _load_config(config)
    pub_res = _publish_rendered_part_files(
        slug=slug,
        part=part,
        total_parts=total_parts,
        artifact_dir=artifact_dir,
        publish_target=publish_target,
        cfg=cfg,
        wait_ist=wait_ist,
        mark_calendar=mark_calendar,
        retire_youtube_id=retire_youtube_id,
        viral_enhance=viral_enhance,
        viral_package_path=viral_package,
    )
    typer.echo(json.dumps(pub_res, indent=2))
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if summary_path:
        yt_id = (pub_res.get("youtube") or {}).get("video_id", "")
        yt_priv = (pub_res.get("youtube") or {}).get("privacy", "")
        ig_perm = (pub_res.get("instagram") or {}).get("permalink", "")
        vp = pub_res.get("viral_package") or {}
        retired = pub_res.get("retired_youtube") or {}
        lines = [
            f"## Published `{slug}` Part {part}/{total_parts} (Viral Engine 3.0)",
            "",
            f"- **YouTube ({yt_priv or 'n/a'}):** {f'https://youtube.com/shorts/{yt_id}' if yt_id else 'n/a'}",
            f"- **Instagram Reels:** {ig_perm or 'n/a'}",
            f"- **Telegram:** {(pub_res.get('telegram') or {}).get('status', 'n/a')}",
            f"- **YouTube Title:** {vp.get('youtube_title', 'n/a')}",
            f"- **IG Hook Line:** {vp.get('instagram_hook_line', 'n/a')}",
            f"- **Kiko Spoken Outro:** {vp.get('outro_spoken_cta', 'n/a')}",
        ]
        if retired:
            lines.append(
                f"- **Retired Previous YouTube (`{retired.get('video_id', '')}`):** `{retired.get('status', 'n/a')}`"
            )
        lines.append("")
        with Path(summary_path).open("a", encoding="utf-8") as fh:
            fh.write("\n".join(lines))

    # Fail loudly if both requested social platforms failed when targeting all_socials
    if publish_target in ("all_socials", "youtube_and_instagram"):
        yt_ok = (pub_res.get("youtube") or {}).get("status") == "uploaded"
        ig_ok = (pub_res.get("instagram") or {}).get("status") == "published"
        if not (yt_ok and ig_ok):
            log.error("Partial/failed dual publish: youtube_ok=%s instagram_ok=%s", yt_ok, ig_ok)
            raise typer.Exit(code=1)


@app.command(name="run-next-day")
def run_next_day(
    publish_target: str = typer.Option("all_socials", "--publish-target", help="Delivery target."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Select next slot without rendering."),
    wait_ist: str = typer.Option("", "--wait-ist", help="Optional IST HH:MM publish gate (e.g. 18:00)."),
    enforce_ist_window: bool = typer.Option(
        False,
        "--enforce-ist-window/--no-enforce-ist-window",
        help="Skip publishing if current IST time is outside the allowed window around --wait-ist (prevents overnight cron drift).",
    ),
    mode: str = typer.Option("chapter_commentary", "--mode", help="chapter_commentary | full_auto"),
    allow_multiple_today: bool = typer.Option(
        False,
        "--allow-multiple-today",
        help="Override the 1-part-per-IST-day cadence guard.",
    ),
) -> None:
    """Pick the next scheduled day from release_calendar_365.json, render (or load artifact), and publish."""
    import subprocess

    from pipeline.models import ReleaseCalendar365, RightsRecord
    from pipeline.source_health import InvalidSourceMediaError, probe_source_url, prune_broken_series_and_shift

    cal_path = Path("release_calendar_365.json")
    if not cal_path.exists():
        typer.echo("release_calendar_365.json not found.")
        raise typer.Exit(code=1)

    cal = ReleaseCalendar365(**json.loads(cal_path.read_text(encoding="utf-8")))
    h = history.load()
    is_gha = os.environ.get("GITHUB_ACTIONS") == "true"

    def _pick_next_slot(calendar_obj: ReleaseCalendar365):
        for s in sorted(calendar_obj.slots, key=lambda x: x.day_number):
            if s.status != "scheduled":
                continue
            if is_gha and s.runner_target != "github_actions":
                continue
            if s.total_parts > 1:
                part_slug = f"{s.base_slug}_p{s.part_number}"
                rec = history.is_duplicate(h, slug=part_slug) or history.is_duplicate(h, slug=s.slot_id)
            else:
                rec = history.is_duplicate(h, slug=s.base_slug, work_title=s.work_title)
            if rec is not None and history.is_published_anywhere(rec):
                s.status = "published"
                continue
            if s.license == "public_domain" and not s.pd_verified_by_human:
                s.status = "awaiting_pd_verification"
                typer.echo(f"Day {s.day_number} ({s.work_title}) awaiting PD verification: {s.source_page_url}")
                continue
            return s
        return None

    def _prune_and_save(calendar_obj: ReleaseCalendar365, bad_slug: str, reason: str) -> ReleaseCalendar365:
        raw_d = json.loads(calendar_obj.model_dump_json())
        removed = prune_broken_series_and_shift(raw_d, bad_slug)
        if removed:
            new_cal = ReleaseCalendar365(**raw_d)
            cal_path.write_text(new_cal.model_dump_json(indent=2) + "\n", encoding="utf-8")
            log.warning(
                "Removed %d permanently broken slot(s) for '%s' (%s) and shifted remaining queue up.",
                len(removed),
                bad_slug,
                reason,
            )
            typer.echo(
                f"[AUTO-PRUNE] Removed {len(removed)} broken slot(s) for '{bad_slug}' ({reason}) "
                "and shifted remaining days up in release_calendar_365.json."
            )
            return new_cal
        return calendar_obj

    max_broken_skips = 6
    for skip_attempt in range(max_broken_skips):
        chosen = _pick_next_slot(cal)
        cal_path.write_text(cal.model_dump_json(indent=2) + "\n", encoding="utf-8")
        if chosen is None:
            typer.echo("No eligible scheduled slots remaining.")
            return

        typer.echo(f"Selected Day {chosen.day_number}: {chosen.work_title} (Part {chosen.part_number}/{chosen.total_parts})")
        if dry_run:
            return

        if not allow_multiple_today and publish_target != "artifact_only":
            already_today = _published_today_ist(h)
            if already_today:
                today_str = dt.datetime.now(_IST).date().isoformat()
                typer.echo(
                    f"Already published today ({today_str} IST): {', '.join(already_today)}; "
                    "skipping to enforce strict 1-part/day cadence."
                )
                return

        if enforce_ist_window and wait_ist.strip() and publish_target != "artifact_only":
            in_window, window_reason = publisher.is_within_ist_publish_window(wait_ist.strip())
            if not in_window:
                typer.echo(
                    f"Skipping off-hours scheduled run ({window_reason}) so reels only publish around {wait_ist.strip()} IST."
                )
                return

        proj_dir = Path("projects") / chosen.base_slug
        proj_dir.mkdir(parents=True, exist_ok=True)
        if not (proj_dir / "rights.json").exists():
            rr = RightsRecord(
                work_title=chosen.work_title,
                creator=chosen.source_provider,
                year=chosen.year or 2020,
                license=chosen.license,
                license_url=chosen.license_url,
                source_page_url=chosen.source_page_url,
                commercial_use_allowed=True,
                derivatives_allowed=True,
                attribution_text=chosen.attribution_text,
                pd_verified_by_human=chosen.pd_verified_by_human,
                exclude_head_sec=chosen.exclude_head_sec,
                verified_by="calendar_365",
                verified_on=dt.date.today().isoformat(),
            )
            (proj_dir / "rights.json").write_text(rr.model_dump_json(indent=2) + "\n", encoding="utf-8")

        cfg = _load_config(Path("config.yaml"))

        # Fast path: reuse pre-rendered QA-passed artifact if attached to this calendar slot
        if chosen.artifact_run_id and chosen.artifact_name and shutil.which("gh"):
            dl_dir = Path("/tmp/recap_work") / chosen.base_slug / f"artifact_{chosen.artifact_run_id}"
            dl_dir.mkdir(parents=True, exist_ok=True)
            dl = subprocess.run(
                [
                    "gh",
                    "run",
                    "download",
                    str(chosen.artifact_run_id),
                    "-n",
                    str(chosen.artifact_name),
                    "-D",
                    str(dl_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if dl.returncode == 0 and _find_part_mp4(dl_dir, chosen.part_number) is not None:
                typer.echo(
                    f"Using pre-rendered artifact '{chosen.artifact_name}' (run {chosen.artifact_run_id}) "
                    f"for {chosen.work_title} Part {chosen.part_number}/{chosen.total_parts}."
                )
                pub_res = _publish_rendered_part_files(
                    slug=chosen.base_slug,
                    part=chosen.part_number,
                    total_parts=chosen.total_parts,
                    artifact_dir=dl_dir,
                    publish_target=publish_target,
                    cfg=cfg,
                    wait_ist=wait_ist,
                    mark_calendar=False,
                )
                typer.echo(json.dumps(pub_res, indent=2))
                if publish_target in ("all_socials", "youtube_and_instagram"):
                    yt_ok = (pub_res.get("youtube") or {}).get("status") == "uploaded"
                    ig_ok = (pub_res.get("instagram") or {}).get("status") == "published"
                    if not (yt_ok or ig_ok):
                        log.error("Both YouTube and Instagram failed for %s Part %d; leaving slot scheduled for retry.", chosen.base_slug, chosen.part_number)
                        raise typer.Exit(code=1)
                chosen.status = "published" if publish_target != "artifact_only" else "rendered"
                cal_path.write_text(cal.model_dump_json(indent=2) + "\n", encoding="utf-8")
                return
            log.warning(
                "Pre-rendered artifact %s (run %s) unavailable; falling back to live render.",
                chosen.artifact_name,
                chosen.artifact_run_id,
            )

        # Pre-flight URL health check: immediately prune dead/HTML/404/410 links and move to next video!
        url_ok, is_perm, detail = probe_source_url(chosen.video_url)
        if not url_ok:
            if is_perm and skip_attempt + 1 < max_broken_skips:
                cal = _prune_and_save(cal, chosen.base_slug, detail)
                continue
            if is_perm:
                cal = _prune_and_save(cal, chosen.base_slug, detail)
                raise InvalidSourceMediaError(
                    f"Aborted after skipping {max_broken_skips} permanently broken source URLs (last: {chosen.base_slug}: {detail}).",
                    url=chosen.video_url,
                    permanent=True,
                )
            log.warning(
                "Transient probe issue for '%s' (%s); keeping slot scheduled and proceeding with download retry.",
                chosen.base_slug,
                detail,
            )

        prev_wait_env = os.environ.get("PUBLISH_AT_IST")
        try:
            if wait_ist.strip():
                os.environ["PUBLISH_AT_IST"] = wait_ist.strip()
            run(
                config=Path("config.yaml"),
                slug=chosen.base_slug,
                video_source=chosen.video_url,
                srt_source=chosen.srt_url,
                mode=mode,
                style="commentary",
                publish_target=publish_target,
                mock_llm=False,
                mock_tts=False,
                mock_vision=False,
                force=True,
                split_part=0 if chosen.total_parts == 1 else chosen.part_number,
                total_parts=chosen.total_parts,
                max_duration=175,
                allow_reproduce=True,
            )
        except InvalidSourceMediaError as exc:
            if exc.permanent and skip_attempt + 1 < max_broken_skips:
                cal = _prune_and_save(cal, chosen.base_slug, str(exc))
                continue
            if exc.permanent:
                _prune_and_save(cal, chosen.base_slug, str(exc))
            raise
        finally:
            if prev_wait_env is None:
                os.environ.pop("PUBLISH_AT_IST", None)
            else:
                os.environ["PUBLISH_AT_IST"] = prev_wait_env

        chosen.status = "published" if publish_target != "artifact_only" else "rendered"
        cal_path.write_text(cal.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return


@app.command(name="instagram-token-check")
def instagram_token_check(
    config: Path = typer.Option(Path("config.yaml"), "--config", help="Config YAML path."),
    force_refresh: bool = typer.Option(
        False, "--force-refresh/--no-force-refresh", help="Force refresh 60-day token even if not near expiry."
    ),
    persist_github: bool = typer.Option(
        True, "--persist-github/--no-persist-github", help="Auto-update IG_ACCESS_TOKEN repo secret via GH_SECRETS_PAT."
    ),
    notify_telegram: bool = typer.Option(
        True, "--notify-telegram/--no-notify-telegram", help="Send Telegram alert on token refresh or failure."
    ),
) -> None:
    """Verify Instagram Graph API token health and auto-revive before expiry."""
    cfg = _load_config(config)
    _, status = instagram_publisher.inspect_and_refresh_token(
        cfg,
        force_refresh=force_refresh,
        auto_persist=persist_github,
        notify_telegram=notify_telegram,
    )
    # Safe status JSON (never contains tokens or app secrets)
    typer.echo(json.dumps(status, indent=2))
    if status.get("status") not in ("healthy",):
        raise typer.Exit(code=1)


@app.command(name="publish-instagram")
def publish_instagram_cmd(
    video: Path = typer.Option(..., "--video", help="Path to rendered 9:16 MP4 Reel."),
    title: str = typer.Option(..., "--title", help="Reel headline/hook title."),
    description: str = typer.Option("", "--description", help="Optional caption description/attribution."),
    hashtags: str = typer.Option("", "--hashtags", help="Space-separated hashtags (e.g. '#MovieRecap #Reels')."),
    slug: str = typer.Option("", "--slug", help="Optional project slug to mark published in history."),
    config: Path = typer.Option(Path("config.yaml"), "--config", help="Config YAML path."),
) -> None:
    """Directly publish an existing rendered 9:16 MP4 to Instagram Reels via Meta Resumable Upload."""
    cfg = _load_config(config)
    meta = {
        "title": title,
        "description": description,
        "hashtags": [t for t in hashtags.split() if t.strip()],
    }
    res = instagram_publisher.publish_instagram_reel(video, meta, cfg)
    typer.echo(json.dumps(res, indent=2))
    if res.get("status") != "published":
        raise typer.Exit(code=1)
    if slug.strip():
        h = history.load()
        history.mark_published(
            h,
            slug=slug.strip(),
            platform="instagram",
            url=str(res.get("permalink") or res.get("media_id") or ""),
        )
        history.save(h)


if __name__ == "__main__":
    app()
