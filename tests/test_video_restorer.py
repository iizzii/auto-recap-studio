"""Pure-stdlib unit tests for pipeline.video_restorer and quality-aware IA file selection."""

from __future__ import annotations

import re
import unittest

from pipeline.source_health import pick_best_archive_video_file
from pipeline.video_restorer import (
    VideoQualityProfile,
    build_restoration_plan,
    classify_profile,
    compute_overscan_crop_filter,
    parse_sar_ratio,
)


def _assert_valid_curves(chain: str) -> None:
    m = re.search(r"curves=master='([^']+)'", chain)
    assert m, f"Missing curves filter in: {chain}"
    xs: list[float] = []
    for tok in m.group(1).split():
        x_s, y_s = tok.split("/")
        x, y = float(x_s), float(y_s)
        assert 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0, f"Out-of-range curve point: {tok}"
        xs.append(x)
    assert xs == sorted(xs) and len(set(xs)) == len(xs), f"Curve x values not strictly ascending: {xs}"


def _assert_valid_colorlevels(chain: str) -> None:
    m = re.search(r"colorlevels=([^,]+)", chain)
    if not m:
        return
    kv = dict(part.split("=", 1) for part in m.group(1).split(":"))
    for ch in ("r", "g", "b"):
        lo = float(kv[f"{ch}imin"])
        hi = float(kv[f"{ch}imax"])
        assert 0.0 <= lo < hi - 0.15 <= 1.0, f"Invalid colorlevels for {ch}: {lo}..{hi}"


class VideoRestorerTests(unittest.TestCase):
    def test_modern_crisp_hd_is_passthrough(self) -> None:
        prof = classify_profile(
            VideoQualityProfile(
                width=1920,
                height=1080,
                codec_name="h264",
                work_year=2023,
                frames_sampled=12,
                luma_p02=8.0,
                luma_p10=38.0,
                luma_p50=126.0,
                luma_p98=246.0,
                luma_std=62.0,
                dynamic_range=238.0,
                sat_mean=0.42,
                sat_p75=0.58,
                sat_p90=0.72,
                color_cast_strength=0.02,
                noise_sigma=1.2,
                blockiness_ratio=1.01,
                sharpness_laplacian=340.0,
            )
        )
        self.assertEqual(prof.tier, "none")
        plan = build_restoration_plan(prof)
        self.assertFalse(plan.active)
        self.assertEqual(plan.pre_stage_clean, "")
        self.assertEqual(plan.stage_grade_chain, "")
        self.assertEqual(plan.audio_restore_chain, "")
        self.assertIsNone(plan.recommended_crf)

    def test_popeye_1954_dark_crushed_print_triggers_vintage_remaster(self) -> None:
        prof = classify_profile(
            VideoQualityProfile(
                width=720,
                height=480,
                sar_ratio=8.0 / 9.0,
                codec_name="mpeg4",
                work_year=1954,
                frames_sampled=12,
                luma_p02=6.0,
                luma_p10=22.0,
                luma_p50=92.0,
                luma_p98=210.0,
                luma_std=54.0,
                dynamic_range=204.0,
                neutral_r_hi=202.0,
                neutral_g_hi=194.0,
                neutral_b_hi=214.0,
                neutral_hi_samples=8,
                color_cast_strength=0.055,
                green_deficit=0.09,
                sat_mean=0.25,
                sat_p75=0.39,
                sat_p90=0.56,
                noise_sigma=4.2,
                blockiness_ratio=1.22,
                sharpness_laplacian=110.0,
                overscan_trim_pct=2.2,
                is_cartoon_like=True,
            )
        )
        self.assertEqual(prof.tier, "vintage_remaster")
        self.assertEqual(prof.tone_regime, "dark_crushed")
        plan = build_restoration_plan(prof)
        self.assertTrue(plan.active)
        self.assertEqual(plan.recommended_crf, 18)
        self.assertAlmostEqual(plan.dar_aspect or 0.0, 4.0 / 3.0, places=3)
        # FFmpeg 8.0 removed libpostproc `pp`; ensure we only use built-in filters.
        self.assertNotIn("pp=", plan.pre_stage_clean)
        self.assertIn("deblock=filter=strong", plan.pre_stage_clean)
        self.assertIn("deflicker=mode=median", plan.pre_stage_clean)
        self.assertIn("atadenoise=", plan.pre_stage_clean)
        self.assertIn("hqdn3d=", plan.pre_stage_clean)
        self.assertIn("deband=", plan.pre_stage_clean)
        self.assertIn("lanczos+accurate_rnd+full_chroma_int+full_chroma_inp", plan.scale_flags)
        # Never crush black point on already dark/crushed prints!
        self.assertIn("rimin=0.000:gimin=0.000:bimin=0.000", plan.stage_grade_chain)
        self.assertIn("vibrance=intensity=0.34", plan.stage_grade_chain)
        self.assertIn("gamma_g=", plan.stage_grade_chain)
        self.assertIn("cas=strength=0.64", plan.stage_grade_chain)
        self.assertIn("afftdn=nf=-32", plan.audio_restore_chain)
        _assert_valid_curves(plan.stage_grade_chain)
        _assert_valid_colorlevels(plan.stage_grade_chain)

    def test_milky_washed_out_vhs_pulls_black_point_up(self) -> None:
        prof = classify_profile(
            VideoQualityProfile(
                width=640,
                height=480,
                work_year=None,
                frames_sampled=10,
                luma_p02=32.0,
                luma_p10=54.0,
                luma_p50=118.0,
                luma_p98=208.0,
                luma_std=40.0,
                dynamic_range=176.0,
                noise_sigma=3.5,
                blockiness_ratio=1.18,
            )
        )
        self.assertEqual(prof.tier, "vintage_remaster")
        self.assertEqual(prof.tone_regime, "milky_flat")
        plan = build_restoration_plan(prof)
        self.assertNotIn("rimin=0.000", plan.stage_grade_chain)
        _assert_valid_curves(plan.stage_grade_chain)
        _assert_valid_colorlevels(plan.stage_grade_chain)

    def test_grayscale_1922_film_disables_vibrance_and_zeroes_saturation(self) -> None:
        prof = classify_profile(
            VideoQualityProfile(
                width=640,
                height=480,
                work_year=1922,
                frames_sampled=8,
                luma_p02=22.0,
                luma_p50=115.0,
                luma_p98=220.0,
                is_grayscale=True,
                sat_p90=0.08,
            )
        )
        plan = build_restoration_plan(prof)
        self.assertNotIn("vibrance=", plan.stage_grade_chain)
        self.assertIn("saturation=0.00", plan.stage_grade_chain)
        self.assertIn("saturation=0.00", plan.amb_grade_chain)
        _assert_valid_curves(plan.stage_grade_chain)
        _assert_valid_colorlevels(plan.stage_grade_chain)

    def test_mild_tier_for_slightly_soft_720p(self) -> None:
        prof = classify_profile(
            VideoQualityProfile(
                width=1280,
                height=720,
                codec_name="h264",
                work_year=2006,
                frames_sampled=10,
                luma_p02=10.0,
                luma_p10=38.0,
                luma_p50=120.0,
                luma_p98=218.0,
                luma_std=52.0,
                dynamic_range=208.0,
                noise_sigma=3.1,
                sharpness_laplacian=80.0,
            )
        )
        self.assertEqual(prof.tier, "mild")
        plan = build_restoration_plan(prof)
        self.assertTrue(plan.active)
        self.assertEqual(plan.audio_restore_chain, "")
        self.assertIsNone(plan.recommended_crf)
        self.assertIn("cas=strength=0.36", plan.stage_grade_chain)
        _assert_valid_curves(plan.stage_grade_chain)

    def test_helpers_overscan_and_sar(self) -> None:
        flt, nw, nh = compute_overscan_crop_filter(720, 480, 2.5)
        self.assertEqual(flt, "crop=684:456:18:12")
        self.assertEqual((nw, nh), (684, 456))
        self.assertEqual(parse_sar_ratio("1:1"), 1.0)
        self.assertAlmostEqual(parse_sar_ratio("8:9"), 8.0 / 9.0, places=5)
        self.assertEqual(parse_sar_ratio("0:1"), 1.0)

    def test_pick_best_archive_video_file_prefers_full_res_avi_over_512kb_mp4(self) -> None:
        files = [
            {
                "name": "Popeye_Gopher_Spinach_512kb.mp4",
                "format": "512Kb MPEG4",
                "size": str(int(26.85 * 1024 * 1024)),
                "width": "360",
                "height": "240",
                "source": "derivative",
            },
            {
                "name": "Popeye_Gopher_Spinach.avi",
                "format": "DivX",
                "size": str(int(107.09 * 1024 * 1024)),
                "width": "720",
                "height": "480",
                "source": "original",
            },
            {
                "name": "Popeye_Gopher_Spinach.ogv",
                "format": "Ogg Video",
                "size": str(int(26.11 * 1024 * 1024)),
                "width": "464",
                "height": "304",
                "source": "derivative",
            },
        ]
        self.assertEqual(pick_best_archive_video_file(files), "Popeye_Gopher_Spinach.avi")

    def test_mode_off_disables_restoration(self) -> None:
        prof = classify_profile(
            VideoQualityProfile(width=360, height=240, work_year=1935, frames_sampled=8),
            config={"restoration": {"enabled": True, "mode": "off"}},
        )
        self.assertEqual(prof.tier, "none")


if __name__ == "__main__":
    unittest.main()
