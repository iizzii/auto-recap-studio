"""Adaptive video quality analyzer and HD/Technicolor restoration engine (FFmpeg 8.x safe).

Designed to run 100% on CPU inside GitHub Actions with zero external GPU/model downloads:
1. ``analyze_video_quality`` inspects stream metadata (resolution, SAR, codec, bitrate, year)
   plus pixel-level telemetry sampled from active non-black frames (dynamic range, shadow crush,
   milky blacks, dim highlights, neutral-highlight white-balance cast, grayscale/sepia detection,
   saturation, green-channel Eastmancolor fade, Immerkaer Laplacian noise sigma, 8x8 DCT
   macroblock ratio, edge sharpness, thin analog overscan borders, and cel-cartoon flatness).
2. ``build_restoration_plan`` classifies the source into ``"none"`` (modern crisp HD pass-through),
   ``"mild"`` (gentle polish for slightly soft/flat sources), or ``"vintage_remaster"`` (full
   multi-stage native-res deblock + deflicker + temporal/spatial denoise + deband + Lanczos
   full-chroma upscale + adaptive RGB Technicolor colorlevels/curves/vibrance + halo-free CAS &
   dual-scale luma sharpening + optical-soundtrack audio cleanup).
3. ``render_before_after_sheet`` exports a labeled side-by-side comparison JPEG so every remaster
   can be visually inspected in workflow artifacts.
"""

from __future__ import annotations

import logging
import math
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

_LEGACY_CODECS: frozenset[str] = frozenset(
    {
        "mpeg1video",
        "mpeg2video",
        "mpeg4",
        "msmpeg4",
        "msmpeg4v1",
        "msmpeg4v2",
        "msmpeg4v3",
        "h263",
        "h263p",
        "flv1",
        "theora",
        "vp6",
        "vp6f",
        "wmv1",
        "wmv2",
        "wmv3",
        "rv10",
        "rv20",
        "rv30",
        "rv40",
        "cinepak",
        "svq1",
        "svq3",
        "mjpeg",
        "dvvideo",
    }
)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def parse_sar_ratio(sar_str: str | None) -> float:
    """Parse an ffprobe ``sample_aspect_ratio`` like ``'8:9'`` into a positive float (default 1.0)."""
    raw = str(sar_str or "").strip()
    if not raw or raw in {"0:1", "0:0", "N/A", "1:1"}:
        return 1.0
    if ":" in raw:
        parts = raw.split(":", 1)
        try:
            num = float(parts[0])
            den = float(parts[1])
            if num > 0 and den > 0:
                ratio = num / den
                if 0.5 <= ratio <= 2.5:
                    return ratio
        except ValueError:
            return 1.0
    return 1.0


@dataclass
class VideoQualityProfile:
    """Quantitative quality & vintage-degradation profile for a video source."""

    width: int = 1920
    height: int = 1080
    sar_ratio: float = 1.0
    codec_name: str = ""
    bitrate_kbps: float = 0.0
    duration_sec: float = 0.0
    work_year: int | None = None
    frames_sampled: int = 0

    # Luma / dynamic range telemetry (0..255 scale)
    luma_p02: float = 10.0
    luma_p10: float = 32.0
    luma_p50: float = 122.0
    luma_p90: float = 218.0
    luma_p98: float = 244.0
    luma_std: float = 58.0
    dynamic_range: float = 234.0

    # Color / white-balance telemetry (0..255 scale for channel stats, 0..1 for saturation)
    r_p95: float = 240.0
    g_p95: float = 240.0
    b_p95: float = 240.0
    neutral_r_hi: float = 240.0
    neutral_g_hi: float = 240.0
    neutral_b_hi: float = 240.0
    neutral_hi_samples: int = 0
    r_mean: float = 120.0
    g_mean: float = 120.0
    b_mean: float = 120.0
    sat_mean: float = 0.35
    sat_p75: float = 0.52
    sat_p90: float = 0.68
    is_grayscale: bool = False
    color_cast_strength: float = 0.0
    green_deficit: float = 0.0

    # Artifact & detail telemetry
    noise_sigma: float = 1.5
    blockiness_ratio: float = 1.0
    sharpness_laplacian: float = 260.0
    overscan_trim_pct: float = 0.0
    is_cartoon_like: bool = False
    is_legacy_codec: bool = False

    # Derived classification
    degradation_score: float = 0.0
    tier: str = "none"  # "none" | "mild" | "vintage_remaster"
    tone_regime: str = "balanced"  # "dark_crushed" | "milky_flat" | "balanced"
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RestorationPlan:
    """Resolved FFmpeg filter chains produced from a :class:`VideoQualityProfile`."""

    tier: str = "none"
    tone_regime: str = "balanced"
    overscan_trim_pct: float = 0.0
    pre_stage_clean: str = ""
    scale_flags: str = ""
    stage_grade_chain: str = ""
    amb_grade_chain: str = ""
    audio_restore_chain: str = ""
    recommended_crf: int | None = None
    dar_aspect: float | None = None
    profile: VideoQualityProfile = field(default_factory=VideoQualityProfile)

    @property
    def active(self) -> bool:
        return self.tier != "none"

    def to_report_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "tone_regime": self.tone_regime,
            "active": self.active,
            "overscan_trim_pct": round(self.overscan_trim_pct, 2),
            "recommended_crf": self.recommended_crf,
            "dar_aspect": round(self.dar_aspect, 4) if self.dar_aspect else None,
            "pre_stage_clean": self.pre_stage_clean,
            "scale_flags": self.scale_flags,
            "stage_grade_chain": self.stage_grade_chain,
            "amb_grade_chain": self.amb_grade_chain,
            "audio_restore_chain": self.audio_restore_chain,
            "profile": self.profile.to_dict(),
        }


def _estimate_overscan_pct(gray: Any, max_pct: float = 4.5, dark_thresh: float = 26.0) -> float:
    """Estimate thin ragged analog black border percentage (0..max_pct) on a single grayscale frame."""
    h, w = gray.shape[:2]
    if h < 120 or w < 120:
        return 0.0
    max_y = max(2, int(round(h * max_pct / 100.0)))
    max_x = max(2, int(round(w * max_pct / 100.0)))

    def _scan_lines(means: list[float]) -> int:
        count = 0
        for m in means:
            if m < dark_thresh:
                count += 1
            else:
                break
        return count

    top = _scan_lines([float(gray[r, :].mean()) for r in range(max_y)])
    bot = _scan_lines([float(gray[h - 1 - r, :].mean()) for r in range(max_y)])
    left = _scan_lines([float(gray[:, c].mean()) for c in range(max_x)])
    right = _scan_lines([float(gray[:, w - 1 - c].mean()) for c in range(max_x)])

    pcts = [
        (top / float(h)) * 100.0,
        (bot / float(h)) * 100.0,
        (left / float(w)) * 100.0,
        (right / float(w)) * 100.0,
    ]
    mx = max(pcts)
    if mx < 0.45:
        return 0.0
    # Add a small 0.35% safety margin so jagged VHS/film-gate edges never peek back in.
    return round(_clamp(mx + 0.35, 0.0, max_pct), 2)


def _estimate_blockiness_ratio(gray_f32: Any) -> float:
    """Compare mean absolute pixel gradient on 8x8 DCT boundaries vs interior pixels."""
    import numpy as np

    h, w = gray_f32.shape[:2]
    if h < 64 or w < 64:
        return 1.0
    dx = np.abs(np.diff(gray_f32, axis=1))
    dy = np.abs(np.diff(gray_f32, axis=0))

    bx_mask = (np.arange(dx.shape[1]) % 8) == 7
    by_mask = (np.arange(dy.shape[0]) % 8) == 7
    in_x = float(dx[:, ~bx_mask].mean()) if np.any(~bx_mask) else 0.0
    in_y = float(dy[~by_mask, :].mean()) if np.any(~by_mask) else 0.0
    out_x = float(dx[:, bx_mask].mean()) if np.any(bx_mask) else in_x
    out_y = float(dy[by_mask, :].mean()) if np.any(by_mask) else in_y

    denom = in_x + in_y
    if denom < 0.5:
        return 1.0
    return float((out_x + out_y) / denom)


def _estimate_noise_sigma(gray_f32: Any) -> float:
    """Immerkaer (1996) fast 3x3 noise sigma estimator immune to strong cartoon edges."""
    import cv2
    import numpy as np

    kernel = np.array([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]], dtype=np.float32)
    resp = np.abs(cv2.filter2D(gray_f32, cv2.CV_32F, kernel))
    # Median suppresses high-contrast cartoon ink edges, isolating flat-region grain/noise.
    mad = float(np.median(resp))
    return float(mad * math.sqrt(math.pi / 2.0) / 6.0 * 1.4826)


def classify_profile(
    profile: VideoQualityProfile,
    config: dict[str, Any] | None = None,
) -> VideoQualityProfile:
    """Populate ``degradation_score``, ``tier``, ``tone_regime``, and ``reasons`` on *profile*."""
    rest_cfg = (config or {}).get("restoration", {}) or {}
    enabled = bool(rest_cfg.get("enabled", True))
    mode = str(rest_cfg.get("mode", "auto") or "auto").strip().lower()
    vintage_cutoff = int(rest_cfg.get("vintage_year_cutoff", 1995))
    sd_max_h = int(rest_cfg.get("sd_max_height", 576))

    reasons: list[str] = []
    score = 0.0

    codec_l = str(profile.codec_name or "").strip().lower()
    profile.is_legacy_codec = codec_l in _LEGACY_CODECS

    is_vintage_year = profile.work_year is not None and int(profile.work_year) <= vintage_cutoff
    if is_vintage_year:
        score += 3.2
        reasons.append(f"vintage_year={profile.work_year}<={vintage_cutoff}")

    is_sd = profile.height > 0 and profile.height <= sd_max_h
    if is_sd:
        score += 2.6
        reasons.append(f"sd_resolution={profile.width}x{profile.height}")
    elif profile.height > 0 and profile.height <= 720 and profile.is_legacy_codec:
        score += 2.2
        reasons.append(f"legacy_720p={codec_l}")

    if profile.is_legacy_codec:
        score += 1.2
        reasons.append(f"legacy_codec={codec_l}")

    if profile.frames_sampled > 0:
        if profile.luma_p98 < 226.0:
            pts = 1.4 if profile.luma_p98 < 214.0 else 0.8
            score += pts
            reasons.append(f"dim_highlights(p98={profile.luma_p98:.0f})")
        if profile.luma_p02 > 18.0:
            pts = 1.4 if profile.luma_p02 > 28.0 else 0.8
            score += pts
            reasons.append(f"milky_blacks(p02={profile.luma_p02:.0f})")
        if profile.luma_p10 < 34.0 and profile.luma_p50 < 108.0:
            score += 0.9
            reasons.append(f"crushed_dark_mids(p10={profile.luma_p10:.0f},p50={profile.luma_p50:.0f})")
        if profile.dynamic_range < 185.0 or profile.luma_std < 46.0:
            score += 1.0
            reasons.append(f"low_contrast(dr={profile.dynamic_range:.0f},std={profile.luma_std:.0f})")
        if not profile.is_grayscale and profile.color_cast_strength >= 0.06:
            pts = 1.1 if profile.color_cast_strength >= 0.11 else 0.6
            score += pts
            reasons.append(f"color_cast({profile.color_cast_strength:.2f})")
        if not profile.is_grayscale and profile.sat_mean < 0.28 and profile.sat_p75 < 0.42:
            score += 0.7
            reasons.append(f"faded_saturation(mean={profile.sat_mean:.2f})")
        if profile.noise_sigma >= 2.8:
            pts = 1.4 if profile.noise_sigma >= 5.0 else 0.8
            score += pts
            reasons.append(f"film_noise(sigma={profile.noise_sigma:.1f})")
        if profile.blockiness_ratio >= 1.14:
            pts = 1.3 if profile.blockiness_ratio >= 1.25 else 0.7
            score += pts
            reasons.append(f"dct_blockiness({profile.blockiness_ratio:.2f})")
        if profile.sharpness_laplacian < 95.0 and profile.height <= 900:
            score += 0.6
            reasons.append(f"soft_detail(lap={profile.sharpness_laplacian:.0f})")
        if profile.overscan_trim_pct >= 0.8:
            score += 0.5
            reasons.append(f"analog_overscan({profile.overscan_trim_pct:.1f}%)")

    # Classify tone regime so curves lift crushed prints instead of crushing them darker.
    if profile.luma_p02 > 16.5 or (profile.luma_std < 46.0 and profile.luma_p50 >= 95.0):
        tone_regime = "milky_flat"
    elif profile.luma_p10 < 36.0 and profile.luma_p50 < 112.0:
        tone_regime = "dark_crushed"
    else:
        tone_regime = "balanced"

    profile.degradation_score = round(score, 2)
    profile.tone_regime = tone_regime
    profile.reasons = reasons

    if not enabled or mode in {"off", "none", "disabled"}:
        profile.tier = "none"
    elif mode == "vintage_remaster":
        profile.tier = "vintage_remaster"
    elif mode == "mild":
        profile.tier = "mild"
    else:
        if is_vintage_year or is_sd or (profile.is_legacy_codec and profile.height <= 720) or score >= 3.0:
            profile.tier = "vintage_remaster"
        elif score >= 1.6:
            profile.tier = "mild"
        else:
            profile.tier = "none"

    return profile


def analyze_video_quality(
    source_path: Path,
    *,
    work_year: int | None = None,
    config: dict[str, Any] | None = None,
    sample_count: int = 12,
    probe_info: dict[str, Any] | None = None,
) -> VideoQualityProfile:
    """Inspect stream metadata and sampled active frames to build a :class:`VideoQualityProfile`.

    Never raises on missing/mock files: falls back cleanly to metadata-only classification so
    unit tests and synthetic CI fixtures keep working without touching disk.
    """
    profile = VideoQualityProfile(work_year=work_year)

    info = probe_info
    if info is None:
        try:
            from pipeline import ffutil

            info = ffutil.probe(source_path)
        except Exception as exc:
            log.debug("video_restorer: ffprobe skipped for %s (%s)", source_path, exc)
            info = None

    if isinstance(info, dict):
        v_stream = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
        if v_stream:
            profile.width = int(v_stream.get("width") or profile.width)
            profile.height = int(v_stream.get("height") or profile.height)
            profile.sar_ratio = parse_sar_ratio(v_stream.get("sample_aspect_ratio"))
            profile.codec_name = str(v_stream.get("codec_name") or "").lower()
            raw_dur = v_stream.get("duration") or info.get("format", {}).get("duration") or 0.0
            try:
                profile.duration_sec = float(raw_dur)
            except (TypeError, ValueError):
                profile.duration_sec = 0.0
            raw_br = v_stream.get("bit_rate") or info.get("format", {}).get("bit_rate") or 0.0
            try:
                profile.bitrate_kbps = round(float(raw_br) / 1000.0, 1)
            except (TypeError, ValueError):
                profile.bitrate_kbps = 0.0

    # Sample active frames when the file actually exists on disk.
    try:
        file_exists = bool(source_path and Path(source_path).is_file() and Path(source_path).stat().st_size > 1024)
    except OSError:
        file_exists = False

    if file_exists:
        try:
            import cv2
            import numpy as np

            cap = cv2.VideoCapture(str(source_path))
            try:
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
                n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                dur = profile.duration_sec
                if dur <= 0.5 and fps > 0 and n_frames > 0:
                    dur = n_frames / fps
                    profile.duration_sec = dur

                if dur > 0.4:
                    p02s: list[float] = []
                    p10s: list[float] = []
                    p50s: list[float] = []
                    p90s: list[float] = []
                    p98s: list[float] = []
                    stds: list[float] = []
                    r95s: list[float] = []
                    g95s: list[float] = []
                    b95s: list[float] = []
                    rms: list[float] = []
                    gms: list[float] = []
                    bms: list[float] = []
                    sat_ms: list[float] = []
                    sat_75s: list[float] = []
                    sat_90s: list[float] = []
                    chromas: list[float] = []
                    noises: list[float] = []
                    blocks: list[float] = []
                    sharps: list[float] = []
                    overscans: list[float] = []
                    flat_ratios: list[float] = []
                    ink_ratios: list[float] = []
                    hi_r_vals: list[float] = []
                    hi_g_vals: list[float] = []
                    hi_b_vals: list[float] = []

                    n_samples = max(4, int(sample_count))
                    for i in range(n_samples):
                        frac = 0.08 + 0.84 * (i / max(1, n_samples - 1))
                        ts = max(0.1, min(dur - 0.1, dur * frac))
                        cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
                        ok, bgr = cap.read()
                        if not ok or bgr is None or bgr.size == 0:
                            continue

                        gray_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                        if float(np.median(gray_full)) < 16.0 and float(np.percentile(gray_full, 95)) < 45.0:
                            # Skip pure black fade/title frames.
                            continue

                        overscans.append(_estimate_overscan_pct(gray_full))

                        # Trim 4% border before color/luma/noise stats so black edges never skew telemetry.
                        fh, fw = bgr.shape[:2]
                        my = max(1, int(fh * 0.04))
                        mx = max(1, int(fw * 0.04))
                        inner_bgr = bgr[my : fh - my, mx : fw - mx]
                        if inner_bgr.shape[0] < 32 or inner_bgr.shape[1] < 32:
                            inner_bgr = bgr

                        inner_gray_u8 = cv2.cvtColor(inner_bgr, cv2.COLOR_BGR2GRAY)
                        inner_gray_f = inner_gray_u8.astype(np.float32)

                        noises.append(_estimate_noise_sigma(inner_gray_f))
                        blocks.append(_estimate_blockiness_ratio(inner_gray_f))
                        sharps.append(float(cv2.Laplacian(inner_gray_f, cv2.CV_32F).var()))

                        # Downsample inner frame for fast RGB/HSV histogram stats.
                        sw = min(320, inner_bgr.shape[1])
                        sh = max(32, int(round(inner_bgr.shape[0] * (sw / max(1, inner_bgr.shape[1])))))
                        small_bgr = cv2.resize(inner_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
                        rgb = small_bgr[:, :, ::-1].astype(np.float32)
                        r_ch, g_ch, b_ch = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
                        y = 0.299 * r_ch + 0.587 * g_ch + 0.114 * b_ch

                        q02, q10, q50, q90, q98 = np.percentile(y, [2, 10, 50, 90, 98])
                        p02s.append(float(q02))
                        p10s.append(float(q10))
                        p50s.append(float(q50))
                        p90s.append(float(q90))
                        p98s.append(float(q98))
                        stds.append(float(y.std()))

                        r95s.append(float(np.percentile(r_ch, 95)))
                        g95s.append(float(np.percentile(g_ch, 95)))
                        b95s.append(float(np.percentile(b_ch, 95)))
                        rms.append(float(r_ch.mean()))
                        gms.append(float(g_ch.mean()))
                        bms.append(float(b_ch.mean()))

                        cmax = np.maximum(np.maximum(r_ch, g_ch), b_ch)
                        cmin = np.minimum(np.minimum(r_ch, g_ch), b_ch)
                        chroma = cmax - cmin
                        sat = np.where(cmax > 12.0, chroma / np.maximum(cmax, 1.0), 0.0)
                        chromas.append(float(chroma.mean()))
                        sat_ms.append(float(sat.mean()))
                        sat_75s.append(float(np.percentile(sat, 75)))
                        sat_90s.append(float(np.percentile(sat, 90)))

                        # Near-neutral bright highlights (clouds, white shirts, fences, paper) for
                        # scene-color-immune white-balance estimation.
                        y_hi_cut = max(140.0, float(np.percentile(y, 82)))
                        hi_mask = (y >= y_hi_cut) & (sat <= 0.28) & (y <= 250.0)
                        if int(hi_mask.sum()) >= 30:
                            hi_r_vals.append(float(np.percentile(r_ch[hi_mask], 75)))
                            hi_g_vals.append(float(np.percentile(g_ch[hi_mask], 75)))
                            hi_b_vals.append(float(np.percentile(b_ch[hi_mask], 75)))

                        # Cel-cartoon indicator: lots of flat low-gradient areas + dark ink pixels.
                        gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
                        gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
                        gmag = np.sqrt(gx * gx + gy * gy)
                        flat_ratios.append(float((gmag < 28.0).mean()))
                        ink_ratios.append(float((y < 36.0).mean()))

                    if p50s:
                        profile.frames_sampled = len(p50s)
                        profile.luma_p02 = round(statistics.median(p02s), 2)
                        profile.luma_p10 = round(statistics.median(p10s), 2)
                        profile.luma_p50 = round(statistics.median(p50s), 2)
                        profile.luma_p90 = round(statistics.median(p90s), 2)
                        profile.luma_p98 = round(statistics.median(p98s), 2)
                        profile.luma_std = round(statistics.median(stds), 2)
                        profile.dynamic_range = round(max(0.0, profile.luma_p98 - profile.luma_p02), 2)

                        profile.r_p95 = round(statistics.median(r95s), 2)
                        profile.g_p95 = round(statistics.median(g95s), 2)
                        profile.b_p95 = round(statistics.median(b95s), 2)
                        profile.r_mean = round(statistics.median(rms), 2)
                        profile.g_mean = round(statistics.median(gms), 2)
                        profile.b_mean = round(statistics.median(bms), 2)

                        profile.sat_mean = round(statistics.median(sat_ms), 3)
                        profile.sat_p75 = round(statistics.median(sat_75s), 3)
                        profile.sat_p90 = round(statistics.median(sat_90s), 3)
                        med_chroma = statistics.median(chromas)
                        profile.is_grayscale = bool(med_chroma < 10.5 or profile.sat_p90 < 0.14)

                        profile.neutral_hi_samples = len(hi_r_vals)
                        if hi_r_vals:
                            nr = statistics.median(hi_r_vals)
                            ng = statistics.median(hi_g_vals)
                            nb = statistics.median(hi_b_vals)
                        else:
                            nr, ng, nb = profile.r_p95, profile.g_p95, profile.b_p95
                        profile.neutral_r_hi = round(nr, 2)
                        profile.neutral_g_hi = round(ng, 2)
                        profile.neutral_b_hi = round(nb, 2)

                        n_avg = max(1.0, (nr + ng + nb) / 3.0)
                        profile.color_cast_strength = round(
                            max(abs(nr - n_avg), abs(ng - n_avg), abs(nb - n_avg)) / n_avg, 3
                        )
                        # Eastmancolor magenta fade drags green below the average of red & blue.
                        rb_mid = max(1.0, 0.5 * (profile.r_mean + profile.b_mean))
                        profile.green_deficit = round(max(0.0, (rb_mid - profile.g_mean) / rb_mid), 3)

                        profile.noise_sigma = round(statistics.median(noises), 2)
                        profile.blockiness_ratio = round(statistics.median(blocks), 3)
                        profile.sharpness_laplacian = round(statistics.median(sharps), 1)
                        profile.overscan_trim_pct = round(statistics.median(overscans), 2)
                        profile.is_cartoon_like = bool(
                            statistics.median(flat_ratios) >= 0.52 and statistics.median(ink_ratios) >= 0.04
                        )
            finally:
                cap.release()
        except Exception as exc:
            log.warning("video_restorer: frame telemetry failed for %s (%s); using metadata only", source_path, exc)

    return classify_profile(profile, config=config)


def build_restoration_plan(
    profile: VideoQualityProfile,
    config: dict[str, Any] | None = None,
    *,
    already_cropped: bool = False,
) -> RestorationPlan:
    """Translate a :class:`VideoQualityProfile` into FFmpeg 8.x-safe video & audio filter chains."""
    rest_cfg = (config or {}).get("restoration", {}) or {}
    if profile.tier == "none":
        dar = None
        if profile.width > 0 and profile.height > 0 and abs(profile.sar_ratio - 1.0) > 0.02:
            dar = (profile.width * profile.sar_ratio) / float(profile.height)
        return RestorationPlan(tier="none", tone_regime=profile.tone_regime, dar_aspect=dar, profile=profile)

    dar = None
    if profile.width > 0 and profile.height > 0 and abs(profile.sar_ratio - 1.0) > 0.02:
        dar = (profile.width * profile.sar_ratio) / float(profile.height)

    is_full = profile.tier == "vintage_remaster"
    cartoon = bool(profile.is_cartoon_like or (profile.work_year is not None and profile.work_year <= 1985))

    # ── 1. Native-resolution pre-scale cleanup (blocks/noise/flicker live at native pixels!) ──
    pre_filters: list[str] = []

    # Thin analog overscan trim (2–4%) removes ragged black VHS/film-gate borders when no wide crop ran.
    trim_pct = 0.0
    if not already_cropped:
        if profile.overscan_trim_pct >= 0.8:
            trim_pct = _clamp(profile.overscan_trim_pct, 0.8, 4.0)
        elif is_full and profile.work_year is not None and profile.work_year <= 1985:
            trim_pct = float(rest_cfg.get("default_vintage_overscan_pct", 2.0))
            trim_pct = _clamp(trim_pct, 0.0, 4.0)

    if is_full:
        # Remove 8x8 DivX/MPEG-4/MPEG-2 macroblocks BEFORE upscaling (uses vf_deblock, FFmpeg 8.x safe).
        if profile.blockiness_ratio >= 1.18 or profile.is_legacy_codec:
            pre_filters.append("deblock=filter=strong:block=8:alpha=0.09:beta=0.05:gamma=0.05:delta=0.05")
        else:
            pre_filters.append("deblock=filter=weak:block=8:alpha=0.06:beta=0.04:gamma=0.04:delta=0.04")

        # Smooth subtle 1930s-1980s projector / telecine lamp flicker (median resists scene-cut flashes).
        pre_filters.append("deflicker=mode=median:size=5")

        # Motion-adaptive temporal denoiser: deletes film grain & single-frame dust flecks while
        # halting across fast slapstick motion (zero ghosting!).
        noisy = profile.noise_sigma >= 3.8
        a0 = 0.024 if noisy else 0.018
        b0 = 0.048 if noisy else 0.036
        ac = 0.032 if noisy else 0.024
        bc = 0.064 if noisy else 0.048
        pre_filters.append(f"atadenoise=0a={a0:.3f}:0b={b0:.3f}:1a={ac:.3f}:1b={bc:.3f}:2a={ac:.3f}:2b={bc:.3f}:s=5")

        # Edge-preserving spatial/temporal smoothing: turns painted cels & skies silky-clean
        # and strips analog VHS chroma crawl/bleed.
        ls = 3.6 if (cartoon or noisy) else 2.6
        cs = 5.0 if (cartoon or noisy) else 3.8
        lt = 4.2 if noisy else 3.4
        ct = 6.2 if noisy else 5.2
        pre_filters.append(f"hqdn3d=luma_spatial={ls:.1f}:chroma_spatial={cs:.1f}:luma_tmp={lt:.1f}:chroma_tmp={ct:.1f}")

        # Eliminate 8-bit contour banding in smooth painted sky/cloud gradients.
        pre_filters.append("deband=1thr=0.022:2thr=0.028:3thr=0.028:range=12:blur=1")
    else:
        # Mild tier: fast, gentle polish for slightly soft/noisy older HD or 720p videos.
        if profile.blockiness_ratio >= 1.12 or profile.is_legacy_codec:
            pre_filters.append("deblock=filter=weak:block=8:alpha=0.05:beta=0.03")
        if profile.noise_sigma >= 2.6:
            pre_filters.append("hqdn3d=luma_spatial=1.8:chroma_spatial=2.8:luma_tmp=2.2:chroma_tmp=3.6")

    # ── 2. High-precision Lanczos + full chroma upscale flags ──
    scale_flags = "flags=lanczos+accurate_rnd+full_chroma_int+full_chroma_inp"

    # ── 3. Single-conversion RGB tonal & Technicolor restoration (colorlevels -> curves -> vibrance) ──
    rgb_filters: list[str] = ["format=gbrp"]

    # Black-point floor: ONLY pull up when blacks are genuinely milky/washed out (>18).
    # Never crush blacks further on already dark/crushed prints (keeps spinach/foliage detail alive!).
    if profile.frames_sampled > 0 and profile.luma_p02 > 18.0:
        imin = round(_clamp((profile.luma_p02 - 8.0) / 255.0, 0.0, 0.14 if is_full else 0.08), 3)
    else:
        imin = 0.0

    # White-point & neutral-highlight white-balance recovery (blended conservatively at 62% so
    # highlights brighten cleanly to ~236-245 without blowing out white shirt folds or clouds).
    blend = 0.62 if is_full else 0.40
    min_imax = 0.85 if is_full else 0.90
    if profile.frames_sampled > 0:
        if profile.is_grayscale:
            y_hi = _clamp(profile.luma_p98 / 255.0, 0.72, 0.99)
            w_max = round(_clamp(1.0 - (1.0 - y_hi) * blend, min_imax, 0.99), 3)
            rimax = gimax = bimax = max(imin + 0.25, w_max)
        else:
            # Anchor global brightness to luma_p98, then apply capped per-channel white-balance offset
            # measured strictly on near-neutral bright pixels (clouds, white fence, sailor suit).
            y_hi = _clamp(profile.luma_p98 / 255.0, 0.72, 0.99)
            base_max = _clamp(1.0 - (1.0 - y_hi) * blend, min_imax, 0.99)
            if profile.neutral_hi_samples >= 2 and profile.color_cast_strength >= 0.03:
                nr, ng, nb = profile.neutral_r_hi, profile.neutral_g_hi, profile.neutral_b_hi
                navg = max(1.0, (nr + ng + nb) / 3.0)
                wb_strength = 0.55 if is_full else 0.35
                # If red is higher than average, push rimax slightly higher (attenuating excess red)
                # and pull deficient channel's imax slightly lower (boosting that channel to white).
                r_fac = 1.0 + _clamp((nr - navg) / navg, -0.10, 0.10) * wb_strength
                g_fac = 1.0 + _clamp((ng - navg) / navg, -0.10, 0.10) * wb_strength
                b_fac = 1.0 + _clamp((nb - navg) / navg, -0.10, 0.10) * wb_strength
                rimax = round(_clamp(base_max * r_fac, max(min_imax - 0.02, imin + 0.25), 0.995), 3)
                gimax = round(_clamp(base_max * g_fac, max(min_imax - 0.02, imin + 0.25), 0.995), 3)
                bimax = round(_clamp(base_max * b_fac, max(min_imax - 0.02, imin + 0.25), 0.995), 3)
            else:
                rimax = gimax = bimax = round(max(imin + 0.25, base_max), 3)
    else:
        # Metadata-only fallback for vintage remaster when frame telemetry wasn't available.
        rimax = gimax = bimax = 0.91 if is_full else 0.96

    if imin > 0.0 or min(rimax, gimax, bimax) < 0.988:
        rgb_filters.append(
            f"colorlevels=rimin={imin:.3f}:gimin={imin:.3f}:bimin={imin:.3f}:"
            f"rimax={rimax:.3f}:gimax={gimax:.3f}:bimax={bimax:.3f}"
        )

    # Adaptive sculpted S-curve for rich modern high contrast:
    # - dark_crushed: locks crisp black ink lines at 0.05, LIFTS dark shadows (0.18->0.24) so
    #   spinach/foliage/fur pop with rich color instead of solid black, brightens midtones, crisp roll-off.
    # - milky_flat: pulls raised shadows down to deep rich ink & expands midtone separation.
    # - balanced: snappy cinema S-curve with gentle lift & highlight roll-off.
    if is_full:
        if profile.tone_regime == "dark_crushed":
            curve_pts = "0/0 0.05/0.028 0.18/0.24 0.48/0.55 0.78/0.855 0.93/0.965 1/1"
        elif profile.tone_regime == "milky_flat":
            curve_pts = "0/0 0.14/0.075 0.34/0.31 0.52/0.55 0.80/0.885 0.94/0.97 1/1"
        else:
            curve_pts = "0/0 0.08/0.045 0.24/0.265 0.50/0.545 0.79/0.865 0.94/0.97 1/1"
    else:
        if profile.tone_regime == "milky_flat":
            curve_pts = "0/0 0.12/0.085 0.50/0.52 0.84/0.89 1/1"
        else:
            curve_pts = "0/0 0.08/0.06 0.50/0.525 0.84/0.885 1/1"
    rgb_filters.append(f"curves=master='{curve_pts}'")

    # Skin-safe selective Technicolor vibrance: boosts muted greens/skies more than already-warm skin!
    if not profile.is_grayscale:
        if is_full:
            if profile.frames_sampled > 0 and profile.sat_mean < 0.28:
                vib_i = 0.34
            elif profile.frames_sampled > 0 and profile.sat_mean > 0.46:
                vib_i = 0.18
            else:
                vib_i = 0.26
            gbal = 1.22 if profile.green_deficit >= 0.05 else 1.15
            rgb_filters.append(f"vibrance=intensity={vib_i:.2f}:rbal=0.82:gbal={gbal:.2f}:bbal=1.14")
        else:
            rgb_filters.append("vibrance=intensity=0.14:rbal=0.90:gbal=1.08:bbal=1.08")

    # ── 4. Full-chroma 4:4:4 YUV polish + halo-free Contrast Adaptive Sharpening + clarity ──
    yuv_filters: list[str] = ["format=yuv444p"]
    if profile.is_grayscale:
        contrast = 1.14 if is_full else 1.07
        gamma = 1.04 if profile.tone_regime == "dark_crushed" else 1.00
        yuv_filters.append(f"eq=contrast={contrast:.2f}:saturation=0.00:gamma={gamma:.2f}:brightness=0.01")
    else:
        contrast = 1.09 if is_full else 1.06
        if is_full:
            sat = 1.22 if (profile.frames_sampled > 0 and profile.sat_mean < 0.30) else 1.16
        else:
            sat = 1.14
        gamma_g = 1.00
        if is_full and profile.green_deficit >= 0.04:
            gamma_g = round(_clamp(1.0 + profile.green_deficit * 0.45, 1.02, 1.07), 3)
        elif is_full and profile.tone_regime == "dark_crushed":
            gamma_g = 1.03
        eq_parts = [f"contrast={contrast:.2f}", f"saturation={sat:.2f}"]
        if gamma_g != 1.00:
            eq_parts.append(f"gamma_g={gamma_g:.3f}")
        eq_parts.append("brightness=0.01")
        yuv_filters.append("eq=" + ":".join(eq_parts))

    # AMD FidelityFX Contrast Adaptive Sharpening (halo-free!) + dual-scale luma-only clarity.
    if is_full:
        cas_s = 0.64 if (profile.height <= 480 or profile.sharpness_laplacian < 130.0) else 0.54
        yuv_filters.append(f"cas=strength={cas_s:.2f}")
        # Broad local micro-contrast ("3D cel-pop" depth) — luma only so chroma stays spotless.
        yuv_filters.append("unsharp=lx=7:ly=7:la=0.30:cx=3:cy=3:ca=0.0")
        # Fine crisp ink-line polish.
        yuv_filters.append("unsharp=lx=3:ly=3:la=0.26:cx=3:cy=3:ca=0.0")
    else:
        yuv_filters.append("cas=strength=0.36")
        yuv_filters.append("unsharp=lx=5:ly=5:la=0.28:cx=3:cy=3:ca=0.0")

    stage_grade_chain = ",".join(rgb_filters + yuv_filters)

    # Matching lightweight grade for blurred ambient background (skips heavy denoise/cas!).
    if profile.is_grayscale:
        amb_grade_chain = "eq=brightness=-0.08:contrast=1.10:saturation=0.00"
    elif is_full:
        amb_grade_chain = "eq=brightness=-0.04:contrast=1.12:saturation=1.35"
    else:
        amb_grade_chain = "eq=brightness=-0.08:contrast=1.06:saturation=1.28"

    # Optical-soundtrack vintage audio cleanup (hum/rumble cut + gentle adaptive hiss reduction).
    audio_restore_chain = ""
    if is_full and bool(rest_cfg.get("audio_denoise", True)):
        audio_restore_chain = (
            "highpass=f=85,lowpass=f=9500,afftdn=nf=-32:nr=10:tn=1,"
            "acompressor=threshold=-20dB:ratio=2.5:attack=10:release=120"
        )

    rec_crf = int(rest_cfg.get("remaster_crf", 18)) if is_full else None

    return RestorationPlan(
        tier=profile.tier,
        tone_regime=profile.tone_regime,
        overscan_trim_pct=trim_pct,
        pre_stage_clean=",".join(pre_filters),
        scale_flags=scale_flags,
        stage_grade_chain=stage_grade_chain,
        amb_grade_chain=amb_grade_chain,
        audio_restore_chain=audio_restore_chain,
        recommended_crf=rec_crf,
        dar_aspect=dar,
        profile=profile,
    )


def compute_overscan_crop_filter(src_w: int, src_h: int, trim_pct: float) -> tuple[str, int, int]:
    """Return ``(crop_filter, new_w, new_h)`` with even integer coordinates for *trim_pct* per side."""
    pct = _clamp(trim_pct, 0.0, 5.0) / 100.0
    if pct <= 0.0 or src_w < 128 or src_h < 128:
        return "", src_w, src_h
    dx = max(0, int(round(src_w * pct)) & ~1)
    dy = max(0, int(round(src_h * pct)) & ~1)
    nw = max(64, (src_w - 2 * dx) & ~1)
    nh = max(64, (src_h - 2 * dy) & ~1)
    if nw == src_w and nh == src_h:
        return "", src_w, src_h
    return f"crop={nw}:{nh}:{dx}:{dy}", nw, nh


def render_before_after_sheet(
    source_path: Path,
    plan: RestorationPlan,
    out_jpg: Path,
    *,
    deinterlace_applied: bool = False,
    crop_box: tuple[int, int, int, int] | None = None,
    work_dir: Path | None = None,
) -> Path | None:
    """Render a 3-row side-by-side BEFORE (raw) vs AFTER (restored HD) visual proof JPEG.

    Runs on a short 0.4s burst around 22%, 52%, and 78% of *source_path* so temporal filters
    (``deflicker``/``atadenoise``/``hqdn3d``) see real neighboring frames. Best-effort: returns
    ``None`` on any failure so it never blocks video delivery.
    """
    if not plan.active:
        return None
    try:
        from PIL import Image, ImageDraw
        from pipeline import ffutil

        info = ffutil.probe(source_path)
        v_stream = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
        if not v_stream:
            return None
        src_w = int(v_stream.get("width", 0))
        src_h = int(v_stream.get("height", 0))
        dur = float(v_stream.get("duration") or info.get("format", {}).get("duration") or 0.0)
        if src_w < 64 or src_h < 64 or dur <= 1.0:
            return None

        tmp = (work_dir or out_jpg.parent) / "_restore_preview_tmp"
        tmp.mkdir(parents=True, exist_ok=True)

        tile_w = 640
        aspect = plan.dar_aspect or (src_w / max(1, src_h))
        tile_h = max(180, int(round(tile_w / max(0.5, aspect))) & ~1)

        base_pre: list[str] = []
        if deinterlace_applied:
            base_pre.append("bwdif=mode=0:parity=-1:deint=0")
        eff_w, eff_h = src_w, src_h
        if crop_box and (crop_box[0] != src_w or crop_box[1] != src_h) and (crop_box[0] + crop_box[2] <= src_w) and (crop_box[1] + crop_box[3] <= src_h):
            cw, ch, cx, cy = crop_box
            base_pre.append(f"crop={cw}:{ch}:{cx}:{cy}")
            eff_w, eff_h = cw, ch

        ov_flt, _, _ = compute_overscan_crop_filter(eff_w, eff_h, plan.overscan_trim_pct)
        after_parts = list(base_pre)
        if ov_flt:
            after_parts.append(ov_flt)
        if plan.pre_stage_clean:
            after_parts.append(plan.pre_stage_clean)
        after_parts.append(f"scale={tile_w}:{tile_h}:{plan.scale_flags}")
        after_parts.append("setsar=1")
        if plan.stage_grade_chain:
            after_parts.append(plan.stage_grade_chain)
        after_vf = ",".join(after_parts)
        before_vf = ",".join([*base_pre, f"scale={tile_w}:{tile_h}:flags=bicubic", "setsar=1"])

        rows: list[tuple[float, Image.Image, Image.Image]] = []
        for idx, frac in enumerate((0.22, 0.52, 0.78)):
            ts = max(0.3, min(dur - 0.5, dur * frac))
            raw_png = tmp / f"before_{idx}.png"
            enh_png = tmp / f"after_{idx}.png"
            r1 = ffutil.run(
                [
                    "ffmpeg", "-y", "-ss", f"{ts:.3f}", "-i", str(source_path),
                    "-frames:v", "1", "-vf", before_vf, str(raw_png),
                ],
                check=False,
            )
            # Feed a 6-frame window so temporal denoisers/deflicker match actual render output.
            r2 = ffutil.run(
                [
                    "ffmpeg", "-y", "-ss", f"{max(0.0, ts - 0.12):.3f}", "-i", str(source_path),
                    "-t", "0.35", "-vf", f"{after_vf},select='eq(n\\,3)'", "-fps_mode", "vfr",
                    "-frames:v", "1", str(enh_png),
                ],
                check=False,
            )
            if r2.returncode != 0 or not enh_png.exists():
                r2 = ffutil.run(
                    [
                        "ffmpeg", "-y", "-ss", f"{ts:.3f}", "-i", str(source_path),
                        "-frames:v", "1", "-vf", after_vf, str(enh_png),
                    ],
                    check=False,
                )
            if r1.returncode == 0 and raw_png.exists() and enh_png.exists():
                rows.append((ts, Image.open(raw_png).convert("RGB"), Image.open(enh_png).convert("RGB")))

        if not rows:
            return None

        pad = 12
        header_h = 46
        canvas_w = tile_w * 2 + pad * 3
        canvas_h = header_h + len(rows) * (tile_h + pad) + pad
        canvas = Image.new("RGB", (canvas_w, canvas_h), (16, 18, 24))
        draw = ImageDraw.Draw(canvas)
        p = plan.profile
        title = (
            f"BEFORE (RAW {p.width}x{p.height} {p.codec_name or 'video'})   vs   "
            f"AFTER ({plan.tier.upper()} / {plan.tone_regime} | score={p.degradation_score:.1f} | "
            f"p02={p.luma_p02:.0f} p50={p.luma_p50:.0f} p98={p.luma_p98:.0f} | "
            f"noise={p.noise_sigma:.1f} blk={p.blockiness_ratio:.2f})"
        )
        draw.text((pad, 15), title, fill=(245, 220, 110))

        for r_idx, (ts, im_b, im_a) in enumerate(rows):
            y0 = header_h + r_idx * (tile_h + pad)
            canvas.paste(im_b.resize((tile_w, tile_h)), (pad, y0))
            canvas.paste(im_a.resize((tile_w, tile_h)), (pad * 2 + tile_w, y0))
            draw.rectangle([pad + 6, y0 + 6, pad + 185, y0 + 28], fill=(0, 0, 0))
            draw.text((pad + 12, y0 + 11), f"RAW  @{ts:.1f}s", fill=(235, 235, 235))
            draw.rectangle([pad * 2 + tile_w + 6, y0 + 6, pad * 2 + tile_w + 255, y0 + 28], fill=(0, 0, 0))
            draw.text((pad * 2 + tile_w + 12, y0 + 11), f"RESTORED HD  @{ts:.1f}s", fill=(110, 255, 160))

        out_jpg.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_jpg, format="JPEG", quality=92)
        log.info("Saved vintage restoration before/after sheet -> %s", out_jpg)
        return out_jpg
    except Exception as exc:
        log.warning("video_restorer: could not render before/after sheet (%s)", exc)
        return None
