"""Royalty-free studio micro-SFX synthesizer & placement planner for meme/comedy punctuation.

All sounds are generated deterministically via NumPy + stdlib ``wave`` (zero external downloads,
zero YouTube/Instagram Content ID risk). Drop-in custom 16-bit WAV overrides may optionally be
placed in ``assets/sfx/<name>.wav`` (strictly validated against ``MEME_SFX_NAMES``).
"""

from __future__ import annotations

import logging
import math
import re
import wave
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

MEME_SFX_NAMES: tuple[str, ...] = (
    "none",
    "vine_boom",
    "bonk",
    "record_scratch",
    "boing",
    "whoosh",
    "bruh_horn",
    "dun_dun",
    "ding",
    "gasp_sting",
)

_MEME_SFX_SET: frozenset[str] = frozenset(MEME_SFX_NAMES)

_SFX_ALIASES: dict[str, str] = {
    "boom": "vine_boom",
    "bass_drop": "vine_boom",
    "thud": "vine_boom",
    "impact": "vine_boom",
    "hit": "bonk",
    "smack": "bonk",
    "slap": "bonk",
    "thwack": "bonk",
    "whack": "bonk",
    "punch": "bonk",
    "scratch": "record_scratch",
    "freeze": "record_scratch",
    "vinyl": "record_scratch",
    "rewind": "record_scratch",
    "spring": "boing",
    "bounce": "boing",
    "sproing": "boing",
    "jump": "boing",
    "launch": "whoosh",
    "swipe": "whoosh",
    "swoosh": "whoosh",
    "zip": "whoosh",
    "bruh": "bruh_horn",
    "fail": "bruh_horn",
    "sad_trombone": "bruh_horn",
    "trombone": "bruh_horn",
    "wah": "bruh_horn",
    "dramatic": "dun_dun",
    "suspense": "dun_dun",
    "dun_dun_dun": "dun_dun",
    "ominous": "dun_dun",
    "bell": "ding",
    "idea": "ding",
    "chime": "ding",
    "sparkle": "ding",
    "pop": "ding",
    "bubble_pop": "ding",
    "plop": "boing",
    "gasp": "gasp_sting",
    "shock": "gasp_sting",
    "sting": "gasp_sting",
    "horror": "gasp_sting",
    "scream": "gasp_sting",
}

_IMPACT_RE = re.compile(
    r"\b(bonk|smack|slap|thwack|whack|log|rock|squash|splat|flatten|crushed|headshot|knocked|slammed|hit|ouch|flinch)\b",
    re.IGNORECASE,
)
_BOING_RE = re.compile(
    r"\b(boing|bounce|catapult|sling|spring|launch|yeet|flying|orbit|airborne|express flight|sky|trampoline)\b",
    re.IGNORECASE,
)
_WHOOSH_RE = re.compile(
    r"\b(whoosh|zoom|dart|dodge|zipped|whizz|arrow|shot|swung|swing|dash|sprint)\b",
    re.IGNORECASE,
)
_SCRATCH_RE = re.compile(
    r"\b(freeze|hold up|pause|wait a second|audacity|excuse me|what did|seriously|evicted|stare)\b",
    re.IGNORECASE,
)
_BRUH_RE = re.compile(
    r"\b(bruh|hr|osha|insurance|embarrass|regret|karma|deserved|clown|rookie|fumble|failed|rip)\b",
    re.IGNORECASE,
)
_DUNDUN_RE = re.compile(
    r"\b(revenge|payback|john wick|home alone|rambo|villain|trap|plan|snap|tombstone|mistake|doom|prey|hunt|war)\b",
    re.IGNORECASE,
)
_DING_RE = re.compile(
    r"\b(genius|idea|architect|mastermind|blueprint|certified|approved|10/10|clean|perfection|upgrade)\b",
    re.IGNORECASE,
)
_GASP_RE = re.compile(
    r"\b(horrif|terrify|creepy|jump|murder|assassin|savage|brutal|cold-blooded|scare|nightmare|oh no)\b",
    re.IGNORECASE,
)

# SFX best aligned directly onto the physical visual peak moment (rather than cue voice start)
_VISUAL_PEAK_ALIGNED_SFX: frozenset[str] = frozenset({"bonk", "boing", "whoosh", "vine_boom"})

_DEFAULT_ASSETS_SFX_DIR = Path(__file__).resolve().parent.parent / "assets" / "sfx"


def normalize_sfx_name(raw: str | None) -> str:
    """Return a validated micro-SFX identifier from ``MEME_SFX_NAMES`` (defaults to ``'none'``)."""
    if not raw:
        return "none"
    cleaned = re.sub(r"[^a-z0-9_]+", "_", str(raw).strip().lower()).strip("_")
    if cleaned in _MEME_SFX_SET:
        return cleaned
    return _SFX_ALIASES.get(cleaned, "none")


def infer_sfx_for_cue(
    text: str,
    emotion: str,
    freeze_frame: bool,
    *,
    is_hook: bool = False,
    is_cta: bool = False,
    clip_role: str = "",
) -> str:
    """Tastefully infer a micro-SFX when a strong comedic/action cue has ``sfx == 'none'``."""
    if is_hook or is_cta:
        return "none"
    txt = str(text or "")
    emo = str(emotion or "neutral").strip().lower()
    role = str(clip_role or "").strip().lower()

    if _IMPACT_RE.search(txt):
        return "bonk"
    if _BOING_RE.search(txt):
        return "boing"
    if freeze_frame:
        if emo in {"horrified", "shocked"}:
            return "vine_boom"
        if emo in {"facepalm", "disgusted"}:
            return "bruh_horn"
        return "record_scratch"
    if _GASP_RE.search(txt) or emo == "horrified":
        return "gasp_sting"
    if _DUNDUN_RE.search(txt) or role == "turning_point_cliffhanger":
        return "dun_dun"
    if _BRUH_RE.search(txt) or emo == "facepalm":
        return "bruh_horn"
    if _SCRATCH_RE.search(txt):
        return "record_scratch"
    if _DING_RE.search(txt):
        return "ding"
    if _WHOOSH_RE.search(txt):
        return "whoosh"
    if emo in {"shocked", "hyped"} and role in {"inciting_incident", "climax", "resolution_payoff"}:
        return "vine_boom"
    return "none"


def _scale_peak_dbfs(sig: np.ndarray, target_dbfs: float) -> np.ndarray:
    """Soft-limit and scale a mono float32 signal to ``target_dbfs`` peak."""
    peak = float(np.max(np.abs(sig))) if sig.size > 0 else 0.0
    if peak < 1e-7:
        return np.zeros_like(sig, dtype=np.float32)
    shaped = np.tanh(sig / (peak * 0.92))
    shaped_peak = float(np.max(np.abs(shaped))) or 1.0
    gain = 10.0 ** (target_dbfs / 20.0)
    return (shaped / shaped_peak * gain).astype(np.float32)


def _apply_fade(sig: np.ndarray, sr: int, fade_in_ms: float = 4.0, fade_out_ms: float = 25.0) -> np.ndarray:
    out = sig.copy()
    n_in = min(len(out), max(1, round(sr * fade_in_ms / 1000.0)))
    n_out = min(len(out), max(1, round(sr * fade_out_ms / 1000.0)))
    out[:n_in] *= np.linspace(0.0, 1.0, n_in, dtype=np.float32)
    out[-n_out:] *= np.linspace(1.0, 0.0, n_out, dtype=np.float32)
    return out


def _lowpass_moving_avg(sig: np.ndarray, window: int) -> np.ndarray:
    w = max(1, int(window))
    if w <= 1 or sig.size < w:
        return sig
    kernel = np.ones(w, dtype=np.float32) / float(w)
    return np.convolve(sig, kernel, mode="same").astype(np.float32)


def _synth_named_sfx(name: str, sr: int = 48000) -> np.ndarray:
    """Synthesize a crisp royalty-free studio micro-SFX buffer as mono float32."""
    rng = np.random.default_rng(seed=sum(ord(ch) for ch in name) * 131 + 7)

    if name == "vine_boom":
        dur = 0.62
        n = round(dur * sr)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        freq = 36.0 + 96.0 * np.exp(-16.0 * t)
        phase = 2.0 * np.pi * np.cumsum(freq) / sr
        sub = np.sin(phase) * np.exp(-4.4 * t)
        harm = 0.35 * np.sin(2.0 * phase) * np.exp(-7.5 * t)
        punch = 0.45 * _lowpass_moving_avg(rng.standard_normal(n).astype(np.float32), 24) * np.exp(-48.0 * t)
        sig = _apply_fade(sub + harm + punch, sr, fade_in_ms=2.5, fade_out_ms=90.0)
        return _scale_peak_dbfs(sig, -13.5)

    if name == "bonk":
        dur = 0.24
        n = round(dur * sr)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        # Hollow wooden tube chirp (fast upward pop then resonant settle) + crisp mallet click
        f1 = 510.0 - 330.0 * np.exp(-85.0 * t) + 75.0 * np.exp(-18.0 * t)
        f2 = 1140.0 - 420.0 * np.exp(-70.0 * t)
        p1 = 2.0 * np.pi * np.cumsum(f1) / sr
        p2 = 2.0 * np.pi * np.cumsum(f2) / sr
        body = np.sin(p1) * np.exp(-17.5 * t) + 0.42 * np.sin(p2) * np.exp(-26.0 * t)
        click = 0.55 * _lowpass_moving_avg(rng.standard_normal(n).astype(np.float32), 8) * np.exp(-180.0 * t)
        sig = _apply_fade(body + click, sr, fade_in_ms=1.0, fade_out_ms=35.0)
        return _scale_peak_dbfs(sig, -12.5)

    if name == "record_scratch":
        dur = 0.34
        n = round(dur * sr)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        # Rapid DJ zip-back-and-forth carrier modulated with vinyl hiss grit
        u = t / dur
        freq = 360.0 + 1150.0 * (0.5 + 0.5 * np.sin(2.0 * np.pi * (2.6 * u + 1.2 * u * u))) * np.exp(-1.1 * u)
        phase = 2.0 * np.pi * np.cumsum(freq) / sr
        carrier = np.sin(phase) + 0.45 * np.sin(2.0 * phase) + 0.22 * np.sin(3.0 * phase)
        grit = rng.standard_normal(n).astype(np.float32)
        grit_bp = _lowpass_moving_avg(grit, 4) - _lowpass_moving_avg(grit, 28)
        env = np.sin(np.pi * u) ** 0.55 * (1.0 - 0.35 * np.cos(2.0 * np.pi * 3.0 * u))
        sig = _apply_fade((0.72 * carrier + 0.45 * grit_bp) * env, sr, fade_in_ms=4.0, fade_out_ms=40.0)
        return _scale_peak_dbfs(sig, -14.5)

    if name == "boing":
        dur = 0.42
        n = round(dur * sr)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        wobble = 62.0 * np.sin(2.0 * np.pi * 26.0 * t) * np.exp(-4.5 * t)
        freq = 185.0 + 340.0 * (1.0 - np.exp(-9.5 * t)) + wobble
        phase = 2.0 * np.pi * np.cumsum(np.maximum(80.0, freq)) / sr
        sig = (np.sin(phase) + 0.35 * np.sin(2.0 * phase) + 0.14 * np.sin(3.0 * phase)) * np.exp(-5.8 * t)
        sig = _apply_fade(sig, sr, fade_in_ms=2.0, fade_out_ms=65.0)
        return _scale_peak_dbfs(sig, -13.5)

    if name == "whoosh":
        dur = 0.26
        n = round(dur * sr)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        u = t / dur
        noise = rng.standard_normal(n).astype(np.float32)
        lo_band = _lowpass_moving_avg(noise, 34)
        hi_band = _lowpass_moving_avg(noise, 6) - _lowpass_moving_avg(noise, 26)
        sweep = (1.0 - u) * lo_band + np.sin(np.pi * u) * hi_band
        tone = 0.18 * np.sin(2.0 * np.pi * np.cumsum(160.0 + 420.0 * np.sin(np.pi * u)) / sr)
        env = np.sin(np.pi * u) ** 1.4
        sig = _apply_fade((sweep + tone) * env, sr, fade_in_ms=8.0, fade_out_ms=45.0)
        return _scale_peak_dbfs(sig, -16.0)

    if name == "bruh_horn":
        dur = 0.66
        n = round(dur * sr)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        # Deadpan comedic two-step falling muted brass ("bwamp - bwaaaamp")
        split = 0.22
        freq = np.where(
            t < split,
            185.0 - 12.0 * (t / split),
            155.6 - 24.0 * ((t - split) / (dur - split)) + 4.5 * np.sin(2.0 * np.pi * 6.5 * t),
        ).astype(np.float32)
        phase = 2.0 * np.pi * np.cumsum(freq) / sr
        brass = (
            np.sin(phase)
            + 0.55 * np.sin(2.0 * phase)
            + 0.30 * np.sin(3.0 * phase)
            + 0.14 * np.sin(4.0 * phase)
        )
        env1 = np.where(t < split - 0.025, np.exp(-3.5 * t), 0.0)
        env2 = np.where(t >= split, np.minimum(1.0, (t - split) / 0.02) * np.exp(-3.2 * (t - split)), 0.0)
        sig = _apply_fade(brass * (env1 + env2), sr, fade_in_ms=5.0, fade_out_ms=95.0)
        return _scale_peak_dbfs(sig, -15.0)

    if name == "dun_dun":
        dur = 0.64
        n = round(dur * sr)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        out = np.zeros(n, dtype=np.float32)
        for onset, f_base, decay in ((0.0, 110.0, 9.5), (0.20, 103.83, 4.8)):
            mask = t >= onset
            dt = t[mask] - onset
            note = (
                np.sin(2.0 * np.pi * f_base * dt)
                + 0.60 * np.sin(2.0 * np.pi * (f_base * 0.5) * dt)
                + 0.32 * np.sin(2.0 * np.pi * (f_base * 1.5) * dt)
                + 0.20 * np.sin(2.0 * np.pi * (f_base * 2.0) * dt)
            )
            env = np.minimum(1.0, dt / 0.008) * np.exp(-decay * dt)
            out[mask] += (note * env).astype(np.float32)
        sig = _apply_fade(out, sr, fade_in_ms=3.0, fade_out_ms=100.0)
        return _scale_peak_dbfs(sig, -14.5)

    if name == "ding":
        dur = 0.46
        n = round(dur * sr)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        bell = (
            np.sin(2.0 * np.pi * 1567.98 * t) * np.exp(-6.5 * t)
            + 0.45 * np.sin(2.0 * np.pi * 3135.96 * t) * np.exp(-10.5 * t)
            + 0.18 * np.sin(2.0 * np.pi * 4703.94 * t) * np.exp(-16.0 * t)
        )
        sig = _apply_fade(bell, sr, fade_in_ms=1.5, fade_out_ms=80.0)
        return _scale_peak_dbfs(sig, -15.5)

    if name == "gasp_sting":
        dur = 0.36
        n = round(dur * sr)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        u = t / dur
        f_a = 620.0 + 1180.0 * (u**1.5)
        f_b = f_a * 1.06  # Dissonant minor-second tension cluster
        p_a = 2.0 * np.pi * np.cumsum(f_a) / sr
        p_b = 2.0 * np.pi * np.cumsum(f_b) / sr
        air = _lowpass_moving_avg(rng.standard_normal(n).astype(np.float32), 5) * np.exp(-18.0 * t)
        env = np.minimum(1.0, t / 0.012) * np.exp(-6.2 * t)
        sig = _apply_fade((0.55 * np.sin(p_a) + 0.45 * np.sin(p_b) + 0.22 * air) * env, sr, fade_in_ms=2.0, fade_out_ms=65.0)
        return _scale_peak_dbfs(sig, -15.0)

    return np.zeros(0, dtype=np.float32)


def load_or_synth_sfx(
    name: str,
    *,
    sr: int = 48000,
    assets_sfx_dir: Path | None = None,
) -> np.ndarray:
    """Load an optional drop-in ``assets/sfx/<name>.wav`` override or synthesize ``name`` via NumPy."""
    norm = normalize_sfx_name(name)
    if norm == "none":
        return np.zeros(0, dtype=np.float32)

    base_dir = assets_sfx_dir if assets_sfx_dir is not None else _DEFAULT_ASSETS_SFX_DIR
    candidate = (base_dir / f"{norm}.wav").resolve()
    try:
        if base_dir.exists() and candidate.parent == base_dir.resolve() and candidate.is_file():
            with wave.open(str(candidate), "rb") as wf:
                if wf.getsampwidth() == 2 and wf.getnframes() > 0:
                    raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
                    ch = wf.getnchannels()
                    if ch > 1:
                        raw = raw.reshape(-1, ch).mean(axis=1)
                    in_sr = wf.getframerate()
                    if in_sr != sr and in_sr > 0:
                        new_len = max(1, round(len(raw) * sr / float(in_sr)))
                        raw = np.interp(
                            np.linspace(0.0, max(0, len(raw) - 1), new_len),
                            np.arange(len(raw)),
                            raw,
                        ).astype(np.float32)
                    # Cap drop-in override to <= 1.2s so micro-SFX never muddy speech
                    raw = raw[: round(1.2 * sr)]
                    return _scale_peak_dbfs(_apply_fade(raw, sr, fade_in_ms=2.0, fade_out_ms=25.0), -13.5)
    except Exception as exc:
        log.warning("Could not read drop-in SFX %s (%s); using synthesized fallback.", candidate, exc)

    return _synth_named_sfx(norm, sr=sr)


def _raw_to_expanded_sec(t_raw: float, freeze_events: list[dict[str, Any]]) -> float:
    """Map raw chapter timestamp onto the freeze-expanded timeline."""
    shift = sum(
        float(fe.get("freeze_dur_sec", 0.0))
        for fe in (freeze_events or [])
        if float(fe.get("raw_time_sec", 0.0)) < float(t_raw) - 1e-4
    )
    return round(max(0.0, float(t_raw) + shift), 3)


def plan_sfx_events(
    placed_timings: list[dict[str, Any]],
    freeze_events: list[dict[str, Any]],
    ordered_clips: list[dict[str, Any]] | None = None,
    *,
    max_sfx: int = 7,
    min_spacing_sec: float = 4.5,
    enabled: bool = True,
) -> list[dict[str, Any]]:
    """Select tasteful, well-spaced meme micro-SFX events aligned to visual peaks and freeze beats."""
    if not enabled or max_sfx <= 0 or not placed_timings:
        return []

    freeze_by_cid = {int(fe.get("cue_id", -1)): fe for fe in (freeze_events or [])}
    clips = list(ordered_clips or [])

    def _clip_for_raw(t_raw: float) -> dict[str, Any] | None:
        for cl in clips:
            cs = float(cl.get("chapter_start_sec", 0.0))
            ce = float(cl.get("chapter_end_sec", cs))
            if cs - 0.15 <= t_raw <= ce + 0.15:
                return cl
        return None

    ordered = sorted(placed_timings, key=lambda x: float(x.get("start_sec", 0.0)))
    candidates: list[tuple[int, float, dict[str, Any]]] = []

    for idx, entry in enumerate(ordered):
        is_hook = idx == 0 and float(entry.get("placed_raw_sec", entry.get("start_sec", 0.0))) <= 0.35
        is_cta = idx == len(ordered) - 1 and len(ordered) >= 2
        if is_cta:
            continue

        raw_t = float(entry.get("placed_raw_sec", entry.get("raw_start_sec", entry.get("start_sec", 0.0))))
        voice_s = float(entry.get("start_sec", 0.0))
        is_frz = bool(entry.get("freeze_frame", False))
        cid = int(entry.get("cue_id", idx + 1))
        cl = _clip_for_raw(raw_t)
        clip_role = str(cl.get("role", "")) if cl else ""

        explicit_sfx = normalize_sfx_name(entry.get("sfx"))
        if is_hook:
            # Allow hook SFX only if explicitly requested by writer (never spam auto-SFX at t=0.0s)
            if explicit_sfx == "none":
                continue
            sfx_name = explicit_sfx
            priority = 2
            trig_exp = 0.02
            gain_db = -2.5
        elif explicit_sfx != "none":
            sfx_name = explicit_sfx
            priority = 4 if is_frz else 3
            gain_db = 0.0
            trig_exp = voice_s
        else:
            inferred = infer_sfx_for_cue(
                str(entry.get("text", "")),
                str(entry.get("emotion", "neutral")),
                is_frz,
                is_hook=is_hook,
                is_cta=is_cta,
                clip_role=clip_role,
            )
            if inferred == "none":
                continue
            sfx_name = inferred
            priority = 2 if is_frz else 1
            gain_db = -1.0
            trig_exp = voice_s

        if not is_hook:
            if is_frz and cid in freeze_by_cid:
                trig_exp = float(freeze_by_cid[cid].get("expanded_start_sec", max(0.0, voice_s - 0.12)))
            else:
                # Fire physical hit SFX directly ON peak_chapter_sec when the peak sits right before the cue!
                pk_raw = cl.get("peak_chapter_sec") if cl else None
                if (
                    sfx_name in _VISUAL_PEAK_ALIGNED_SFX
                    and pk_raw is not None
                    and 0.0 <= (raw_t - float(pk_raw)) <= 1.8
                ):
                    trig_exp = _raw_to_expanded_sec(float(pk_raw), freeze_events)
                else:
                    trig_exp = max(0.0, voice_s - 0.14)

        candidates.append(
            (
                priority,
                round(trig_exp, 3),
                {
                    "cue_id": cid,
                    "sfx": sfx_name,
                    "expanded_sec": round(max(0.0, trig_exp), 3),
                    "source": "explicit" if explicit_sfx != "none" else "inferred",
                    "gain_db": gain_db,
                },
            )
        )

    # Prefer higher-priority cues (freeze roasts + explicit writer choices) while honoring min_spacing_sec
    candidates.sort(key=lambda item: (-item[0], item[1]))
    chosen: list[dict[str, Any]] = []
    for _prio, t_exp, ev in candidates:
        if len(chosen) >= max_sfx:
            break
        if any(abs(t_exp - float(existing["expanded_sec"])) < min_spacing_sec for existing in chosen):
            continue
        chosen.append(ev)

    chosen.sort(key=lambda ev: float(ev["expanded_sec"]))
    return chosen


def _synth_subtle_freeze_thump(sr: int = 48000) -> np.ndarray:
    """Subtle 115ms cinematic low-pass sub-thump (-19 dBFS) for freeze beats without a meme SFX."""
    pop_dur = 0.115
    n_pop = round(pop_dur * sr)
    t = np.linspace(0.0, pop_dur, n_pop, endpoint=False, dtype=np.float32)
    freq = 148.0 * np.exp(-24.0 * t) + 62.0
    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    fade_in = np.minimum(t / 0.008, 1.0)
    fade_out = np.clip((pop_dur - t) / 0.045, 0.0, 1.0)
    raw_sfx = (np.sin(phase) * np.exp(-14.0 * t) * fade_in * fade_out).astype(np.float32)
    peak = float(np.max(np.abs(raw_sfx))) or 1.0
    target_peak = 10.0 ** (-19.0 / 20.0)
    return ((raw_sfx / peak) * target_peak).astype(np.float32)


def render_master_sfx_track(
    freeze_events: list[dict[str, Any]],
    sfx_events: list[dict[str, Any]],
    total_duration: float,
    out_wav: Path,
    *,
    sr: int = 48000,
    assets_sfx_dir: Path | None = None,
    include_freeze_thumps: bool = True,
) -> Path:
    """Render a 48kHz stereo PCM WAV mixing subtle freeze sub-thumps and planned meme micro-SFX."""
    total_samples = max(sr, round(max(0.5, float(total_duration)) * sr))
    track = np.zeros(total_samples, dtype=np.float32)

    sfx_times = [float(ev.get("expanded_sec", 0.0)) for ev in (sfx_events or [])]
    if include_freeze_thumps and freeze_events:
        thump = _synth_subtle_freeze_thump(sr=sr)
        for fe in freeze_events:
            fe_t = float(fe.get("expanded_start_sec", 0.0))
            # Avoid muddy double-hit when a meme SFX already fires right on this freeze transition
            if any(abs(fe_t - st) <= 0.25 for st in sfx_times):
                continue
            s_idx = round(fe_t * sr)
            if 0 <= s_idx < total_samples:
                e_idx = min(total_samples, s_idx + len(thump))
                track[s_idx:e_idx] += thump[: e_idx - s_idx]

    cache: dict[str, np.ndarray] = {}
    for ev in sfx_events or []:
        name = normalize_sfx_name(ev.get("sfx"))
        if name == "none":
            continue
        if name not in cache:
            cache[name] = load_or_synth_sfx(name, sr=sr, assets_sfx_dir=assets_sfx_dir)
        buf = cache[name]
        if buf.size == 0:
            continue
        gain_db = float(ev.get("gain_db", 0.0))
        lin_gain = 10.0 ** (gain_db / 20.0) if not math.isclose(gain_db, 0.0) else 1.0
        s_idx = round(float(ev.get("expanded_sec", 0.0)) * sr)
        if 0 <= s_idx < total_samples:
            e_idx = min(total_samples, s_idx + len(buf))
            track[s_idx:e_idx] += buf[: e_idx - s_idx] * lin_gain

    track = np.clip(np.tanh(track * 1.05) * 0.92, -0.95, 0.95)
    stereo = np.stack([track, track], axis=1)
    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return out_wav
