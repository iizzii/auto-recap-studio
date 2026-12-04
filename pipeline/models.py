"""Pydantic v2 domain models for the recap-video pipeline."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

ALLOWED_LICENSES = (
    "public_domain",
    "cc0",
    "cc_by",
    "cc_by_sa",
    "owned",
    "licensed",
)
REJECTED_LICENSE_PREFIXES = (
    "cc_by_nc",
    "cc_by_nd",
    "all_rights_reserved",
    "unknown",
)
MOODS = (
    "hook",
    "funny",
    "tense",
    "emotional",
    "action",
    "cliffhanger",
    "reveal",
    "calm",
)


class Beat(BaseModel):
    """A single narrative beat in the recap script."""

    beat_id: int = Field(ge=1)
    narration: str = Field(min_length=1)
    source_window_start_sec: float = Field(ge=0)
    source_window_end_sec: float = Field(gt=0)
    visual_cue: str = Field(min_length=1)
    mood: Literal[
        "hook",
        "funny",
        "tense",
        "emotional",
        "action",
        "cliffhanger",
        "reveal",
        "calm",
    ]
    kind: Literal["story", "commentary"]
    audio_duration_sec: Optional[float] = None
    audio_frames: Optional[int] = None

    @model_validator(mode="after")
    def end_after_start(self) -> Beat:
        """Ensure the source window end is strictly after the start."""
        if self.source_window_end_sec <= self.source_window_start_sec:
            raise ValueError(
                f"Beat {self.beat_id}: end ({self.source_window_end_sec}) "
                f"must be > start ({self.source_window_start_sec})"
            )
        return self


class Shot(BaseModel):
    """A single video shot mapped to a beat."""

    beat_id: int = Field(ge=1)
    shot_index: int = Field(ge=0)
    src_start_sec: float = Field(ge=0)
    src_end_sec: float = Field(gt=0)
    speed_factor: float = Field(ge=0.5, le=2.0)
    frames: int = Field(ge=1)
    match_score: Optional[float] = None
    flag: Optional[Literal["low_match", "motion_only", "manual"]] = None


class ProjectManifest(BaseModel):
    """Top-level manifest describing a recap video project."""

    schema_version: int = 1
    project_slug: str = Field(pattern=r"^[a-z0-9_]{3,40}$")
    style: Literal["commentary", "recap"]
    part_number: int = Field(ge=0, le=10)
    title: str = Field(max_length=75)
    banner_text: str
    description: str
    hashtags: list[str] = Field(min_length=1)
    source_title: str
    attribution_block: str = ""
    beats: list[Beat] = Field(min_length=1)
    shots: list[Shot] = Field(default_factory=list)

    @field_validator("banner_text")
    @classmethod
    def banner_word_count(cls, v: str) -> str:
        """Banner text must be 3-6 words."""
        words = v.split()
        if not (3 <= len(words) <= 6):
            raise ValueError(
                f"banner_text must be 3-6 words, got {len(words)}"
            )
        return v


class RightsRecord(BaseModel):
    """Copyright / license record for the source material."""

    work_title: str = Field(min_length=1)
    creator: str = Field(min_length=1)
    year: int
    license: Literal[
        "public_domain", "cc0", "cc_by", "cc_by_sa", "owned", "licensed"
    ]
    license_url: Optional[str] = None
    source_page_url: str = Field(min_length=1)
    commercial_use_allowed: bool
    derivatives_allowed: bool
    attribution_text: Optional[str] = None
    pd_basis: Optional[str] = None
    pd_verified_by_human: bool = False
    license_document_url: Optional[str] = None
    owner_statement: Optional[str] = None
    soundtrack_rights_note: Optional[str] = None
    exclude_head_sec: Optional[float] = None
    exclude_tail_sec: Optional[float] = None
    mute_source_audio: bool = False
    verified_by: str = Field(min_length=1)
    verified_on: str = Field(min_length=1)


class ApprovalRecord(BaseModel):
    """Human approval gate for a project."""

    approved: bool = False
    approved_by: Optional[str] = None
    approved_on: Optional[str] = None


class QueueItem(BaseModel):
    """A single item in the processing queue."""

    slug: str = Field(pattern=r"^[a-z0-9_]{3,40}$")
    video_source_url: str
    srt_source_url: Optional[str] = None
    style: Literal["commentary", "recap"] = "commentary"
    split_part: int = Field(ge=0, le=10, default=0)
    max_duration: int = 175
    publish_target: str = "all_private"
    auto_approve: bool = False
    status: Literal["pending", "done", "failed", "deferred", "awaiting_pd_verification"] = "pending"
    error: Optional[str] = None
    completed_on: Optional[str] = None


class QueueFile(BaseModel):
    """Container for the full processing queue."""

    schema_version: int = 1
    items: list[QueueItem] = Field(default_factory=list)


class RunReport(BaseModel):
    """Post-run report written by the orchestrator."""

    slug: str
    status: Literal["success", "partial", "failed"]
    exit_code: int = 0
    stages_completed: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    duration_sec: Optional[float] = None
    source_sha256: Optional[str] = None
    output_files: list[str] = Field(default_factory=list)
    publish_results: dict = Field(default_factory=dict)
    deinterlace_applied: bool = False
    bgm_mood: Optional[str] = None
    bleeped_words: list[dict] = Field(default_factory=list)
    max_raw_drift_sec: float = 0.0
    max_silent_gap_sec: float = 0.0
    freeze_sfx_timestamps: list[float] = Field(default_factory=list)


class PlatformStatus(BaseModel):
    """Publish status for a single platform."""

    published: bool = False
    url: Optional[str] = None
    published_at: Optional[str] = None
    privacy: Optional[str] = None


class HistoryRecord(BaseModel):
    """One entry in the published-history ledger."""

    slug: str
    work_title: str
    normalized_title: str
    source_id: str = ""
    source_url: str = ""
    source_sha256: str = ""
    status: Literal["rendered", "published_partial", "published_all", "queued", "awaiting_pd_verification"] = "rendered"
    platforms: dict[str, PlatformStatus] = Field(
        default_factory=lambda: {
            "youtube": PlatformStatus(),
            "instagram": PlatformStatus(),
        }
    )
    created_at: str = ""
    updated_at: str = ""


class PublishedHistory(BaseModel):
    """Root model for published_history.json."""

    schema_version: int = 1
    records: list[HistoryRecord] = Field(default_factory=list)


class CharacterEntry(BaseModel):
    name: str
    short_role: str


class SeriesPartPlan(BaseModel):
    part_number: int = Field(..., ge=1)
    total_parts: int = Field(..., ge=1)
    window_start_sec: float = Field(..., ge=0.0)
    window_end_sec: float = Field(..., gt=0.0)
    arc_goal: str
    previous_cliffhanger: str = ""
    ending_hook: str
    forbidden_future_spoiler: str = ""


class SeriesBlueprint(BaseModel):
    base_slug: str
    work_title: str
    total_parts: int
    characters: list[CharacterEntry] = Field(default_factory=list)
    parts: list[SeriesPartPlan]


class CalendarSlot(BaseModel):
    day_number: int = Field(..., ge=1, le=365)
    slot_id: str
    base_slug: str
    work_title: str
    year: Optional[int] = None
    part_number: int = Field(..., ge=1)
    total_parts: int = Field(..., ge=1)
    source_provider: str
    runner_target: Literal["github_actions", "personal_mac"] = "github_actions"
    license: Literal["cc0", "cc_by", "cc_by_sa", "public_domain"]
    license_url: str
    source_page_url: str
    video_url: str
    srt_url: Optional[str] = None
    attribution_text: str
    duration_sec: float
    likes: int = 0
    views: int = 0
    editorial_score: float = Field(..., ge=0.0, le=100.0)
    viral_hook_angle: str
    exclude_head_sec: Optional[float] = None
    pd_verified_by_human: bool = False
    artifact_run_id: Optional[int] = None
    artifact_name: Optional[str] = None
    status: Literal["scheduled", "rendered", "published", "skipped", "awaiting_pd_verification"] = "scheduled"


class ReleaseCalendar365(BaseModel):
    schema_version: int = 1
    generated_at: str
    total_slots: int
    slots: list[CalendarSlot]


HostEmotion = Literal[
    "neutral", "laughing", "shocked", "horrified",
    "smug", "hyped", "sad", "facepalm", "disgusted", "suspicious"
]
MovieGenre = Literal["comedy", "horror_comedy", "action_scifi", "emotional_drama"]


class SceneSegment(BaseModel):
    """A single intact chronological scene block selected by the 3-Act Director."""

    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., gt=0.0)
    why_kept: str

    @model_validator(mode="after")
    def _validate_bounds(self) -> SceneSegment:
        if self.end_sec <= self.start_sec:
            raise ValueError(
                f"SceneSegment end_sec ({self.end_sec}) must be > start_sec ({self.start_sec})"
            )
        return self


class ActChapterPlan(BaseModel):
    """One condensed Act chapter made of 3-6 intact chronological scene blocks."""

    part_number: int = Field(..., ge=1)
    total_parts: int = Field(..., ge=1)
    top_headline: str
    act_goal: str
    segments: list[SceneSegment]
    cliffhanger_summary: str


class ThreeActSeriesPlan(BaseModel):
    """Complete multi-part Director's Cut condensed series plan."""

    base_slug: str
    work_title: str
    genre: MovieGenre
    total_parts: int
    parts: list[ActChapterPlan]


class ChapterSlice(BaseModel):
    part_number: int = Field(..., ge=1)
    total_parts: int = Field(..., ge=1)
    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., gt=0.0)
    duration_sec: float = Field(..., gt=0.0)
    top_headline: str = ""


class CommentaryCue(BaseModel):
    cue_id: int = Field(..., ge=1)
    start_sec: float = Field(..., ge=0.0)
    max_duration_sec: float = Field(..., gt=0.5)
    text: str
    emphasis_word: str = ""
    emotion: HostEmotion
    pause_emotion: HostEmotion = "neutral"
    freeze_frame: bool = False
    freeze_duration_sec: float = 0.0
    visual_event_sec: Optional[float] = None
    visual_event_end_sec: Optional[float] = None
    sfx: str = "none"

    @model_validator(mode="after")
    def _validate_freeze(self) -> CommentaryCue:
        if not self.freeze_frame:
            self.freeze_duration_sec = 0.0
        elif self.freeze_duration_sec <= 0.0:
            self.freeze_duration_sec = 2.0
        if (
            self.visual_event_sec is not None
            and self.visual_event_end_sec is not None
            and self.visual_event_end_sec < self.visual_event_sec
        ):
            self.visual_event_end_sec = self.visual_event_sec
        return self


class ScriptBeat(BaseModel):
    """Structured timed beat representing either Kiko commentary speech or a mandatory silent reaction window."""

    type: Literal["speech", "silence"]
    text: Optional[str] = None
    duration: Optional[float] = None
    clip_start: float = Field(..., ge=0.0)
    clip_end: float = Field(..., ge=0.0)
    kiko_pose: str = "neutral"
    sfx: Optional[str] = None

    @model_validator(mode="after")
    def _validate_beat(self) -> ScriptBeat:
        if self.clip_end < self.clip_start:
            self.clip_end = self.clip_start
        if self.type == "silence":
            if self.duration is None or self.duration <= 0.0:
                self.duration = round(max(1.5, self.clip_end - self.clip_start), 2)
            self.text = None
        else:
            self.text = str(self.text or "").strip()
        if self.sfx is not None and str(self.sfx).strip().lower() in {"", "none", "null"}:
            self.sfx = None
        return self


class ChapterCommentaryScript(BaseModel):
    part_number: int = 1
    genre: MovieGenre
    voice_name: str
    voice_rate: str
    chapter_title: str
    top_headline: str = ""
    mid_cta: str = ""
    end_cta: str = ""
    cliffhanger_summary: str = ""
    cues: list[CommentaryCue]
    beats: list[ScriptBeat] = Field(default_factory=list)


ActiveHookEmotion = Literal[
    "shocked", "hyped", "smug", "horrified", "laughing", "suspicious"
]
NarrativeRole = Literal[
    "hook_flash_forward",
    "setup",
    "inciting_incident",
    "rising_action",
    "turning_point_cliffhanger",
    "climax",
    "resolution_payoff",
]


class ContentBounds(BaseModel):
    """Hard narrative content boundaries excluding opening logos/title cards and closing credit rolls."""

    video_duration_sec: float = Field(..., gt=0.0)
    story_start_sec: float = Field(..., ge=0.0)
    story_end_sec: float = Field(..., gt=0.0)
    credits_start_sec: Optional[float] = None
    has_post_credits_scene: bool = False
    post_credits_range: Optional[tuple[float, float]] = None
    detection_method: str = "visual_plus_vlm"
    signals: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_bounds(self) -> ContentBounds:
        self.story_start_sec = max(0.0, min(self.story_start_sec, max(0.0, self.video_duration_sec - 5.0)))
        self.story_end_sec = max(self.story_start_sec + 5.0, min(self.story_end_sec, self.video_duration_sec))
        if self.credits_start_sec is not None and self.credits_start_sec > self.story_start_sec + 5.0:
            self.story_end_sec = min(self.story_end_sec, self.credits_start_sec)
        return self


class SceneEntry(BaseModel):
    """One dense chronological visual+dialogue scene inside [story_start_sec, story_end_sec]."""

    scene_id: int = Field(..., ge=1)
    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., gt=0.0)
    summary: str = ""
    characters: list[str] = Field(default_factory=list)
    action_intensity: float = Field(default=5.0, ge=0.0, le=10.0)
    funny_score: float = Field(default=0.0, ge=0.0, le=10.0)
    audio_energy_score: float = Field(default=5.0, ge=0.0, le=10.0)
    mean_luma: float = Field(default=100.0, ge=0.0, le=255.0)
    motion_score: float = Field(default=5.0, ge=0.0)
    is_filler: bool = False
    matched_crux_ids: list[int] = Field(default_factory=list)
    dialogue_excerpt: str = ""


CruxCategory = Literal[
    "setup",
    "antagonist_mischief",
    "inciting_offense",
    "emotional_turn",
    "preparation_setup",
    "villain_defeat",
    "comedy_gag",
    "action_setpiece",
    "twist_reveal",
    "climax",
    "resolution_payoff",
    "post_credits_gag",
]

CharacterRoleType = Literal[
    "protagonist",
    "antagonist",
    "sidekick",
    "victim",
    "catalyst",
    "supporting",
]


class CharacterProfile(BaseModel):
    """Structured character dossier ensuring EVERY antagonist's fate & arc is tracked individually."""

    name: str = Field(..., min_length=1)
    role: CharacterRoleType = "supporting"
    visual_traits: str = ""
    arc_summary: str = ""
    must_show_fate: bool = False


class CruxMoment(BaseModel):
    """An irreplaceable plot beat, twist, funny gag, prep montage, or individual villain defeat."""

    crux_id: int = Field(..., ge=1)
    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., gt=0.0)
    category: CruxCategory = "action_setpiece"
    title: str = Field(..., min_length=2)
    what_happens: str = Field(..., min_length=4)
    characters_involved: list[str] = Field(default_factory=list)
    cause: str = ""
    effect: str = ""
    peak_moment_sec: float = Field(..., ge=0.0)
    importance_score: int = Field(default=7, ge=1, le=10)
    funny_score: int = Field(default=5, ge=1, le=10)
    action_score: int = Field(default=5, ge=1, le=10)
    must_include: bool = True
    recommended_min_sec: float = Field(default=4.0, ge=2.0, le=20.0)

    @model_validator(mode="after")
    def _validate_window(self) -> CruxMoment:
        if self.end_sec <= self.start_sec:
            self.end_sec = round(self.start_sec + 3.5, 2)
        if self.peak_moment_sec < self.start_sec or self.peak_moment_sec > self.end_sec:
            self.peak_moment_sec = round(0.5 * (self.start_sec + self.end_sec), 2)
        return self


class StoryAnalysis(BaseModel):
    """Deep full-movie narrative comprehension output built by watching native video+audio chunks."""

    base_slug: str
    work_title: str
    genre: MovieGenre = "comedy"
    content_bounds: ContentBounds
    is_dialogue_free: bool = False
    complete_plot_summary: str
    logline: str
    characters: list[CharacterProfile] = Field(default_factory=list)
    crux_moments: list[CruxMoment] = Field(default_factory=list)
    causal_chain: list[str] = Field(default_factory=list)
    main_twists: list[str] = Field(default_factory=list)
    antagonist_count: int = Field(default=0, ge=0)
    recommended_parts: int = Field(default=2, ge=1, le=4)
    recommended_part_target_sec: float = Field(default=76.0, ge=35.0, le=120.0)
    raw_beat_log: list[SceneEntry] = Field(default_factory=list)
    analysis_method: str = "native_video_chunks"


class ScoredScene(BaseModel):
    """Multimodal-scored shot/scene combining PySceneDetect cuts, motion, audio impact spikes & story crux scores."""

    scene_id: int = Field(..., ge=1)
    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., gt=0.0)
    duration_sec: float = Field(..., gt=0.0)
    mean_luma: float = Field(default=100.0, ge=0.0, le=255.0)
    motion_score: float = Field(default=5.0, ge=0.0)
    peak_motion_sec: float = Field(default=0.0, ge=0.0)
    audio_peak_db: float = -24.0
    audio_energy_score: float = Field(default=5.0, ge=0.0, le=10.0)
    peak_audio_sec: float = Field(default=0.0, ge=0.0)
    funny_score: float = Field(default=0.0, ge=0.0, le=10.0)
    action_score: float = Field(default=0.0, ge=0.0, le=10.0)
    story_importance: float = Field(default=0.0, ge=0.0, le=10.0)
    composite_score: float = Field(default=0.0, ge=0.0, le=10.0)
    is_filler: bool = False
    matched_crux_ids: list[int] = Field(default_factory=list)
    best_window_start_sec: float = Field(default=0.0, ge=0.0)
    best_window_end_sec: float = Field(default=0.0, ge=0.0)
    summary: str = ""
    characters: list[str] = Field(default_factory=list)
    dialogue_excerpt: str = ""


class SceneAnalysisReport(BaseModel):
    """Output of pipeline.scene_analyzer pinning exact highlight windows & tagging dead filler B-roll."""

    base_slug: str
    scene_cuts_sec: list[float] = Field(default_factory=list)
    scenes: list[ScoredScene] = Field(default_factory=list)
    top_funny_scene_ids: list[int] = Field(default_factory=list)
    top_action_scene_ids: list[int] = Field(default_factory=list)
    filler_scene_ids: list[int] = Field(default_factory=list)
    crux_refined_windows: dict[str, tuple[float, float]] = Field(default_factory=dict)


class KikoViralHook(BaseModel):
    """Mandatory 0.0s scroll-stopping viral hook from Kiko over a high-impact flash-forward clip."""

    hook_text: str = Field(..., min_length=6)
    hook_visual_clip_start: float = Field(..., ge=0.0)
    hook_visual_clip_end: float = Field(..., gt=0.0)
    kiko_emotion_state: ActiveHookEmotion = "shocked"
    hook_duration_sec: float = Field(default=2.4, ge=1.2, le=3.5)

    @field_validator("kiko_emotion_state", mode="before")
    @classmethod
    def _normalize_emotion(cls, v: object) -> str:
        raw = str(v or "shocked").strip().lower()
        alias_map = {
            "smirk": "smug",
            "scheming": "suspicious",
            "excited": "hyped",
            "hype": "hyped",
            "surprised": "shocked",
            "scared": "horrified",
            "angry": "shocked",
            "amused": "laughing",
        }
        mapped = alias_map.get(raw, raw)
        if mapped not in ("shocked", "hyped", "smug", "horrified", "laughing", "suspicious"):
            return "shocked"
        return mapped


class StoryBeatRole(BaseModel):
    """A mandatory structural plot beat in the full-movie StoryBlueprint."""

    role: NarrativeRole
    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., gt=0.0)
    description: str = Field(..., min_length=3)
    emotional_tone: str = "tense"
    is_mandatory: bool = True


class PlannedClip(BaseModel):
    """One tightly-trimmed chronological clip selected to serve a StoryBlueprint beat."""

    clip_id: int = Field(..., ge=1)
    role: NarrativeRole
    src_start_sec: float = Field(..., ge=0.0)
    src_end_sec: float = Field(..., gt=0.0)
    visual_description: str = ""
    story_purpose: str = ""
    allow_impact_pause: bool = False
    crux_ids: list[int] = Field(default_factory=list)
    peak_moment_sec: Optional[float] = None
    funny_score: float = Field(default=0.0, ge=0.0, le=10.0)
    action_score: float = Field(default=0.0, ge=0.0, le=10.0)

    @model_validator(mode="after")
    def _validate_clip(self) -> PlannedClip:
        if self.src_end_sec <= self.src_start_sec:
            self.src_end_sec = round(self.src_start_sec + 2.5, 2)
        return self


class PartBlueprintPlan(BaseModel):
    """Unified multi-part continuity manifest entry for one Short episode."""

    part_number: int = Field(..., ge=1)
    total_parts: int = Field(..., ge=1)
    top_headline: str
    act_goal: str
    kiko_viral_hook: KikoViralHook
    ordered_clips: list[PlannedClip] = Field(min_length=1)
    cliffhanger_or_payoff_summary: str = ""
    verified_callout_badge: Optional[str] = None
    callout_trigger_role: NarrativeRole = "inciting_incident"


class StoryBlueprint(BaseModel):
    """Full-movie grounded narrative blueprint extracted BEFORE any clip cutting or scriptwriting."""

    base_slug: str
    work_title: str
    genre: MovieGenre
    content_bounds: ContentBounds
    logline: str
    complete_plot_summary: str = ""
    characters: list[str] = Field(default_factory=list)
    scene_log: list[SceneEntry] = Field(default_factory=list)
    crux_moments: list[CruxMoment] = Field(default_factory=list)
    causal_chain: list[str] = Field(default_factory=list)
    main_twists: list[str] = Field(default_factory=list)
    recommended_parts: Optional[int] = None
    must_include_coverage_pct: float = Field(default=100.0, ge=0.0, le=100.0)
    setup: StoryBeatRole
    inciting_incident: StoryBeatRole
    rising_action: list[StoryBeatRole] = Field(default_factory=list)
    turning_point_cliffhanger: StoryBeatRole
    climax: StoryBeatRole
    resolution_payoff: StoryBeatRole
    part_plans: list[PartBlueprintPlan] = Field(min_length=1)


class QACriticResult(BaseModel):
    """Structured result from qa_validator pre-render and post-render checks."""

    passed: bool
    failures: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    checks: dict = Field(default_factory=dict)
    hallucinated_cues: list[dict] = Field(default_factory=list)
