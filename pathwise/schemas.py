"""Typed data models for every input and output in the system.

Using Pydantic for LLM outputs means a malformed or incomplete model response is
caught immediately (and retried) instead of silently breaking the UI.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# ---------------------------------------------------------------------------
# Student input
# ---------------------------------------------------------------------------


class EducationLevel(str, Enum):
    CLASS_10 = "Class 10"
    CLASS_12 = "Class 11-12"
    UNDERGRAD = "Undergraduate"
    POSTGRAD = "Postgraduate"
    GRADUATE = "Graduated / Working"


WORK_VALUES: list[str] = [
    "High earning potential",
    "Job stability",
    "Creativity",
    "Helping others",
    "Work-life balance",
    "Leadership",
    "Independence",
    "Social impact",
    "Continuous learning",
    "Travel and variety",
]

WORK_STYLES: list[str] = [
    "Working with people (teaching, helping, persuading)",
    "Working with data (analysing, organising, calculating)",
    "Working with things (building, repairing, operating)",
    "Working with ideas (creating, designing, researching)",
]


def _clean_list(items: list[str], max_item_len: int = 40) -> list[str]:
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in items:
        value = " ".join(str(item).split())[:max_item_len]
        key = value.lower()
        if value and key not in seen:
            seen.add(key)
            cleaned.append(value)
    return cleaned


class StudentProfile(BaseModel):
    """Everything the student tells us. Deliberately excludes name, gender,
    religion, caste and family income: they are not needed to recommend careers
    and collecting them would invite biased recommendations."""

    model_config = ConfigDict(str_strip_whitespace=True)

    education_level: EducationLevel
    field_of_study: str = Field(min_length=2, max_length=80)
    favorite_subjects: list[str] = Field(min_length=1, max_length=8)
    interests: str = Field(min_length=15, max_length=600)
    skills: list[str] = Field(default_factory=list, max_length=12)
    work_values: list[str] = Field(min_length=1, max_length=4)
    work_style: str
    constraints: str = Field(default="", max_length=400)
    goals: str = Field(default="", max_length=400)
    location: str = Field(default="India", max_length=60)

    @field_validator("favorite_subjects", "skills")
    @classmethod
    def _dedupe(cls, v: list[str]) -> list[str]:
        return _clean_list(v)

    @field_validator("work_values")
    @classmethod
    def _valid_values(cls, v: list[str]) -> list[str]:
        bad = [x for x in v if x not in WORK_VALUES]
        if bad:
            raise ValueError(f"Unknown work values: {bad}")
        return v

    @field_validator("work_style")
    @classmethod
    def _valid_style(cls, v: str) -> str:
        if v not in WORK_STYLES:
            raise ValueError("Choose one of the listed work styles.")
        return v

    def to_prompt_block(self) -> str:
        """Render the profile as a compact, clearly labelled block for prompts."""
        lines = [
            f"Education level: {self.education_level.value}",
            f"Field / stream: {self.field_of_study}",
            f"Favourite subjects: {', '.join(self.favorite_subjects)}",
            f"Interests and activities: {self.interests}",
            f"Current skills: {', '.join(self.skills) if self.skills else 'Not specified'}",
            f"What matters most at work: {', '.join(self.work_values)}",
            f"Preferred work style: {self.work_style}",
            f"Constraints: {self.constraints or 'None stated'}",
            f"Own goals or ideas: {self.goals or 'None stated'}",
            f"Country: {self.location}",
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# LLM output models (lenient: ignore unexpected keys)
# ---------------------------------------------------------------------------


class _LLMModel(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)


class CareerCandidate(_LLMModel):
    id: str
    title: str
    cluster: str
    pitch: str = ""


class GenerationResult(_LLMModel):
    """Tree of Thoughts step 1: generate diverse candidate branches."""

    status: Literal["ok", "needs_clarification"] = "ok"
    profile_summary: str = ""
    assumptions: list[str] = Field(default_factory=list)
    clarifying_questions: list[str] = Field(default_factory=list)
    candidates: list[CareerCandidate] = Field(default_factory=list)


class CriterionScore(_LLMModel):
    score: int
    reason: str = ""

    @field_validator("score", mode="before")
    @classmethod
    def _clamp(cls, v: object) -> int:
        try:
            value = round(float(v))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            value = 5
        return max(1, min(10, value))


CRITERIA: dict[str, str] = {
    "interest_fit": "Interest fit",
    "skill_fit": "Skill fit",
    "values_fit": "Values fit",
    "accessibility": "Accessibility",
    "market_outlook": "Market outlook",
}


class CandidateEvaluation(_LLMModel):
    """Tree of Thoughts step 2: evaluate one branch against explicit criteria."""

    id: str
    interest_fit: CriterionScore
    skill_fit: CriterionScore
    values_fit: CriterionScore
    accessibility: CriterionScore
    market_outlook: CriterionScore
    confidence: Literal["low", "medium", "high"] = "medium"
    main_concern: str = ""

    @field_validator("confidence", mode="before")
    @classmethod
    def _lower(cls, v: object) -> str:
        value = str(v).strip().lower()
        return value if value in {"low", "medium", "high"} else "medium"


class EvaluationResult(_LLMModel):
    evaluations: list[CandidateEvaluation]


class RoadmapPhase(_LLMModel):
    period: str
    focus: str
    actions: list[str] = Field(default_factory=list)


class CareerPlan(_LLMModel):
    """Tree of Thoughts step 4: expand a surviving branch into a full plan."""

    id: str
    why_it_fits: str
    day_in_the_life: str = ""
    key_skills_to_build: list[str] = Field(default_factory=list)
    education_paths: list[str] = Field(default_factory=list)
    entry_roles: list[str] = Field(default_factory=list)
    roadmap: list[RoadmapPhase] = Field(default_factory=list)
    free_learning_resources: list[str] = Field(default_factory=list)
    challenges: list[str] = Field(default_factory=list)
    first_step_this_week: str = ""
    outlook_note: str = ""


class ExpansionResult(_LLMModel):
    plans: list[CareerPlan]
    comparison_note: str = ""


class BaselineRecommendation(_LLMModel):
    career: str
    reason: str = ""


class BaselineOutput(_LLMModel):
    recommendations: list[BaselineRecommendation] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Engine results (assembled by deterministic code, not by the LLM)
# ---------------------------------------------------------------------------


class CallTrace(BaseModel):
    stage: str
    provider: str
    model: str
    latency_s: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    attempts: int = 1


class ScoredBranch(BaseModel):
    candidate: CareerCandidate
    evaluation: CandidateEvaluation | None = None
    total_score: float = 0.0  # weighted, 0-100
    status: Literal["selected", "pruned"] = "pruned"
    prune_reason: str = ""
    rank: int = 0


class GuidanceReport(BaseModel):
    status: Literal["ok", "needs_clarification"] = "ok"
    profile: StudentProfile
    profile_summary: str = ""
    assumptions: list[str] = Field(default_factory=list)
    clarifying_questions: list[str] = Field(default_factory=list)
    branches: list[ScoredBranch] = Field(default_factory=list)
    plans: dict[str, CareerPlan] = Field(default_factory=dict)
    comparison_note: str = ""
    warnings: list[str] = Field(default_factory=list)
    traces: list[CallTrace] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.now)

    @property
    def selected(self) -> list[ScoredBranch]:
        return sorted((b for b in self.branches if b.status == "selected"), key=lambda b: b.rank)

    @property
    def pruned(self) -> list[ScoredBranch]:
        return sorted((b for b in self.branches if b.status == "pruned"), key=lambda b: -b.total_score)

    @property
    def total_tokens(self) -> int:
        return sum(t.prompt_tokens + t.completion_tokens for t in self.traces)

    @property
    def total_latency(self) -> float:
        return round(sum(t.latency_s for t in self.traces), 1)


class BaselineReport(BaseModel):
    output: BaselineOutput
    traces: list[CallTrace] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
