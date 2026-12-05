import pytest
from pydantic import ValidationError

from pathwise.schemas import WORK_STYLES, CandidateEvaluation, CriterionScore, EducationLevel, StudentProfile


def _base(**overrides):
    data = {
        "education_level": EducationLevel.CLASS_12,
        "field_of_study": "Science",
        "favorite_subjects": ["Maths"],
        "interests": "I enjoy solving puzzles and drawing comics.",
        "work_values": ["Creativity"],
        "work_style": WORK_STYLES[0],
    }
    data.update(overrides)
    return data


def test_valid_profile_builds_prompt_block():
    profile = StudentProfile(**_base())
    block = profile.to_prompt_block()
    assert "Education level: Class 11-12" in block
    assert "Current skills: Not specified" in block


@pytest.mark.parametrize(
    "field, value",
    [
        ("interests", "short"),
        ("favorite_subjects", []),
        ("work_values", []),
        ("work_values", ["Fame"]),
        ("work_style", "Anything"),
        ("field_of_study", ""),
    ],
)
def test_invalid_profiles_are_rejected(field, value):
    with pytest.raises(ValidationError):
        StudentProfile(**_base(**{field: value}))


def test_lists_are_deduplicated_and_trimmed():
    profile = StudentProfile(
        **_base(favorite_subjects=["Maths", " maths ", "Art"], skills=["Excel", "excel"])
    )
    assert profile.favorite_subjects == ["Maths", "Art"]
    assert profile.skills == ["Excel"]


def test_profile_has_no_demographic_fields():
    for forbidden in ("name", "gender", "religion", "caste", "income"):
        assert forbidden not in StudentProfile.model_fields


@pytest.mark.parametrize("raw, expected", [(15, 10), (0, 1), ("7", 7), (6.6, 7), ("bad", 5)])
def test_criterion_score_is_clamped(raw, expected):
    assert CriterionScore(score=raw).score == expected


def test_confidence_is_normalised():
    score = {"score": 5, "reason": "x"}
    ev = CandidateEvaluation(
        id="C1",
        interest_fit=score,
        skill_fit=score,
        values_fit=score,
        accessibility=score,
        market_outlook=score,
        confidence="HIGH",
    )
    assert ev.confidence == "high"
    ev2 = CandidateEvaluation(
        id="C1",
        interest_fit=score,
        skill_fit=score,
        values_fit=score,
        accessibility=score,
        market_outlook=score,
        confidence="very sure",
    )
    assert ev2.confidence == "medium"
