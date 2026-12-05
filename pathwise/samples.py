"""Realistic, fictional sample profiles used for demos, tests and evaluation."""

from __future__ import annotations

from .schemas import EducationLevel, StudentProfile

SAMPLE_PROFILES: dict[str, dict] = {
    "Class 12 science student, unsure about engineering": {
        "education_level": EducationLevel.CLASS_12,
        "field_of_study": "Science (PCM)",
        "favorite_subjects": ["Mathematics", "Physics", "Art"],
        "interests": "I like drawing comics, solving logic puzzles and fixing small gadgets at home. "
        "I enjoy explaining maths to my friends. Everyone expects me to do engineering but I'm not sure.",
        "skills": ["Sketching", "Basic Python", "Problem solving"],
        "work_values": ["Creativity", "Continuous learning", "Work-life balance"],
        "work_style": "Working with ideas (creating, designing, researching)",
        "constraints": "Prefer to study in my home state; family can support a 4-year degree.",
        "goals": "Something creative but also technical.",
    },
    "Commerce graduate who likes people and data": {
        "education_level": EducationLevel.UNDERGRAD,
        "field_of_study": "B.Com (final year)",
        "favorite_subjects": ["Economics", "Business Studies", "Statistics"],
        "interests": "I organise college fests, manage the budget for our club and love analysing "
        "cricket stats in Excel. I volunteer to teach kids on weekends.",
        "skills": ["Excel", "Public speaking", "Event management", "Accounting basics"],
        "work_values": ["High earning potential", "Leadership", "Social impact"],
        "work_style": "Working with people (teaching, helping, persuading)",
        "constraints": "Want to start earning within a year; open to relocating to a metro city.",
        "goals": "",
    },
    "Class 10 student who loves nature and hands-on work": {
        "education_level": EducationLevel.CLASS_10,
        "field_of_study": "Class 10 (CBSE)",
        "favorite_subjects": ["Biology", "Geography"],
        "interests": "I help my uncle on his farm, grow plants on our terrace and like repairing "
        "my bicycle. I watch documentaries about climate change and wildlife.",
        "skills": ["Gardening", "Basic repairs"],
        "work_values": ["Social impact", "Independence", "Travel and variety"],
        "work_style": "Working with things (building, repairing, operating)",
        "constraints": "Limited budget for expensive private colleges.",
        "goals": "Want to protect the environment.",
    },
}


def sample_profile(name: str | None = None) -> StudentProfile:
    key = name or next(iter(SAMPLE_PROFILES))
    return StudentProfile.model_validate(SAMPLE_PROFILES[key])
