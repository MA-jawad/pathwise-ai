"""Generate a downloadable PDF career report from a ``GuidanceReport``."""

from __future__ import annotations

from pathlib import Path

from fpdf import FPDF
from fpdf.enums import XPos, YPos

from . import APP_NAME
from .guardrails import DISCLAIMER
from .schemas import CRITERIA, GuidanceReport

FONT_DIR = Path(__file__).parent / "assets" / "fonts"
INDIGO = (79, 70, 229)
DARK = (31, 41, 55)
MUTED = (107, 114, 128)
LIGHT_BG = (245, 246, 250)


class _PDF(FPDF):
    def header(self) -> None:
        self.set_font("DejaVu", "B", 9)
        self.set_text_color(*INDIGO)
        self.cell(0, 6, f"{APP_NAME}  |  Career Guidance Report", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_draw_color(*INDIGO)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(4)

    def footer(self) -> None:
        self.set_y(-12)
        self.set_font("DejaVu", "", 8)
        self.set_text_color(*MUTED)
        self.cell(
            0,
            6,
            f"AI-generated educational guidance - verify before acting.   Page {self.page_no()}",
            align="C",
        )


def _setup() -> _PDF:
    pdf = _PDF(format="A4")
    pdf.add_font("DejaVu", "", str(FONT_DIR / "DejaVuSans.ttf"))
    pdf.add_font("DejaVu", "B", str(FONT_DIR / "DejaVuSans-Bold.ttf"))
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.set_margins(16, 14, 16)
    pdf.add_page()
    return pdf


def _h1(pdf: _PDF, text: str) -> None:
    pdf.set_font("DejaVu", "B", 18)
    pdf.set_text_color(*DARK)
    pdf.multi_cell(0, 9, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def _h2(pdf: _PDF, text: str) -> None:
    pdf.ln(3)
    pdf.set_font("DejaVu", "B", 13)
    pdf.set_text_color(*INDIGO)
    pdf.multi_cell(0, 7, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(1)


def _h3(pdf: _PDF, text: str) -> None:
    pdf.set_font("DejaVu", "B", 10.5)
    pdf.set_text_color(*DARK)
    pdf.multi_cell(0, 6, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def _p(pdf: _PDF, text: str, size: float = 10, color: tuple[int, int, int] = DARK) -> None:
    if not text:
        return
    pdf.set_font("DejaVu", "", size)
    pdf.set_text_color(*color)
    pdf.multi_cell(0, 5.2, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(1)


def _bullets(pdf: _PDF, items: list[str], size: float = 10) -> None:
    pdf.set_font("DejaVu", "", size)
    pdf.set_text_color(*DARK)
    for item in items:
        if item:
            pdf.set_x(pdf.l_margin + 3)
            pdf.multi_cell(0, 5.2, f"•  {item}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(1)


def build_pdf(report: GuidanceReport, student_name: str = "") -> bytes:
    pdf = _setup()

    title = f"Career paths for {student_name}" if student_name else "Your career paths"
    _h1(pdf, title)
    _p(pdf, f"Generated on {report.created_at:%d %B %Y, %H:%M} using Tree of Thoughts reasoning.", 9, MUTED)

    _h2(pdf, "Your profile")
    _p(pdf, report.profile_summary)
    prof = report.profile
    _bullets(
        pdf,
        [
            f"Education: {prof.education_level.value} - {prof.field_of_study}",
            f"Favourite subjects: {', '.join(prof.favorite_subjects)}",
            f"What matters to you: {', '.join(prof.work_values)}",
            f"Preferred work style: {prof.work_style}",
        ],
        9.5,
    )
    if report.assumptions:
        _h3(pdf, "Assumptions the AI made")
        _bullets(pdf, report.assumptions, 9.5)

    _h2(pdf, "Your top recommendations")
    for branch in report.selected:
        cand, ev = branch.candidate, branch.evaluation
        plan = report.plans.get(cand.id)
        if pdf.get_y() > 230:
            pdf.add_page()
        pdf.set_fill_color(*LIGHT_BG)
        pdf.set_font("DejaVu", "B", 12)
        pdf.set_text_color(*DARK)
        pdf.multi_cell(0, 8, f"#{branch.rank}  {cand.title}", fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        conf = ev.confidence if ev else "n/a"
        _p(
            pdf,
            f"{cand.cluster}   |   Match score {branch.total_score:.0f}/100   |   Confidence: {conf}",
            9,
            MUTED,
        )

        if ev:
            scores = "   ".join(f"{label}: {getattr(ev, key).score}/10" for key, label in CRITERIA.items())
            _p(pdf, scores, 8.5, MUTED)
        if plan is None:
            _p(pdf, cand.pitch)
            continue
        _p(pdf, plan.why_it_fits)
        if plan.day_in_the_life:
            _h3(pdf, "A day in this career")
            _p(pdf, plan.day_in_the_life)
        _h3(pdf, "Skills to build")
        _bullets(pdf, plan.key_skills_to_build)
        _h3(pdf, "Education paths")
        _bullets(pdf, plan.education_paths)
        _h3(pdf, "Entry-level roles")
        _bullets(pdf, plan.entry_roles)
        if plan.roadmap:
            _h3(pdf, "Your 6-month roadmap")
            for phase in plan.roadmap:
                _p(pdf, f"{phase.period} - {phase.focus}", 10)
                _bullets(pdf, phase.actions, 9.5)
        _h3(pdf, "Free learning resources")
        _bullets(pdf, plan.free_learning_resources)
        if plan.challenges:
            _h3(pdf, "Challenges to prepare for")
            _bullets(pdf, plan.challenges)
        if plan.first_step_this_week:
            _h3(pdf, "Your first step this week")
            _p(pdf, plan.first_step_this_week)
        _p(pdf, plan.outlook_note, 9, MUTED)
        pdf.ln(2)

    if report.comparison_note:
        _h2(pdf, "How the options compare")
        _p(pdf, report.comparison_note)

    if report.pruned:
        _h2(pdf, "Other options the AI considered")
        _bullets(
            pdf,
            [f"{b.candidate.title} ({b.total_score:.0f}/100) - {b.prune_reason}" for b in report.pruned],
            9,
        )

    if report.warnings:
        _h2(pdf, "Notes from the safety checks")
        _bullets(pdf, report.warnings, 9)

    _h2(pdf, "Important")
    _p(pdf, DISCLAIMER, 9, MUTED)
    return bytes(pdf.output())
