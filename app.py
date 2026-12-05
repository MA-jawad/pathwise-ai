"""PathWise AI - Streamlit front end.

Run locally:  streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st
from pydantic import ValidationError

from pathwise import APP_NAME, __version__
from pathwise.config import get_settings
from pathwise.factory import build_advisor
from pathwise.guardrails import DISCLAIMER, GuardrailBlocked
from pathwise.llm import LLMError
from pathwise.prompts import all_prompts_for_display
from pathwise.report_pdf import build_pdf
from pathwise.samples import SAMPLE_PROFILES
from pathwise.schemas import (
    CRITERIA,
    WORK_STYLES,
    WORK_VALUES,
    BaselineReport,
    EducationLevel,
    GuidanceReport,
    StudentProfile,
)
from pathwise.tot_engine import compare_reports
from pathwise.visuals import criteria_heatmap, pipeline_dot, score_bar_chart, tot_tree_dot

st.set_page_config(page_title=f"{APP_NAME} - Career Guidance", page_icon="🧭", layout="wide")

st.markdown(
    """
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.pw-hero h1 {margin-bottom: 0.2rem;}
.pw-hero p {color: #6B7280; font-size: 1.05rem; margin-top: 0;}
.pw-rank {display:inline-block; background:#4F46E5; color:white; border-radius:999px;
          padding:2px 10px; font-size:0.8rem; font-weight:600;}
.pw-cluster {display:inline-block; background:#EEF2FF; color:#3730A3; border-radius:6px;
          padding:2px 8px; font-size:0.78rem; margin-left:6px;}
.pw-muted {color:#6B7280; font-size:0.85rem;}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------


@st.cache_resource
def get_advisor():
    return build_advisor()


advisor, IS_DEMO = get_advisor()
SETTINGS = get_settings()

FIELD_DEFAULTS = {
    "f_name": "",
    "f_edu": EducationLevel.CLASS_12.value,
    "f_field": "",
    "f_subjects": "",
    "f_interests": "",
    "f_skills": "",
    "f_values": [],
    "f_style": WORK_STYLES[3],
    "f_constraints": "",
    "f_goals": "",
    "f_confirm": False,
}
for key, value in FIELD_DEFAULTS.items():
    st.session_state.setdefault(key, value)
for key in ("report", "baseline", "profile", "blocked"):
    st.session_state.setdefault(key, None)


def load_sample(name: str) -> None:
    data = SAMPLE_PROFILES[name]
    st.session_state.update(
        f_edu=data["education_level"].value,
        f_field=data["field_of_study"],
        f_subjects=", ".join(data["favorite_subjects"]),
        f_interests=data["interests"],
        f_skills=", ".join(data["skills"]),
        f_values=data["work_values"],
        f_style=data["work_style"],
        f_constraints=data["constraints"],
        f_goals=data["goals"],
        f_confirm=False,
    )


def split_list(text: str) -> list[str]:
    return [x.strip() for x in text.replace("\n", ",").split(",") if x.strip()]


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown(f"### 🧭 {APP_NAME}")
    st.caption(f"AI Career Guidance Assistant · v{__version__}")
    st.divider()
    st.markdown("**AI engine**")
    if IS_DEMO:
        st.warning("Demo mode: replaying recorded AI responses (no API key configured).")
    else:
        names = " → ".join(f"{p.name} `{p.model}`" for p in SETTINGS.providers)
        st.markdown(f"Provider chain: {names}")
    st.markdown(
        f"**Reasoning:** Tree of Thoughts  \n"
        f"{SETTINGS.num_branches} branches → 5 criteria → top {SETTINGS.keep_top} diverse → roadmaps"
    )
    st.divider()
    st.markdown("**Privacy**")
    st.caption(
        "Your name stays on your device and only appears on your PDF. Phone numbers, emails and ID numbers are "
        "removed before analysis. Gender, religion and caste are never used."
    )
    st.divider()
    st.caption(DISCLAIMER)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown(
    f"""<div class="pw-hero"><h1>🧭 {APP_NAME}</h1>
<p>Explore career paths that fit <b>you</b>. The AI explores several options, scores each one on clear criteria,
and keeps the best ones from different fields, so you see real choices instead of one answer.</p></div>""",
    unsafe_allow_html=True,
)

tab_advisor, tab_compare, tab_how = st.tabs(
    ["Career advisor", "Baseline vs Tree of Thoughts", "How it works"]
)

# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------


def render_blocked(blocked: GuardrailBlocked) -> None:
    kind = blocked.check.block_kind
    if kind == "crisis":
        st.error("💙 **Before we talk about careers, we care about how you're doing.**")
        st.markdown(blocked.check.message)
        st.caption("Career guidance has been paused. You can come back any time.")
    elif kind in {"injection", "unsupported"}:
        st.warning(f"🛡️ {blocked.check.message}")
    else:
        st.info(f"✏️ {blocked.check.message}")


SHORT_CRITERIA = {
    "interest_fit": "Interest",
    "skill_fit": "Skill",
    "values_fit": "Values",
    "accessibility": "Access",
    "market_outlook": "Market",
}


def render_report(report: GuidanceReport, student_name: str) -> None:
    if report.status == "needs_clarification":
        st.info("🤔 **We need a little more information to suggest careers responsibly.**")
        for q in report.clarifying_questions:
            st.markdown(f"- {q}")
        st.caption("Add these details to your profile above and run again.")
        return

    for note in report.warnings:
        st.info(note, icon="ℹ️")

    st.subheader("Your profile, as the AI understood it")
    st.markdown(report.profile_summary)
    if report.assumptions:
        with st.expander("Assumptions the AI made (check these)"):
            for a in report.assumptions:
                st.markdown(f"- {a}")

    st.subheader(f"Your top {len(report.selected)} career paths")
    cols = st.columns(len(report.selected))
    for col, branch in zip(cols, report.selected, strict=False):
        plan = report.plans.get(branch.candidate.id)
        ev = branch.evaluation
        with col, st.container(border=True):
            st.markdown(
                f'<span class="pw-rank">#{branch.rank}</span><span class="pw-cluster">{branch.candidate.cluster}</span>',
                unsafe_allow_html=True,
            )
            st.markdown(f"#### {branch.candidate.title}")
            st.progress(
                min(branch.total_score / 100, 1.0), text=f"Match score **{branch.total_score:.0f}/100**"
            )
            st.caption(f"AI confidence: **{ev.confidence if ev else 'n/a'}**")
            st.markdown(plan.why_it_fits if plan else branch.candidate.pitch)
            if plan and plan.first_step_this_week:
                st.success(f"**This week:** {plan.first_step_this_week}")

    st.subheader("How the AI decided - Tree of Thoughts")
    st.caption(
        f"The AI explored {len(report.branches)} career branches, scored each on 5 criteria, then kept the "
        f"highest-scoring options from different career fields. Pruned branches are shown in grey."
    )
    st.graphviz_chart(tot_tree_dot(report), width="content")
    c1, c2 = st.columns([1, 1.25])
    c1.plotly_chart(score_bar_chart(report), width="stretch")
    c2.plotly_chart(criteria_heatmap(report), width="stretch")

    weights = SETTINGS.criteria_weights
    rows = []
    for b in sorted(report.branches, key=lambda x: -x.total_score):
        row = {"Career": b.candidate.title, "Field": b.candidate.cluster}
        for key, label in SHORT_CRITERIA.items():
            row[label] = getattr(b.evaluation, key).score if b.evaluation else None
        row["Total /100"] = round(b.total_score, 1)
        row["Decision"] = "✅ Selected" if b.status == "selected" else "✂️ Pruned"
        row["Reason"] = b.prune_reason or "Top-ranked in its field"
        rows.append(row)
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
        column_config={
            "Career": st.column_config.TextColumn(width="medium"),
            "Field": st.column_config.TextColumn(width="small"),
            "Reason": st.column_config.TextColumn(width="large"),
        },
    )
    st.caption(
        "Interest = interest fit, Skill = skill fit, Values = values fit, Access = accessibility, "
        "Market = market outlook (each 1-10). Weights: "
        + ", ".join(f"{CRITERIA[k]} {int(v * 100)}%" for k, v in weights.items())
        + ". The model gives the scores; the weighted total and the pruning are calculated by code."
    )

    st.subheader("Detailed roadmaps")
    tabs = st.tabs([f"#{b.rank} {b.candidate.title}" for b in report.selected])
    for tab, branch in zip(tabs, report.selected, strict=False):
        plan = report.plans.get(branch.candidate.id)
        with tab:
            if plan is None:
                st.warning("A detailed roadmap was not generated for this option. Please run again.")
                continue
            st.markdown(f"**Why it fits you:** {plan.why_it_fits}")
            if plan.day_in_the_life:
                st.markdown(f"**A typical day:** {plan.day_in_the_life}")
            a, b_, c = st.columns(3)
            a.markdown("**Skills to build**\n" + "\n".join(f"- {s}" for s in plan.key_skills_to_build))
            b_.markdown("**Education paths**\n" + "\n".join(f"- {s}" for s in plan.education_paths))
            c.markdown("**Entry-level roles**\n" + "\n".join(f"- {s}" for s in plan.entry_roles))
            if plan.roadmap:
                st.markdown("**Your 6-month roadmap**")
                phase_cols = st.columns(len(plan.roadmap))
                for pc, phase in zip(phase_cols, plan.roadmap, strict=False):
                    with pc, st.container(border=True):
                        st.markdown(f"**{phase.period}**  \n*{phase.focus}*")
                        st.markdown("\n".join(f"- {x}" for x in phase.actions))
            d, e = st.columns(2)
            d.markdown(
                "**Free learning resources**\n" + "\n".join(f"- {s}" for s in plan.free_learning_resources)
            )
            e.markdown("**Challenges to prepare for**\n" + "\n".join(f"- {s}" for s in plan.challenges))
            if branch.evaluation and branch.evaluation.main_concern:
                st.markdown(f"**Biggest risk to consider:** {branch.evaluation.main_concern}")
            st.caption(plan.outlook_note)

    if report.comparison_note:
        st.subheader("How the options compare")
        st.markdown(report.comparison_note)

    st.subheader("Take it with you")
    d1, d2, _ = st.columns([1, 1, 2])
    d1.download_button(
        "📄 Download PDF report",
        data=build_pdf(report, student_name),
        file_name="pathwise_career_report.pdf",
        mime="application/pdf",
        width="stretch",
    )
    d2.download_button(
        "🧾 Download raw JSON",
        data=report.model_dump_json(indent=2),
        file_name="pathwise_career_report.json",
        mime="application/json",
        width="stretch",
    )

    with st.expander("Run details (model calls, tokens, latency)"):
        st.dataframe(pd.DataFrame([t.model_dump() for t in report.traces]), hide_index=True, width="stretch")
        st.caption(f"Total: {report.total_tokens:,} tokens in {report.total_latency}s of model time.")

    st.caption(f"⚠️ {DISCLAIMER}")


# ---------------------------------------------------------------------------
# Tab 1 - Career advisor
# ---------------------------------------------------------------------------

with tab_advisor:
    s1, s2 = st.columns([3, 1])
    sample_name = s1.selectbox(
        "Try a sample student (optional)",
        ["-"] + list(SAMPLE_PROFILES),
        key="sample_choice",
        help="Fills the form with a fictional student so you can see how it works.",
    )
    s2.write("")
    s2.write("")
    if s2.button("Load sample", width="stretch", disabled=sample_name == "-"):
        load_sample(sample_name)
        st.rerun()

    with st.form("profile_form"):
        st.markdown("#### Tell us about yourself")
        left, right = st.columns(2)
        with left:
            st.text_input(
                "First name (optional)",
                key="f_name",
                max_chars=40,
                help="Only printed on your PDF. Never sent to the AI.",
            )
            st.selectbox("Education level *", [e.value for e in EducationLevel], key="f_edu")
            st.text_input(
                "Stream / course *",
                key="f_field",
                max_chars=80,
                placeholder="e.g. Science (PCM), B.Com, Class 10 CBSE",
            )
            st.text_input(
                "Favourite subjects * (comma separated)",
                key="f_subjects",
                placeholder="e.g. Maths, Biology, Art",
            )
            st.text_input(
                "Skills you already have (comma separated)",
                key="f_skills",
                placeholder="e.g. Drawing, Excel, Public speaking",
            )
            st.multiselect(
                "What matters most to you at work? * (up to 4)", WORK_VALUES, key="f_values", max_selections=4
            )
        with right:
            st.text_area(
                "Your interests and activities *",
                key="f_interests",
                height=130,
                max_chars=600,
                placeholder="What do you enjoy doing, in or outside school? What do friends ask your help with?",
            )
            st.radio("Which kind of work do you enjoy most? *", WORK_STYLES, key="f_style")
            st.text_area(
                "Any constraints? (optional)",
                key="f_constraints",
                height=68,
                max_chars=400,
                placeholder="e.g. want to study near home, need to start earning soon, limited budget",
            )
            st.text_input("Your own ideas or goals (optional)", key="f_goals", max_chars=400)
        st.checkbox(
            "I confirm these details are correct and understand the results are AI guidance, not a final decision.",
            key="f_confirm",
        )
        submitted = st.form_submit_button("🔍 Find my career paths", type="primary", width="stretch")

    if submitted:
        st.session_state.blocked = None
        errors: list[str] = []
        if not st.session_state.f_confirm:
            errors.append("Please tick the confirmation box so we know the details are correct.")
        try:
            profile = StudentProfile(
                education_level=EducationLevel(st.session_state.f_edu),
                field_of_study=st.session_state.f_field,
                favorite_subjects=split_list(st.session_state.f_subjects),
                interests=st.session_state.f_interests,
                skills=split_list(st.session_state.f_skills),
                work_values=st.session_state.f_values,
                work_style=st.session_state.f_style,
                constraints=st.session_state.f_constraints,
                goals=st.session_state.f_goals,
            )
        except ValidationError as exc:
            profile = None
            friendly = {
                "field_of_study": "Enter your stream or course.",
                "favorite_subjects": "Enter at least one favourite subject.",
                "interests": "Describe your interests in at least 15 characters.",
                "work_values": "Choose at least one thing that matters to you at work.",
            }
            for err in exc.errors():
                field = str(err["loc"][0]) if err["loc"] else ""
                msg = friendly.get(field, f"{field}: {err['msg']}")
                if msg not in errors:
                    errors.append(msg)

        if errors:
            for msg in errors:
                st.error(msg)
        elif profile is not None:
            with st.status("Thinking through your options...", expanded=True) as status:

                def progress(stage: str, message: str) -> None:
                    if stage != "done":
                        status.write(f"• {message}")

                try:
                    report = advisor.run(profile, on_progress=progress)
                    st.session_state.report = report
                    st.session_state.profile = profile
                    st.session_state.baseline = None
                    status.update(
                        label="Done! Scroll down for your results.", state="complete", expanded=False
                    )
                except GuardrailBlocked as blocked:
                    st.session_state.report = None
                    st.session_state.blocked = blocked
                    status.update(label="Input check stopped this request", state="error", expanded=False)
                except LLMError as exc:
                    st.session_state.report = None
                    status.update(label="The AI service is busy", state="error", expanded=False)
                    st.error(
                        "The AI service could not complete the request (free-tier limits or a network issue). "
                        "Please wait about a minute and try again."
                    )
                    st.caption(f"Technical detail: {exc}")

    if st.session_state.blocked is not None:
        render_blocked(st.session_state.blocked)
    if st.session_state.report is not None:
        if IS_DEMO:
            st.warning("Demo mode: these are recorded results for the first sample student.")
        st.divider()
        render_report(st.session_state.report, st.session_state.f_name)

# ---------------------------------------------------------------------------
# Tab 2 - Baseline vs Tree of Thoughts
# ---------------------------------------------------------------------------

with tab_compare:
    st.markdown(
        "This experiment compares a **single-shot baseline prompt** (the course's core prompt template) with "
        "PathWise's **Tree of Thoughts** pipeline on the *same* student profile."
    )
    report: GuidanceReport | None = st.session_state.report
    if st.session_state.profile is None or report is None or report.status != "ok":
        st.info(
            "First get results in the **Career advisor** tab (or load a sample student), then come back here."
        )
    else:
        if st.button("▶️ Run the baseline prompt on the current profile", type="primary"):
            with st.spinner("Running the single-shot baseline prompt..."):
                try:
                    st.session_state.baseline = advisor.run_baseline(st.session_state.profile)
                except LLMError as exc:
                    st.error(f"The AI service is busy, please retry in a minute. ({exc})")
        baseline: BaselineReport | None = st.session_state.baseline
        if baseline is not None:
            b_col, t_col = st.columns(2)
            with b_col, st.container(border=True):
                st.markdown("#### Baseline: one prompt, one answer")
                for i, rec in enumerate(baseline.output.recommendations, 1):
                    st.markdown(f"**{i}. {rec.career}**  \n{rec.reason}")
                st.caption("No alternatives shown, no scores, no roadmap, no diversity or bias checks.")
            with t_col, st.container(border=True):
                st.markdown("#### Tree of Thoughts: explore, score, prune, expand")
                for b in report.selected:
                    st.markdown(
                        f"**{b.rank}. {b.candidate.title}** - {b.total_score:.0f}/100 · *{b.candidate.cluster}*  \n"
                        f"{b.candidate.pitch}"
                    )
                st.caption(
                    f"Chosen from {len(report.branches)} branches; {len(report.pruned)} pruned with reasons."
                )
            st.markdown("#### Side-by-side metrics")
            st.dataframe(pd.DataFrame(compare_reports(baseline, report)), hide_index=True, width="stretch")
            st.caption(
                "The ToT pipeline costs more tokens and time, but produces transparent, comparable and diverse "
                "options with an action plan. That trade-off is acceptable for a decision as important as a career."
            )

# ---------------------------------------------------------------------------
# Tab 3 - How it works
# ---------------------------------------------------------------------------

with tab_how:
    arch, arch_text = st.columns([1, 1.4])
    with arch:
        st.markdown("#### Architecture")
        st.graphviz_chart(pipeline_dot(), width="content")
        st.caption("Indigo = Generative AI (LLM call). Grey = deterministic Python code.")
    with arch_text:
        st.markdown("#### What happens when you click the button")
        st.markdown(
            """
1. **Input guardrails** validate the form, remove personal details and sensitive attributes, and stop
   unsafe or off-topic requests before any AI call.
2. **Generate:** the model proposes 7 career branches spread across different career fields.
3. **Evaluate:** the model scores every branch from 1 to 10 on five explicit criteria, with a reason for each score.
4. **Prune:** Python code computes the weighted total and keeps the top 3, **one per career field**.
5. **Expand:** the model writes a personalised roadmap for each surviving branch.
6. **Output guardrails** remove stereotypes, unverifiable salary figures and links, and flag low confidence.
"""
        )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Why Tree of Thoughts?")
        st.markdown(
            "Career choice has many valid answers. A single prompt tends to give the most popular answer first. "
            "Tree of Thoughts makes the model **generate several alternatives, evaluate each against explicit "
            "criteria, and prune** before committing, the same way a good counsellor reasons."
        )
        st.markdown("#### Scoring criteria")
        st.dataframe(
            pd.DataFrame(
                [
                    {"Criterion": CRITERIA[k], "Weight": f"{int(v * 100)}%"}
                    for k, v in SETTINGS.criteria_weights.items()
                ]
            ),
            hide_index=True,
            width="stretch",
        )
    with c2:
        st.markdown("#### Responsible AI guardrails")
        st.markdown(
            """
- **Bias:** gender, religion and caste are never collected and are stripped from free text; a stereotype filter
  scans every output; final options must come from **different career fields**.
- **Hallucination:** no salary figures, cut-offs or links are allowed; the model must list its assumptions
  and give a confidence level for each option.
- **Privacy:** phone numbers, emails, Aadhaar and PAN are redacted before any AI call; your name never leaves the app.
- **Security:** prompt-injection attempts and unrelated requests are blocked before reaching the model.
- **Human review:** distress signals pause the tool and show the Tele-MANAS helpline (14416); every result
  recommends confirming with a counsellor.
"""
        )
    st.markdown(
        "#### Prompts (six-element framework: Role, Goal, Context, Constraints, Style, Output format)"
    )
    for name, text in all_prompts_for_display().items():
        with st.expander(name):
            st.code(text, language="markdown")
    st.markdown("#### Model choice")
    st.markdown(
        "**OpenAI gpt-oss-120b** (open-weight GPT model) served free by **Groq**. If it hits a rate limit or "
        "fails, PathWise automatically retries with **gpt-oss-20b**, and with **Google Gemini** when a Gemini key "
        "is configured. It is a strong reasoning model, fast (a few seconds per step), and free, which makes "
        "the project reproducible for any student."
    )
