"""Tree of Thoughts (ToT) career recommendation engine.

The search tree for one student:

    root: student profile
     ├── branch C1 ─┐
     ├── branch C2  │  STEP 1  GENERATE  (LLM, high temperature for breadth)
     ├── ...        │
     └── branch Cn ─┘
            │
            ▼  STEP 2  EVALUATE  (LLM scores each branch on 5 explicit criteria)
            ▼  STEP 3  PRUNE     (Python: weighted score + career-field diversity rule)
            ▼  STEP 4  EXPAND    (LLM builds a roadmap for each surviving branch)
            ▼  GUARDRAILS        (Python: bias / hallucination / confidence checks)

Steps 1, 2 and 4 use the language model. Step 3 and the guardrails are
deterministic code, so ranking and selection are transparent and reproducible
given the scores.
"""

from __future__ import annotations

import json
from collections.abc import Callable

from .career_catalog import normalise_cluster
from .config import Settings
from .guardrails import GuardrailBlocked, apply_output_guardrails, check_input
from .llm import LLM
from .logging_config import get_logger
from .prompts import baseline_messages, evaluate_messages, expand_messages, generate_messages
from .schemas import (
    CRITERIA,
    BaselineOutput,
    BaselineReport,
    CandidateEvaluation,
    CareerCandidate,
    EvaluationResult,
    ExpansionResult,
    GenerationResult,
    GuidanceReport,
    ScoredBranch,
    StudentProfile,
)

log = get_logger("engine")

ProgressFn = Callable[[str, str], None]

_CONFIDENCE_RANK = {"high": 2, "medium": 1, "low": 0}


def _noop(stage: str, message: str) -> None:  # pragma: no cover - trivial
    return None


# ---------------------------------------------------------------------------
# Deterministic helpers (pure functions -> easy to unit test)
# ---------------------------------------------------------------------------


def weighted_score(evaluation: CandidateEvaluation, weights: dict[str, float]) -> float:
    """Combine the five 1-10 criterion scores into a single 0-100 score."""
    total_weight = sum(weights.values()) or 1.0
    raw = sum(getattr(evaluation, key).score * w for key, w in weights.items())
    return round(raw / total_weight * 10, 1)


def clean_candidates(candidates: list[CareerCandidate], limit: int) -> list[CareerCandidate]:
    """Normalise clusters, drop duplicate titles and re-number ids C1..Cn."""
    seen: set[str] = set()
    cleaned: list[CareerCandidate] = []
    for cand in candidates:
        key = cand.title.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        cleaned.append(
            CareerCandidate(
                id=f"C{len(cleaned) + 1}",
                title=cand.title.strip(),
                cluster=normalise_cluster(cand.cluster),
                pitch=cand.pitch,
            )
        )
        if len(cleaned) >= limit:
            break
    return cleaned


def score_branches(
    candidates: list[CareerCandidate], evaluations: list[CandidateEvaluation], weights: dict[str, float]
) -> list[ScoredBranch]:
    by_id = {e.id.strip().upper(): e for e in evaluations}
    branches: list[ScoredBranch] = []
    for cand in candidates:
        ev = by_id.get(cand.id.upper())
        branches.append(
            ScoredBranch(
                candidate=cand,
                evaluation=ev,
                total_score=weighted_score(ev, weights) if ev else 0.0,
                prune_reason="" if ev else "Not evaluated by the model",
            )
        )
    return branches


def prune_with_diversity(branches: list[ScoredBranch], keep_top: int) -> tuple[list[ScoredBranch], list[str]]:
    """Select the best ``keep_top`` branches, at most one per career cluster.

    This is the core bias guardrail ("suggest multiple options"): the final list
    can never collapse into one popular field. If the student's profile does not
    support enough distinct clusters, the next-best branches are used and a
    warning is returned.
    """
    warnings: list[str] = []
    ranked = sorted(
        (b for b in branches if b.evaluation is not None),
        key=lambda b: (b.total_score, _CONFIDENCE_RANK[b.evaluation.confidence]),  # type: ignore[union-attr]
        reverse=True,
    )
    selected: list[ScoredBranch] = []
    used_clusters: dict[str, ScoredBranch] = {}

    for branch in ranked:
        if len(selected) >= keep_top:
            break
        cluster = branch.candidate.cluster
        if cluster in used_clusters and cluster != "Other":
            continue
        selected.append(branch)
        used_clusters[cluster] = branch

    if len(selected) < keep_top:  # not enough distinct clusters -> fill with best remaining
        for branch in ranked:
            if len(selected) >= keep_top:
                break
            if branch not in selected:
                selected.append(branch)
        warnings.append("Not enough distinct career fields scored well, so two options share a field.")

    cutoff = min((b.total_score for b in selected), default=0.0)
    for rank, branch in enumerate(selected, start=1):
        branch.status, branch.rank, branch.prune_reason = "selected", rank, ""

    for branch in ranked:
        if branch in selected:
            continue
        branch.status = "pruned"
        winner = used_clusters.get(branch.candidate.cluster)
        if winner is not None and winner in selected and branch.total_score >= cutoff:
            branch.prune_reason = (
                f"Same field ({branch.candidate.cluster}) as higher-ranked '{winner.candidate.title}' - "
                "pruned to keep options diverse"
            )
        elif branch.total_score >= cutoff:
            branch.prune_reason = (
                f"Tied with the cut-off score ({cutoff:.1f}) but lost the tie-break "
                "(model confidence, then generation order)"
            )
        else:
            branch.prune_reason = f"Lower overall score ({branch.total_score:.1f} vs cut-off {cutoff:.1f})"
    return selected, warnings


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class CareerAdvisor:
    def __init__(self, llm: LLM, settings: Settings):
        self.llm = llm
        self.settings = settings

    # -- Tree of Thoughts -------------------------------------------------
    def run(self, profile: StudentProfile, on_progress: ProgressFn = _noop) -> GuidanceReport:
        on_progress("guardrails", "Checking your input with safety guardrails")
        check = check_input(profile)
        if not check.allowed or check.profile is None:
            raise GuardrailBlocked(check)
        safe_profile = check.profile
        block = safe_profile.to_prompt_block()
        n = self.settings.num_branches
        report = GuidanceReport(profile=safe_profile, warnings=list(check.notices))

        # STEP 1 - GENERATE
        on_progress("generate", f"Step 1 of 4 - Generating {n} diverse career branches")
        gen, trace = self.llm.complete_json(
            "generate", generate_messages(block, n), GenerationResult, temperature=0.8, max_tokens=2500
        )
        report.traces.append(trace)
        report.profile_summary = gen.profile_summary
        report.assumptions = gen.assumptions
        candidates = clean_candidates(gen.candidates, n)

        if gen.status == "needs_clarification" or len(candidates) < 3:
            report.status = "needs_clarification"
            report.clarifying_questions = gen.clarifying_questions or [
                "Which school subjects or activities do you enjoy most, and why?",
                "What kind of work would you like to be doing on a normal day?",
            ]
            on_progress("done", "More information needed")
            return report

        # STEP 2 - EVALUATE
        on_progress("evaluate", f"Step 2 of 4 - Scoring {len(candidates)} branches on 5 criteria")
        cand_json = json.dumps([c.model_dump() for c in candidates], ensure_ascii=False)
        ev, trace = self.llm.complete_json(
            "evaluate",
            evaluate_messages(block, cand_json),
            EvaluationResult,
            temperature=0.2,
            max_tokens=3500,
        )
        report.traces.append(trace)
        branches = score_branches(candidates, ev.evaluations, self.settings.criteria_weights)

        # STEP 3 - PRUNE (deterministic)
        on_progress("prune", f"Step 3 of 4 - Pruning to the best {self.settings.keep_top} diverse options")
        selected, prune_warnings = prune_with_diversity(branches, self.settings.keep_top)
        report.branches = branches
        report.warnings.extend(prune_warnings)
        if not selected:
            report.status = "needs_clarification"
            report.clarifying_questions = ["Could you tell us more about your interests and strengths?"]
            return report

        # STEP 4 - EXPAND
        on_progress("expand", f"Step 4 of 4 - Building roadmaps for your top {len(selected)} paths")
        selected_json = json.dumps(
            [
                {
                    "id": b.candidate.id,
                    "title": b.candidate.title,
                    "cluster": b.candidate.cluster,
                    "main_concern": b.evaluation.main_concern if b.evaluation else "",
                }
                for b in selected
            ],
            ensure_ascii=False,
        )
        exp, trace = self.llm.complete_json(
            "expand", expand_messages(block, selected_json), ExpansionResult, temperature=0.5, max_tokens=5000
        )
        report.traces.append(trace)
        selected_ids = {b.candidate.id for b in selected}
        report.plans = {p.id.strip().upper(): p for p in exp.plans if p.id.strip().upper() in selected_ids}
        report.comparison_note = exp.comparison_note
        missing = [b.candidate.title for b in selected if b.candidate.id not in report.plans]
        if missing:
            report.warnings.append(f"A detailed roadmap could not be generated for: {', '.join(missing)}.")

        on_progress("guardrails", "Applying output guardrails (bias, unverifiable claims, confidence)")
        report = apply_output_guardrails(report, self.settings.keep_top)
        on_progress("done", "Done")
        log.info(
            "ToT run complete: %d branches, %d selected, %d tokens, %.1fs",
            len(branches),
            len(selected),
            report.total_tokens,
            report.total_latency,
        )
        return report

    # -- Baseline (single prompt) -----------------------------------------
    def run_baseline(self, profile: StudentProfile) -> BaselineReport:
        check = check_input(profile)
        if not check.allowed or check.profile is None:
            raise GuardrailBlocked(check)
        out, trace = self.llm.complete_json(
            "baseline",
            baseline_messages(check.profile.to_prompt_block()),
            BaselineOutput,
            temperature=0.7,
            max_tokens=1500,
        )
        return BaselineReport(output=out, traces=[trace], warnings=check.notices)


# ---------------------------------------------------------------------------
# Baseline vs ToT comparison (deterministic metrics)
# ---------------------------------------------------------------------------


def compare_reports(baseline: BaselineReport, tot: GuidanceReport) -> list[dict[str, str]]:
    sel = tot.selected
    b_tokens = sum(t.prompt_tokens + t.completion_tokens for t in baseline.traces)
    b_latency = round(sum(t.latency_s for t in baseline.traces), 1)
    return [
        {
            "Aspect": "Career options shown",
            "Baseline prompt": str(len(baseline.output.recommendations)),
            "Tree of Thoughts": str(len(sel)),
        },
        {
            "Aspect": "Alternatives explored before deciding",
            "Baseline prompt": "Not visible (single pass)",
            "Tree of Thoughts": f"{len(tot.branches)} branches generated, {len(tot.pruned)} pruned with reasons",
        },
        {
            "Aspect": "Explicit scoring criteria",
            "Baseline prompt": "None",
            "Tree of Thoughts": f"{len(CRITERIA)} weighted criteria, scored per option",
        },
        {
            "Aspect": "Distinct career fields in final list",
            "Baseline prompt": "Not enforced",
            "Tree of Thoughts": f"{len({b.candidate.cluster for b in sel})} (enforced by diversity rule)",
        },
        {
            "Aspect": "Personalised roadmap",
            "Baseline prompt": "No",
            "Tree of Thoughts": "Yes - 6-month plan, skills, entry roles",
        },
        {
            "Aspect": "Assumptions and confidence stated",
            "Baseline prompt": "Not structured",
            "Tree of Thoughts": "Yes - assumptions list + confidence per option",
        },
        {
            "Aspect": "Bias / hallucination checks on output",
            "Baseline prompt": "No",
            "Tree of Thoughts": "Yes - stereotype, salary and URL filters",
        },
        {
            "Aspect": "LLM calls",
            "Baseline prompt": str(len(baseline.traces)),
            "Tree of Thoughts": str(len(tot.traces)),
        },
        {
            "Aspect": "Tokens used",
            "Baseline prompt": f"{b_tokens:,}",
            "Tree of Thoughts": f"{tot.total_tokens:,}",
        },
        {
            "Aspect": "Response time (s)",
            "Baseline prompt": str(b_latency),
            "Tree of Thoughts": str(tot.total_latency),
        },
    ]
