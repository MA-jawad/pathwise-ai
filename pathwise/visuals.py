"""Charts and diagrams for the UI (pure functions returning DOT strings / figures)."""

from __future__ import annotations

import plotly.graph_objects as go

from .schemas import CRITERIA, GuidanceReport

SELECTED = "#4F46E5"
SELECTED_FILL = "#EEF2FF"
PRUNED = "#9CA3AF"
PRUNED_FILL = "#F3F4F6"


def _esc(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', "'")


def _wrap(text: str, width: int = 24) -> str:
    words, lines, line = text.split(), [], ""
    for w in words:
        if len(line) + len(w) + 1 > width and line:
            lines.append(line)
            line = w
        else:
            line = f"{line} {w}".strip()
    lines.append(line)
    return "\\n".join(_esc(x) for x in lines)


def tot_tree_dot(report: GuidanceReport) -> str:
    """Graphviz DOT for the search tree: profile -> branches -> (selected) roadmaps."""
    out = [
        "digraph ToT {",
        'rankdir=LR; bgcolor="transparent"; nodesep=0.12; ranksep=0.5; size="11,6";',
        'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=9, penwidth=1.1, margin="0.12,0.05"];',
        'edge [color="#CBD5E1", arrowsize=0.6];',
        f'root [label="Student\\nprofile", fillcolor="{SELECTED_FILL}", color="{SELECTED}", fontsize=11];',
    ]
    ordered = sorted(report.branches, key=lambda b: -b.total_score)
    for b in ordered:
        nid = b.candidate.id
        label = f"{_wrap(b.candidate.title)}\\n{b.total_score:.0f}/100"
        if b.status == "selected":
            out.append(
                f'{nid} [label="{label}", fillcolor="{SELECTED_FILL}", color="{SELECTED}", fontcolor="#1E1B4B"];'
            )
            out.append(f'root -> {nid} [color="{SELECTED}", penwidth=1.6];')
            out.append(
                f'{nid}_plan [label="#{b.rank} Roadmap", shape=box, style="rounded,filled", '
                f'fillcolor="{SELECTED}", fontcolor="white", color="{SELECTED}"];'
            )
            out.append(f'{nid} -> {nid}_plan [color="{SELECTED}"];')
        else:
            out.append(
                f'{nid} [label="{label}", fillcolor="{PRUNED_FILL}", color="{PRUNED}", fontcolor="#6B7280", style="rounded,filled,dashed"];'
            )
            out.append(f"root -> {nid};")
    out.append("}")
    return "\n".join(out)


def pipeline_dot() -> str:
    """Architecture diagram for the 'How it works' tab."""
    return """
digraph P {
rankdir=TB; bgcolor="transparent"; nodesep=0.3; ranksep=0.25;
node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, width=2.6];
edge [color="#94A3B8", arrowsize=0.6];
in  [label="Student profile form", fillcolor="#F3F4F6", color="#9CA3AF"];
ig  [label="Input guardrails (code)", fillcolor="#F3F4F6", color="#9CA3AF"];
g   [label="1. Generate 7 branches (LLM)", fillcolor="#EEF2FF", color="#4F46E5"];
e   [label="2. Evaluate on 5 criteria (LLM)", fillcolor="#EEF2FF", color="#4F46E5"];
p   [label="3. Prune: score + diversity (code)", fillcolor="#F3F4F6", color="#9CA3AF"];
x   [label="4. Expand into roadmaps (LLM)", fillcolor="#EEF2FF", color="#4F46E5"];
og  [label="Output guardrails (code)", fillcolor="#F3F4F6", color="#9CA3AF"];
ui  [label="Results, charts, PDF report", fillcolor="#F3F4F6", color="#9CA3AF"];
in -> ig -> g -> e -> p -> x -> og -> ui;
}
"""


def score_bar_chart(report: GuidanceReport) -> go.Figure:
    ordered = sorted(report.branches, key=lambda b: b.total_score)
    fig = go.Figure(
        go.Bar(
            x=[b.total_score for b in ordered],
            y=[b.candidate.title for b in ordered],
            orientation="h",
            marker_color=[SELECTED if b.status == "selected" else PRUNED for b in ordered],
            text=[f"{b.total_score:.0f}" for b in ordered],
            textposition="outside",
            hovertemplate="%{y}<br>Weighted score: %{x:.1f}/100<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text="Weighted match score (indigo = selected)", font=dict(size=14)),
        xaxis=dict(range=[0, 105], title="Score / 100", gridcolor="#EEE"),
        yaxis=dict(title=None),
        height=60 + 42 * len(ordered),
        margin=dict(l=10, r=20, t=40, b=30),
        plot_bgcolor="white",
    )
    return fig


def criteria_heatmap(report: GuidanceReport) -> go.Figure:
    ordered = sorted((b for b in report.branches if b.evaluation), key=lambda b: -b.total_score)
    z, hover = [], []
    for b in ordered:
        row, hrow = [], []
        for key, label in CRITERIA.items():
            c = getattr(b.evaluation, key)
            row.append(c.score)
            hrow.append(f"<b>{b.candidate.title}</b><br>{label}: {c.score}/10<br>{c.reason}")
        z.append(row)
        hover.append(hrow)
    labels = [("✓ " if b.status == "selected" else "") + b.candidate.title for b in ordered]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=list(CRITERIA.values()),
            y=labels,
            zmin=1,
            zmax=10,
            colorscale=[[0, "#F8FAFC"], [0.5, "#A5B4FC"], [1, "#3730A3"]],
            text=z,
            texttemplate="%{text}",
            hovertext=hover,
            hoverinfo="text",
            colorbar=dict(title="1-10", thickness=10),
        )
    )
    fig.update_layout(
        title=dict(text="Criterion scores per branch (✓ = selected)", font=dict(size=14)),
        yaxis=dict(autorange="reversed"),
        height=60 + 42 * len(ordered),
        margin=dict(l=10, r=10, t=40, b=30),
    )
    return fig
