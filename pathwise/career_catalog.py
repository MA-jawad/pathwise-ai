"""Career cluster taxonomy used for grounding and diversity enforcement.

The Tree of Thoughts generator must place every candidate career in one of these
clusters. The pruning step then guarantees that the final recommendations come
from *different* clusters, which counters the most common bias in career advice:
pushing every student towards the same few popular paths.

The example roles are deliberately broad (including vocational and non-degree
paths) so the model is reminded that good careers exist outside engineering,
medicine and management.
"""

from __future__ import annotations

CAREER_CLUSTERS: dict[str, str] = {
    "Technology & Computing": "software development, data science, cybersecurity, cloud, UI/UX engineering",
    "Engineering & Manufacturing": "mechanical, civil, electrical, electronics, robotics, production",
    "Health & Life Sciences": "medicine, nursing, pharmacy, physiotherapy, biotech, public health",
    "Business & Management": "marketing, operations, product management, entrepreneurship, HR",
    "Finance & Commerce": "accounting (CA/CMA), banking, investment analysis, actuarial science, fintech",
    "Law & Public Policy": "corporate law, litigation, policy research, civil services, governance",
    "Education & Research": "teaching, academic research, instructional design, edtech content",
    "Creative Arts & Design": "graphic/product/fashion design, animation, architecture, fine arts, music",
    "Media & Communication": "journalism, content creation, film, public relations, advertising",
    "Psychology & Social Impact": "counselling, psychology, social work, NGO management, development sector",
    "Environment & Agriculture": "environmental science, agritech, sustainability, forestry, food technology",
    "Hospitality, Travel & Sports": "hotel management, tourism, aviation services, sports science, events",
    "Skilled Trades & Applied Technology": "electrician, automotive tech, CNC, solar installation, ITI/diploma paths",
    "Defence & Public Safety": "armed forces, police services, disaster management, merchant navy",
}

OTHER_CLUSTER = "Other"


def normalise_cluster(raw: str) -> str:
    """Map a model-provided cluster label to the canonical taxonomy."""
    if not raw:
        return OTHER_CLUSTER
    text = raw.strip().lower()
    for name in CAREER_CLUSTERS:
        if text == name.lower():
            return name
    # Lenient match: first word overlap (e.g. "Technology" -> "Technology & Computing")
    for name in CAREER_CLUSTERS:
        head = name.lower().split(" ")[0].strip(",&")
        if text.startswith(head) or head in text:
            return name
    return OTHER_CLUSTER


def clusters_prompt_block() -> str:
    return "\n".join(f"- {name}: {examples}" for name, examples in CAREER_CLUSTERS.items())
