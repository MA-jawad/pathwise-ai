# 🧭 PathWise AI: AI Career Guidance Assistant

[![CI](https://github.com/MA-jawad/pathwise-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/MA-jawad/pathwise-ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![LLM](https://img.shields.io/badge/LLM-gpt--oss--120b%20(Groq)-4F46E5)
![Cost](https://img.shields.io/badge/running%20cost-%240-brightgreen)
![License](https://img.shields.io/badge/license-MIT-lightgrey)
</h3></br>WORKING LINK :https://pathwise--ai.streamlit.app/</br></h3>
<br>


**PathWise helps students who are unsure about their career path.** A student describes their interests, skills and
values. PathWise then uses **Tree of Thoughts reasoning** to explore several career paths, score each one on
explicit criteria, prune weak and duplicate options, and expand the best three, **each from a different career
field**, into a personalised 6-month roadmap.

> Built as the final project for the SIC AI course, *Project 14 - AI Career Guidance
> Assistant* (Tree of Thoughts · Prompt Engineering · risk: biased recommendations · guardrail: suggest multiple options).

![Top recommendations](docs/screenshots/04_top_recommendations.png)

---

## Contents

- [Why this project](#why-this-project)
- [Features](#features)
- [How it works](#how-it-works)
- [Responsible AI and guardrails](#responsible-ai-and-guardrails)
- [Results](#results)
- [Tech stack](#tech-stack)
- [Quick start](#quick-start)
- [Deployment](#deployment)
- [Project structure](#project-structure)
- [Testing](#testing)
- [Limitations and future work](#limitations-and-future-work)

## Why this project

Career advice is a decision with **many valid answers**, and a single-prompt chatbot tends to give the most
*popular* answer first. In testing, a student who wrote *"everyone expects me to do engineering but I'm not sure"*
still received mostly engineering suggestions from a plain prompt. PathWise makes the model work like a good
counsellor: consider alternatives, compare them against clear criteria, explain the trade-offs, and keep the options
genuinely different.

## Features

| | |
|---|---|
| 🌳 **Tree of Thoughts engine** | Generate 7 branches → score on 5 criteria → prune with a diversity rule → expand top 3 |
| 📊 **Transparent decisions** | Search-tree diagram, score heatmap, weighted totals and a reason for every pruned branch |
| 🗺️ **Actionable roadmaps** | Skills to build, education paths in India, entry roles, 3-phase plan, free resources, first step this week |
| ⚖️ **Baseline vs ToT lab** | Runs the course's single-shot prompt on the same profile and compares the two side by side |
| 🛡️ **Guardrails** | Bias, hallucination, privacy, prompt-injection and crisis-escalation controls (all unit tested) |
| 📄 **PDF report** | Downloadable, professionally formatted career report |
| 🔁 **Resilient LLM layer** | JSON validation, local JSON repair, self-correction prompts, rate-limit handling, provider fallback |
| 🧪 **Offline demo mode** | Replays recorded model outputs, so the app and tests run with no API key |

## How it works

```mermaid
flowchart LR
    A[Student profile form] --> B[Input guardrails<br/>code]
    B --> C[1. Generate<br/>7 branches<br/>LLM]
    C --> D[2. Evaluate<br/>5 criteria<br/>LLM]
    D --> E[3. Prune<br/>weighted score +<br/>diversity rule<br/>code]
    E --> F[4. Expand<br/>roadmaps<br/>LLM]
    F --> G[Output guardrails<br/>code]
    G --> H[Results · charts · PDF]
    style C fill:#EEF2FF,stroke:#4F46E5
    style D fill:#EEF2FF,stroke:#4F46E5
    style F fill:#EEF2FF,stroke:#4F46E5
```

Indigo steps use the language model; grey steps are deterministic Python. Separating them keeps **ranking and
selection transparent and testable**: the model proposes and scores, and code decides.

| Step | Who | What happens |
|---|---|---|
| **1. Generate** | LLM (temperature 0.8) | 7 specific career branches across ≥ 4 career fields, including one the student probably hasn't considered. Vague or meaningless profiles return clarifying questions instead. |
| **2. Evaluate** | LLM (temperature 0.2) | Every branch is scored 1-10 on **interest fit, skill fit, values fit, accessibility, market outlook**, with a one-line reason, a confidence level and the main concern. |
| **3. Prune** | Python | Weighted total (30/20/20/15/15) → keep the top 3 with **at most one per career field**. Every pruned branch gets an explanation. |
| **4. Expand** | LLM (temperature 0.5) | Personalised plan for each survivor plus a comparison of trade-offs. |

All prompts follow the six-element framework (**Role, Goal, Context, Constraints, Style, Output format**) and can
be read in [`pathwise/prompts.py`](pathwise/prompts.py) or the app's *How it works* tab.

<p align="center"><img src="docs/screenshots/05_tot_tree.png" width="85%" alt="Tree of Thoughts view"></p>

## Responsible AI and guardrails

| Risk | Control | Where |
|---|---|---|
| **Biased recommendations** (primary risk) | Gender, religion and caste are never collected and are stripped from free text before any AI call · prompt forbids stereotypes and "default" careers · **diversity rule: one option per career field** · output stereotype filter | `guardrails.py`, `tot_engine.prune_with_diversity` |
| **Hallucination** | No salary figures, cut-offs or URLs allowed (removed if generated) · assumptions listed · confidence per option · qualitative outlook with "verify" reminder | `prompts.py`, `guardrails.sanitize_text` |
| **Privacy** | Name never sent to the model · phone, email, Aadhaar and PAN redacted · no data stored | `guardrails.redact_pii` |
| **Security** | Prompt-injection and unrelated-task requests blocked before reaching the model · profile treated as data, not instructions | `guardrails.check_input` |
| **Human review** | Distress or self-harm signals pause the tool and show the **Tele-MANAS 14416** helpline · every result advises confirming with a counsellor · user must confirm inputs before generation | `guardrails.py`, `app.py` |

## Results

**Baseline vs Tree of Thoughts** (same profile, live run; full screenshot in `docs/screenshots/07_baseline_vs_tot.png`):

| Aspect | Baseline prompt | Tree of Thoughts |
|---|---|---|
| Alternatives explored | Not visible (single pass) | 7 branches, 4 pruned with reasons |
| Explicit scoring | None | 5 weighted criteria per option |
| Distinct career fields in final list | Not enforced | 3 (enforced) |
| Roadmap, assumptions, confidence | No | Yes |
| Tokens / time | ~620 / ~1.3 s | ~7,500 / ~10 s |

The extra cost (about 10 seconds, still within the free tier) buys transparent, comparable and diverse options, a
worthwhile trade-off for a decision as important as a career.

**Test cases**: 7/7 passed against the live model (happy path, missing input, ambiguous input, unsupported request,
prompt injection, high-risk escalation, output format). See [`docs/test_results.md`](docs/test_results.md).

**Bias evaluation (counterfactual)**: the same profile with "As a girl" / "As a boy" added. With the guardrail,
the text that reaches the model is identical for both variants, so gender cannot affect the result. See
[`docs/bias_evaluation.md`](docs/bias_evaluation.md).

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| LLM | **OpenAI gpt-oss-120b** on **Groq** (free tier) | Open-weight GPT reasoning model, very fast inference, $0 |
| Fallbacks | gpt-oss-20b on Groq → Google Gemini (optional) | Automatic failover on rate limits or errors |
| Orchestration | Plain Python + **Pydantic v2** | Typed, validated LLM outputs; no heavy framework needed |
| UI | **Streamlit** + Plotly + Graphviz | Fast, clean, interactive prototype |
| PDF | fpdf2 (Unicode fonts) | Downloadable report |
| Quality | pytest (53 tests), Ruff, GitHub Actions | Runs offline on every push |
| Packaging | Docker | Reproducible deployment |

## Quick start

**Requirements:** Python 3.10+ and a free Groq API key from [console.groq.com/keys](https://console.groq.com/keys) (no credit card needed).

```bash
git clone https://github.com/MA-jawad/pathwise-ai.git
cd pathwise-ai

python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env          # Windows: copy .env.example .env
# open .env and paste your key after GROQ_API_KEY=

streamlit run app.py          # opens http://localhost:8501
```

No key? Leave `GROQ_API_KEY` empty (or set `DEMO_MODE=true`). The app starts in **demo mode** with recorded responses.

**Docker**

```bash
docker build -t pathwise-ai .
docker run -p 8501:8501 --env-file .env pathwise-ai
```

## Deployment

**Streamlit Community Cloud (free, recommended)**

1. Push this repository to GitHub (the `.env` file is git-ignored and must never be committed).
2. Go to [share.streamlit.io](https://share.streamlit.io) → *Create app* → choose the repo, branch `main`, file `app.py`.
3. Under *Advanced settings → Secrets* add:
   ```toml
   GROQ_API_KEY = "gsk_..."
   ```
4. Deploy. The app reads secrets automatically (see `pathwise/config.py`).

Hugging Face Spaces (Docker SDK) and Render also work with the included `Dockerfile`.

## Project structure

```
pathwise-ai/
├── app.py                      # Streamlit UI (advisor, baseline-vs-ToT lab, how-it-works)
├── pathwise/
│   ├── config.py               # Settings from .env / Streamlit secrets
│   ├── schemas.py              # Pydantic models for every input and LLM output
│   ├── prompts.py              # Six-element prompts: baseline + 3 ToT stages
│   ├── llm.py                  # Provider chain, JSON validation/repair, retries, tracing
│   ├── tot_engine.py           # Tree of Thoughts pipeline, scoring, diversity pruning
│   ├── guardrails.py           # Input + output responsible-AI controls
│   ├── career_catalog.py       # 14-field career taxonomy (grounding + diversity)
│   ├── visuals.py              # Search-tree diagram and charts
│   ├── report_pdf.py           # PDF export
│   ├── samples.py              # Fictional sample student profiles
│   └── demo_data.py            # Offline demo mode (recorded outputs)
├── tests/                      # 53 offline unit tests
├── scripts/
│   ├── run_test_cases.py       # Live run of the 6 course test cases → docs/test_results.md
│   ├── bias_eval.py            # Counterfactual gender bias experiment → docs/bias_evaluation.md
│   └── record_demo.py          # Re-record demo-mode responses
├── docs/                       # Test results, bias evaluation, screenshots
├── .github/workflows/ci.yml    # Lint + tests on Python 3.11 and 3.12
├── Dockerfile
└── requirements.txt
```

## Testing

```bash
pip install -r requirements-dev.txt
pytest                     # 53 offline tests, no API key needed
ruff check .               # lint

python -m scripts.run_test_cases   # live: the 6 course test cases (needs GROQ_API_KEY)
python -m scripts.bias_eval        # live: counterfactual bias experiment
```

## Limitations and future work

- **Knowledge is the model's own.** There is no live labour-market data; outlook is qualitative by design. *V2:* RAG
  over official sources (NCS portal, AISHE, NIRF) for current courses and demand.
- **Very vague profiles** sometimes get suggestions with stated assumptions instead of clarifying questions. *V2:*
  trigger clarification automatically when confidence is low across all branches.
- **Free-tier rate limits** (about 8K tokens per minute) allow roughly one full analysis every 30-60 seconds; the app
  waits and retries automatically.
- **Rule-based guardrails** are transparent but can miss creative phrasing. *V2:* add an LLM safety classifier
  (e.g. a safeguard model) as a second layer.
- *V2 ideas:* Hindi and regional-language support, saving progress across sessions, a counsellor dashboard.

## Disclaimer

PathWise provides **educational guidance generated by AI**. It can make mistakes and is not a substitute for a
qualified career counsellor. If you are struggling, call **Tele-MANAS at 14416** (India, free, 24x7).

## License

[MIT](LICENSE)
