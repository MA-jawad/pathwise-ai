"""Run the real pipeline once and record every stage's output for offline demo mode.

Usage:  python -m scripts.record_demo
"""

from __future__ import annotations

import json
from pathlib import Path

from pathwise.config import get_settings
from pathwise.demo_data import DEMO_FILE
from pathwise.llm import LLMClient
from pathwise.logging_config import setup_logging
from pathwise.samples import sample_profile
from pathwise.tot_engine import CareerAdvisor


class RecordingLLM:
    def __init__(self, inner: LLMClient):
        self.inner = inner
        self.recorded: dict[str, dict] = {}

    def complete_json(self, stage, messages, schema, temperature=0.3, max_tokens=2000):
        parsed, trace = self.inner.complete_json(stage, messages, schema, temperature, max_tokens)
        self.recorded[stage] = parsed.model_dump(mode="json")
        return parsed, trace


def main() -> None:
    settings = get_settings()
    setup_logging(settings.log_level)
    recorder = RecordingLLM(LLMClient(settings.providers))
    advisor = CareerAdvisor(recorder, settings)
    profile = sample_profile()
    report = advisor.run(profile, on_progress=lambda s, m: print(f"[{s}] {m}"))
    advisor.run_baseline(profile)
    Path(DEMO_FILE).parent.mkdir(parents=True, exist_ok=True)
    Path(DEMO_FILE).write_text(json.dumps(recorder.recorded, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {list(recorder.recorded)} to {DEMO_FILE}")
    for t in report.traces:
        print(t.model_dump())


if __name__ == "__main__":
    main()
