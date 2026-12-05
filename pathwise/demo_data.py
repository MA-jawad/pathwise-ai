"""Offline demo mode.

``assets/demo_responses.json`` holds real model outputs recorded from one live
run on the first sample profile (see ``scripts/record_demo.py``). Demo mode
replays them so the app can be shown without an API key or internet access.
"""

from __future__ import annotations

import json
from pathlib import Path

from .llm import ScriptedLLM

DEMO_FILE = Path(__file__).parent / "assets" / "demo_responses.json"


def load_demo_responses() -> dict:
    with DEMO_FILE.open(encoding="utf-8") as fh:
        return json.load(fh)


def demo_llm() -> ScriptedLLM:
    return ScriptedLLM(load_demo_responses(), provider_name="Demo mode (recorded responses)")
