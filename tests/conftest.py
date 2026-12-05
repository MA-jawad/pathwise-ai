from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pathwise.config import ProviderConfig, Settings  # noqa: E402
from pathwise.demo_data import load_demo_responses  # noqa: E402
from pathwise.llm import ScriptedLLM  # noqa: E402
from pathwise.samples import sample_profile  # noqa: E402
from pathwise.tot_engine import CareerAdvisor  # noqa: E402


@pytest.fixture
def settings() -> Settings:
    empty = ProviderConfig(name="none", base_url="", api_key="", model="")
    return Settings(groq=empty, groq_backup=empty, gemini=empty, num_branches=7, keep_top=3)


@pytest.fixture
def profile():
    return sample_profile()


@pytest.fixture
def demo_responses() -> dict:
    return copy.deepcopy(load_demo_responses())


@pytest.fixture
def advisor(settings, demo_responses) -> CareerAdvisor:
    return CareerAdvisor(ScriptedLLM(demo_responses), settings)
