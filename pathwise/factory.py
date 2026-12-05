"""Builds the configured advisor (real providers, or offline demo mode)."""

from __future__ import annotations

from .config import Settings, get_settings
from .demo_data import demo_llm
from .llm import LLMClient
from .logging_config import setup_logging
from .tot_engine import CareerAdvisor


def build_advisor(settings: Settings | None = None) -> tuple[CareerAdvisor, bool]:
    """Return ``(advisor, is_demo)``. Falls back to demo mode when no API key is set."""
    settings = settings or get_settings()
    setup_logging(settings.log_level)
    if settings.demo_mode or not settings.providers:
        return CareerAdvisor(demo_llm(), settings), True
    return CareerAdvisor(LLMClient(settings.providers), settings), False
