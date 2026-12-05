"""Application settings.

Values are read, in order of priority, from:
1. Environment variables (including a local ``.env`` file)
2. Streamlit secrets (used when deployed on Streamlit Community Cloud)
3. The defaults below
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv(usecwd=True))

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


def _read(key: str, default: str = "") -> str:
    value = os.getenv(key)
    if value is None or value.strip() == "":
        try:  # Streamlit secrets are only available inside a Streamlit runtime
            import streamlit as st

            value = st.secrets.get(key, None)  # type: ignore[attr-defined]
        except Exception:
            value = None
    if value is None or str(value).strip() == "":
        return default
    # Strip inline comments such as "7   # how many branches"
    return re.split(r"\s+#", str(value), maxsplit=1)[0].strip()


def _read_int(key: str, default: int, low: int, high: int) -> int:
    try:
        value = int(_read(key, str(default)))
    except ValueError:
        value = default
    return max(low, min(high, value))


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    base_url: str
    api_key: str
    model: str

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)


@dataclass(frozen=True)
class Settings:
    groq: ProviderConfig
    groq_backup: ProviderConfig
    gemini: ProviderConfig
    num_branches: int = 7
    keep_top: int = 3
    demo_mode: bool = False
    log_level: str = "INFO"
    # Weighted scoring rubric used by the Tree of Thoughts "evaluate" step.
    criteria_weights: dict[str, float] = field(
        default_factory=lambda: {
            "interest_fit": 0.30,
            "skill_fit": 0.20,
            "values_fit": 0.20,
            "accessibility": 0.15,
            "market_outlook": 0.15,
        }
    )

    @property
    def providers(self) -> list[ProviderConfig]:
        """Enabled providers in fallback order."""
        return [p for p in (self.groq, self.groq_backup, self.gemini) if p.enabled]


def get_settings() -> Settings:
    return Settings(
        groq=ProviderConfig(
            name="Groq",
            base_url=GROQ_BASE_URL,
            api_key=_read("GROQ_API_KEY"),
            model=_read("GROQ_MODEL", "openai/gpt-oss-120b"),
        ),
        groq_backup=ProviderConfig(
            name="Groq (backup model)",
            base_url=GROQ_BASE_URL,
            api_key=_read("GROQ_API_KEY"),
            model=_read("GROQ_BACKUP_MODEL", "openai/gpt-oss-20b"),
        ),
        gemini=ProviderConfig(
            name="Gemini",
            base_url=GEMINI_BASE_URL,
            api_key=_read("GEMINI_API_KEY"),
            model=_read("GEMINI_MODEL", "gemini-flash-latest"),
        ),
        num_branches=_read_int("TOT_NUM_BRANCHES", 7, 5, 8),
        keep_top=_read_int("TOT_KEEP_TOP", 3, 3, 4),
        demo_mode=_read("DEMO_MODE", "false").lower() in {"1", "true", "yes"},
        log_level=_read("LOG_LEVEL", "INFO").upper(),
    )
