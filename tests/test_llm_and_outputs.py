import pytest

from pathwise.config import ProviderConfig
from pathwise.llm import LLMClient, LLMError, extract_json, parse_into
from pathwise.report_pdf import build_pdf
from pathwise.schemas import BaselineOutput, CallTrace
from pathwise.visuals import criteria_heatmap, pipeline_dot, score_bar_chart, tot_tree_dot


def test_extract_json_handles_fences_and_prose():
    assert extract_json('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert extract_json('Sure! Here it is: {"a": {"b": 2}} Hope it helps') == '{"a": {"b": 2}}'
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_parse_into_repairs_small_syntax_errors():
    broken = '{"recommendations": [{"career": "Designer", reason": "fits",},]}'
    out = parse_into(BaselineOutput, broken)
    assert out.recommendations[0].career == "Designer"


def test_client_requires_a_provider():
    with pytest.raises(LLMError):
        LLMClient([])


def test_client_falls_back_to_next_provider(monkeypatch):
    p1 = ProviderConfig("Primary", "https://example.invalid", "k1", "m1")
    p2 = ProviderConfig("Backup", "https://example.invalid", "k2", "m2")
    client = LLMClient([p1, p2])
    called = []

    def fake_call(provider, stage, messages, schema, temperature, max_tokens):
        called.append(provider.name)
        if provider.name == "Primary":
            raise RuntimeError("rate limited")
        return schema(recommendations=[]), CallTrace(
            stage=stage, provider=provider.name, model="m2", latency_s=0.1
        )

    monkeypatch.setattr(client, "_call_provider", fake_call)
    _, trace = client.complete_json("baseline", [], BaselineOutput)
    assert called == ["Primary", "Backup"]
    assert trace.provider == "Backup"


def test_client_raises_when_all_providers_fail(monkeypatch):
    client = LLMClient([ProviderConfig("Only", "https://example.invalid", "k", "m")])
    monkeypatch.setattr(client, "_call_provider", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down")))
    with pytest.raises(LLMError, match="All providers failed"):
        client.complete_json("baseline", [], BaselineOutput)


def test_pdf_and_visuals_render(advisor, profile):
    report = advisor.run(profile)
    pdf = build_pdf(report, "Asha")
    assert pdf[:4] == b"%PDF" and len(pdf) > 5000
    dot = tot_tree_dot(report)
    assert dot.startswith("digraph") and dot.count("_plan") >= 3
    assert "digraph" in pipeline_dot()
    assert len(score_bar_chart(report).data[0].y) == 7
    assert criteria_heatmap(report).data[0].z
