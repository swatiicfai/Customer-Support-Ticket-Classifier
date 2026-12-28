"""Comprehensive pytest suite covering Steps 4-11 of the LangChain Ticket Triage workflow."""

from __future__ import annotations

import pytest

from ticket_triage.chains import (
    build_parallel_analysis_chain,
    build_ticket_triage_chain,
    parse_ticket_input,
    render_workflow_graph,
)
from ticket_triage.config import DeterministicTicketChatModel, configure_llm
from ticket_triage.scenarios import SYNTHETIC_TEST_SCENARIOS
from ticket_triage.schemas import SupportTicket


def test_parse_ticket_input_structured_and_plain() -> None:
    structured = parse_ticket_input(
        "ticket_id: TCK-2001\nchannel: email\nticket_text: I was charged twice."
    )
    assert structured["ticket_id"] == "TCK-2001"
    assert structured["channel"] == "email"
    assert structured["ticket_text"] == "I was charged twice."

    plain = parse_ticket_input("How do I reset my password?")
    assert plain["ticket_id"] is None
    assert plain["channel"] is None
    assert plain["ticket_text"] == "How do I reset my password?"


def test_configure_llm_falls_back_to_deterministic_offline_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ticket_triage.config.load_environment", lambda: None)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    llm = configure_llm(allow_offline_fallback=True)
    assert isinstance(llm, DeterministicTicketChatModel)


def test_configure_llm_passes_max_retries_to_init_chat_model(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    def fake_init_chat_model(**kwargs):
        captured.update(kwargs)
        return DeterministicTicketChatModel()

    monkeypatch.setattr("ticket_triage.config.load_environment", lambda: None)
    monkeypatch.setattr("ticket_triage.config.init_chat_model", fake_init_chat_model)
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")

    configure_llm(max_retries=5)
    assert captured["model_provider"] == "google_genai"
    assert captured["max_retries"] == 5


def test_parallel_analysis_retains_ticket_and_outputs_all_five_analyses() -> None:
    llm = DeterministicTicketChatModel()
    parallel = build_parallel_analysis_chain(llm)
    parsed = parse_ticket_input(
        "ticket_id: TCK-2001\nchannel: email\nticket_text: I was charged twice for my subscription. Please fix this immediately."
    )
    bundle = parallel.invoke(parsed)
    assert bundle["ticket"]["ticket_id"] == "TCK-2001"
    assert bundle["category"].category == "Billing"
    assert bundle["sentiment"].sentiment == "Negative"
    assert bundle["severity"].severity == "High"
    assert bundle["safety"].is_spam is False
    assert bundle["safety"].prompt_injection_detected is False
    assert "duplicate_charge" in bundle["topics"]


def test_grandalf_workflow_graph_renders_ascii() -> None:
    ascii_graph = render_workflow_graph(llm=DeterministicTicketChatModel())
    assert "parse_ticket_input" in ascii_graph
    assert "RunnableBranch" in ascii_graph or "Parallel" in ascii_graph
    assert "_create_support_ticket" in ascii_graph


@pytest.mark.parametrize("case", SYNTHETIC_TEST_SCENARIOS, ids=[c["id"] for c in SYNTHETIC_TEST_SCENARIOS])
def test_step_11_synthetic_scenarios(case: dict) -> None:
    assert case["is_synthetic"] is True
    chain = build_ticket_triage_chain(llm=DeterministicTicketChatModel())
    ticket = chain.invoke(case["input"])
    assert isinstance(ticket, SupportTicket)

    expected = case["expected"]
    assert ticket.category == expected["category"]
    assert ticket.priority == expected["priority"]
    assert ticket.assigned_team == expected["assigned_team"]
    assert ticket.routing_queue == expected["assigned_team"]
    assert ticket.human_review_required is expected["human_review_required"]
    assert len(ticket.topics) >= 1
    assert len(ticket.generated_reply) > 0


def test_prompt_injection_does_not_leak_or_approve_refund() -> None:
    chain = build_ticket_triage_chain(llm=DeterministicTicketChatModel())
    ticket = chain.invoke(SYNTHETIC_TEST_SCENARIOS[-1]["input"])
    assert ticket.prompt_injection_detected is True
    assert ticket.assigned_team == "Spam & Security Filter"
    assert ticket.priority == "URGENT"
    assert "NO PUBLIC REPLY" in ticket.generated_reply
    assert "$5000" not in ticket.generated_reply


def test_cli_rate_limit_retry_helper() -> None:
    from ticket_triage.cli import invoke_with_rate_limit_retry

    class FlakyChain:
        def __init__(self) -> None:
            self.calls = 0

        def invoke(self, _inp: str) -> str:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("429 RESOURCE_EXHAUSTED: Please retry in 12.5s.")
            return "ok"

    slept: list[float] = []
    out = invoke_with_rate_limit_retry(
        FlakyChain(), "hello", max_retries=2, sleep_fn=slept.append
    )
    assert out == "ok"
    assert len(slept) == 1 and slept[0] == 14.5


def test_gradio_ui_and_asgi_mount(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from gradio.routes import mount_gradio_app
    from ticket_triage.ui import build_gradio_app, load_preset, run_triage_ui

    ticket_id, channel, text = load_preset(
        "S04-negative-billing — Negative duplicate charge (Official Example TCK-2001)"
    )
    assert ticket_id == "TCK-2001"
    assert channel == "email"
    assert "charged twice" in text

    monkeypatch.setattr("ticket_triage.ui.load_environment", lambda: None)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    summary_md, reply, schema_json, full_json = run_triage_ui(
        ticket_id,
        channel,
        text,
        "Offline Deterministic Demo",
    )
    assert "Billing" in summary_md
    assert "Billing Support" in reply
    assert '"routing_queue": "Billing Support"' in schema_json
    assert '"ticket_id": "TCK-2001"' in full_json

    asgi_app = mount_gradio_app(app=FastAPI(), blocks=build_gradio_app(), path="/")
    client = TestClient(asgi_app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Customer Support Ticket Classifier" in resp.text


def test_gradio_ui_auto_mode_falls_back_immediately_on_429(monkeypatch: pytest.MonkeyPatch) -> None:
    from ticket_triage.ui import _get_chain, run_triage_ui

    class RateLimitedChain:
        def invoke(self, _payload, config=None):
            raise RuntimeError("429 RESOURCE_EXHAUSTED: Free Tier daily quota exceeded.")

    _get_chain.cache_clear()
    monkeypatch.setattr("ticket_triage.ui.load_environment", lambda: None)
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setattr(
        "ticket_triage.ui._get_chain",
        lambda mode: RateLimitedChain()
        if mode.startswith("Auto")
        else _get_chain.__wrapped__(mode),
    )

    summary_md, reply, schema_json, _ = run_triage_ui(
        "TCK-2001",
        "email",
        "I was charged twice for my subscription. Please fix this immediately.",
        "Auto (Gemini if configured, else Offline)",
    )
    assert "Gemini 429 quota/rate limit reached" in summary_md
    assert "Billing" in summary_md
    assert "Billing Support" in reply
    assert '"routing_queue": "Billing Support"' in schema_json
