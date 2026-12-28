"""Interactive Gradio UI for the Customer Support Ticket Classifier & Triage Assistant."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any

import gradio as gr

from ticket_triage.chains import build_ticket_triage_chain
from ticket_triage.config import DeterministicTicketChatModel, configure_llm, load_environment
from ticket_triage.scenarios import SYNTHETIC_TEST_SCENARIOS

_PRESET_CHOICES = [f"{item['id']} — {item['scenario']}" for item in SYNTHETIC_TEST_SCENARIOS]
_PRESET_BY_LABEL = {label: item for label, item in zip(_PRESET_CHOICES, SYNTHETIC_TEST_SCENARIOS)}


def _is_rate_limit_error(exc: Exception) -> bool:
    """Return True when an exception indicates a Gemini 429 rate-limit or quota error."""
    msg = str(exc)
    return (
        "429" in msg
        or "RESOURCE_EXHAUSTED" in msg
        or "RateLimit" in type(exc).__name__
    )


@lru_cache(maxsize=4)
def _get_chain(mode: str):
    """Build and cache the LangChain runnable for the selected inference mode."""
    if mode == "Offline Deterministic Demo":
        return build_ticket_triage_chain(llm=DeterministicTicketChatModel())
    if mode == "Live Gemini (requires GOOGLE_API_KEY)":
        llm = configure_llm(max_retries=1, allow_offline_fallback=False)
        return build_ticket_triage_chain(llm=llm)
    llm = configure_llm(max_retries=0, allow_offline_fallback=True)
    return build_ticket_triage_chain(llm=llm)


def _format_ticket_payload(ticket_id: str, channel: str, ticket_text: str) -> Any:
    """Build structured dict or pass raw key-value ticket text cleanly."""
    raw = (ticket_text or "").strip()
    tid = (ticket_id or "").strip()
    ch = (channel or "").strip()
    if not tid and not ch:
        return raw
    return {
        "ticket_id": tid or None,
        "channel": ch or None,
        "ticket_text": raw,
    }


def load_preset(preset_label: str) -> tuple[str, str, str]:
    """Populate input fields from a synthetic preset scenario."""
    item = _PRESET_BY_LABEL.get(preset_label)
    if not item:
        return "", "", ""
    raw = item["input"]
    lines = raw.splitlines()
    ticket_id = ""
    channel = ""
    body_lines: list[str] = []
    for line in lines:
        lower = line.lower()
        if lower.startswith("ticket_id:"):
            ticket_id = line.split(":", 1)[1].strip()
        elif lower.startswith("channel:"):
            channel = line.split(":", 1)[1].strip()
        elif lower.startswith("ticket_text:"):
            first = line.split(":", 1)[1].strip()
            if first:
                body_lines.append(first)
        else:
            body_lines.append(line)
    return ticket_id, channel, "\n".join(body_lines).strip()


def run_triage_ui(
    ticket_id: str,
    channel: str,
    ticket_text: str,
    mode: str,
) -> tuple[str, str, str, str]:
    """Execute the end-to-end LangChain triage pipeline and format UI outputs."""
    if not (ticket_text or "").strip():
        return (
            "Please enter a customer support ticket message or load a preset.",
            "",
            "{}",
            "{}",
        )

    load_environment()
    payload = _format_ticket_payload(ticket_id, channel, ticket_text)
    has_key = bool(os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"))
    used_rate_limit_fallback = False

    try:
        chain = _get_chain(mode)
        ticket = chain.invoke(payload, config={"max_concurrency": 2})
    except Exception as exc:  # noqa: BLE001
        if mode == "Auto (Gemini if configured, else Offline)" and _is_rate_limit_error(exc):
            ticket = _get_chain("Offline Deterministic Demo").invoke(payload)
            used_rate_limit_fallback = True
        elif _is_rate_limit_error(exc):
            msg = (
                "Gemini API Free Tier rate limit or daily quota reached (`429 RESOURCE_EXHAUSTED`). "
                "Switch **Inference Mode** to **Auto** or **Offline Deterministic Demo** for instant triage."
            )
            return f"**Rate Limit / Quota Reached:** {msg}", "", "{}", json.dumps({"error": msg}, indent=2)
        else:
            return f"**Error:** {exc}", "", "{}", json.dumps({"error": str(exc)}, indent=2)

    if mode == "Offline Deterministic Demo":
        active_provider = "Offline Deterministic Demo (`DeterministicTicketChatModel`)"
    elif used_rate_limit_fallback:
        active_provider = "Offline Deterministic Fallback (`Gemini 429 quota/rate limit reached`)"
    elif has_key:
        active_provider = "Live Gemini (`init_chat_model`)"
    else:
        active_provider = "Offline Deterministic Demo (`DeterministicTicketChatModel`)"

    flags = [
        name
        for name, active in [
            ("Spam", ticket.is_spam),
            ("Prompt Injection", ticket.prompt_injection_detected),
            ("Vague", ticket.is_vague),
            ("Sarcasm", ticket.sarcasm_detected),
            ("Legal Threat", ticket.legal_threat),
            ("Social Media Threat", ticket.social_media_threat),
            ("Safety/Security Risk", ticket.safety_or_security_risk),
        ]
        if active
    ]
    flags_text = ", ".join(flags) if flags else "None"

    summary_md = "\n".join(
        [
            f"### Triage Summary ({active_provider})",
            f"- **Category:** `{ticket.category}`",
            f"- **Priority:** `{ticket.priority}`",
            f"- **Routing Queue / Team:** `{ticket.assigned_team}`",
            f"- **Human Review Required:** `{ticket.human_review_required}`",
            f"- **Sentiment / Severity:** `{ticket.sentiment}` / `{ticket.severity}` (`{ticket.language_style}`)",
            f"- **Topics:** `{', '.join(ticket.topics)}`",
            f"- **Routing Branch:** `{ticket.routing_branch}`",
            f"- **Detected Risk Flags:** `{flags_text}`",
        ]
    )

    expected_schema = {
        "category": ticket.category,
        "priority": ticket.priority,
        "routing_queue": ticket.routing_queue,
        "response_draft": ticket.response_draft,
    }

    return (
        summary_md,
        ticket.generated_reply,
        json.dumps(expected_schema, indent=2),
        json.dumps(ticket.model_dump(), indent=2),
    )


def build_gradio_app() -> gr.Blocks:
    """Create the Gradio Blocks interface for local or Modal ASGI hosting."""
    load_environment()
    has_key = bool(os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"))
    status_badge = (
        "Live Gemini API key detected"
        if has_key
        else "No Gemini key configured — using DeterministicTicketChatModel offline fallback"
    )

    with gr.Blocks(title="Customer Support Ticket Classifier & Triage Assistant") as demo:
        gr.Markdown(
            f"""
# Customer Support Ticket Classifier & Triage Assistant
**LangChain + Gemini End-to-End Triage Pipeline** (`RunnableParallel` + `RunnableBranch` + `SupportTicket`)  
*Runtime status:* `{status_badge}`
            """.strip()
        )

        with gr.Row():
            preset_dropdown = gr.Dropdown(
                choices=_PRESET_CHOICES,
                value=_PRESET_CHOICES[3],
                label="Synthetic Test Scenarios (Step 11)",
                scale=4,
            )
            load_btn = gr.Button("Load Preset", variant="secondary", scale=1)

        with gr.Row():
            with gr.Column(scale=1):
                ticket_id_box = gr.Textbox(
                    label="Ticket ID (optional)",
                    value="TCK-2001",
                    placeholder="e.g. TCK-2001",
                )
                channel_box = gr.Dropdown(
                    choices=["", "email", "web", "chat", "social"],
                    value="email",
                    label="Channel (optional)",
                )
                ticket_text_box = gr.Textbox(
                    label="Ticket Text",
                    lines=5,
                    value="I was charged twice for my subscription. Please fix this immediately.",
                    placeholder="Paste customer support message here...",
                )
                mode_radio = gr.Radio(
                    choices=[
                        "Auto (Gemini if configured, else Offline)",
                        "Live Gemini (requires GOOGLE_API_KEY)",
                        "Offline Deterministic Demo",
                    ],
                    value="Auto (Gemini if configured, else Offline)",
                    label="Inference Mode",
                )
                submit_btn = gr.Button("Classify & Generate Reply", variant="primary")

            with gr.Column(scale=1):
                summary_out = gr.Markdown(label="Triage Summary")
                reply_out = gr.Textbox(
                    label="Grounded Response Draft",
                    lines=5,
                )
                schema_json_out = gr.Code(
                    label="Expected Output Schema JSON",
                    language="json",
                )
                full_json_out = gr.Code(
                    label="Full SupportTicket JSON",
                    language="json",
                )

        preset_dropdown.change(
            fn=load_preset,
            inputs=[preset_dropdown],
            outputs=[ticket_id_box, channel_box, ticket_text_box],
        )
        load_btn.click(
            fn=load_preset,
            inputs=[preset_dropdown],
            outputs=[ticket_id_box, channel_box, ticket_text_box],
        )
        submit_btn.click(
            fn=run_triage_ui,
            inputs=[ticket_id_box, channel_box, ticket_text_box, mode_radio],
            outputs=[summary_out, reply_out, schema_json_out, full_json_out],
        )

    return demo


def main() -> None:
    demo = build_gradio_app()
    demo.launch()


if __name__ == "__main__":
    main()
