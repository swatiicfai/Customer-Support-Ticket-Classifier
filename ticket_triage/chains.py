"""Steps 5-10: Parallel Analysis Chains, RunnableBranch Routing, Support Ticket Builder, and Graph."""

from __future__ import annotations

import re
from typing import Any, Mapping, Union

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import (
    Runnable,
    RunnableBranch,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)

from ticket_triage.config import configure_llm
from ticket_triage.prompts import (
    BILLING_REPLY_PROMPT,
    CATEGORY_PROMPT,
    CLARIFICATION_REPLY_PROMPT,
    CRITICAL_REPLY_PROMPT,
    GENERAL_REPLY_PROMPT,
    SAFETY_SPAM_PROMPT,
    SENTIMENT_PROMPT,
    SEVERITY_PROMPT,
    TECHNICAL_REPLY_PROMPT,
    TOPICS_PROMPT,
    category_parser,
    safety_parser,
    sentiment_parser,
    severity_parser,
    str_parser,
    topics_parser,
)
from ticket_triage.schemas import ParsedTicket, SupportTicket

_FIELD_PREFIX_RE = re.compile(
    r"^(ticket_id|channel|ticket_text|subject|message)\s*:\s*(.*)$", re.IGNORECASE
)


def parse_ticket_input(raw_input: Union[str, Mapping[str, Any], ParsedTicket]) -> dict[str, Any]:
    """Normalize plain-text, key-value, or dict ticket inputs into prompt-ready fields."""
    if isinstance(raw_input, ParsedTicket):
        return raw_input.model_dump()

    if isinstance(raw_input, Mapping):
        ticket_id = str(raw_input.get("ticket_id") or "").strip() or None
        channel = str(raw_input.get("channel") or "").strip() or None
        ticket_text = str(
            raw_input.get("ticket_text")
            or raw_input.get("text")
            or raw_input.get("message")
            or ""
        ).strip()
        return ParsedTicket(
            ticket_id=ticket_id,
            channel=channel,
            ticket_text=ticket_text,
            raw_input=str(raw_input),
        ).model_dump()

    raw = str(raw_input or "").strip()
    if not raw:
        return ParsedTicket(ticket_text="", raw_input="").model_dump()

    lines = raw.splitlines()
    ticket_id = None
    channel = None
    text_lines: list[str] = []
    in_ticket_text = False
    saw_structured_field = False

    for line in lines:
        match = _FIELD_PREFIX_RE.match(line)
        if match:
            key = match.group(1).lower()
            val = match.group(2).strip()
            saw_structured_field = True
            if key == "ticket_id":
                ticket_id = val or None
                in_ticket_text = False
                continue
            if key == "channel":
                channel = val or None
                in_ticket_text = False
                continue
            if key in {"ticket_text", "message", "subject"}:
                if val:
                    text_lines.append(val)
                in_ticket_text = True
                continue
        if in_ticket_text or not saw_structured_field:
            text_lines.append(line)

    ticket_text = "\n".join(text_lines).strip()
    if not ticket_text and not saw_structured_field:
        ticket_text = raw

    return ParsedTicket(
        ticket_id=ticket_id,
        channel=channel,
        ticket_text=ticket_text,
        raw_input=raw,
    ).model_dump()


def build_parallel_analysis_chain(llm: BaseChatModel) -> Runnable:
    """Steps 5 & 6: Build individual analysis chains and combine via RunnableParallel."""
    category_chain = CATEGORY_PROMPT | llm | category_parser
    sentiment_chain = SENTIMENT_PROMPT | llm | sentiment_parser
    severity_chain = SEVERITY_PROMPT | llm | severity_parser
    safety_chain = SAFETY_SPAM_PROMPT | llm | safety_parser
    topics_chain = TOPICS_PROMPT | llm | topics_parser

    return RunnableParallel(
        ticket=RunnablePassthrough(),
        category=category_chain,
        sentiment=sentiment_chain,
        severity=severity_chain,
        safety=safety_chain,
        topics=topics_chain,
    )


def _merge_analysis_state(bundle: dict[str, Any]) -> dict[str, Any]:
    """Flatten parallel analysis outputs and enforce deterministic grounding invariants."""
    ticket = bundle["ticket"]
    cat = bundle["category"]
    sent = bundle["sentiment"]
    sev = bundle["severity"]
    saf = bundle["safety"]
    topics = [t.strip() for t in (bundle.get("topics") or []) if t and t.strip()]

    ticket_text = (ticket.get("ticket_text") or "").strip()
    is_vague = sev.is_vague or not ticket_text
    is_spam = saf.is_spam or cat.category == "Spam"
    prompt_injection = saf.prompt_injection_detected

    category = cat.category
    if is_spam or prompt_injection:
        category = "Spam"
    elif is_vague:
        category = "General"

    severity = sev.severity
    if is_vague and not (sev.legal_threat or sev.social_media_threat or sev.safety_or_security_risk):
        severity = "Low"

    return {
        "ticket_id": ticket.get("ticket_id"),
        "channel": ticket.get("channel"),
        "ticket_text": ticket_text or "(empty)",
        "category": category,
        "category_reasoning": cat.reasoning,
        "sentiment": sent.sentiment,
        "sarcasm_detected": sent.sarcasm_detected,
        "language_style": sent.language_style,
        "severity": severity,
        "is_vague": is_vague,
        "legal_threat": sev.legal_threat,
        "social_media_threat": sev.social_media_threat,
        "safety_or_security_risk": sev.safety_or_security_risk,
        "is_spam": is_spam,
        "prompt_injection_detected": prompt_injection,
        "risk_reason": saf.risk_reason,
        "topics": ", ".join(topics) if topics else "general_inquiry",
        "topics_list": topics or ["general_inquiry"],
    }


def build_reply_router(llm: BaseChatModel) -> Runnable:
    """Steps 7 & 8: Build reply generation chains and connect via RunnableBranch."""

    def _wrap_reply(branch_name: str, prompt: Any) -> Runnable:
        return (
            prompt
            | llm
            | str_parser
            | RunnableLambda(
                lambda reply: {
                    "routing_branch": branch_name,
                    "generated_reply": reply.strip(),
                }
            )
        )

    spam_security_chain = RunnableLambda(
        lambda state: {
            "routing_branch": "spam_or_security_filter",
            "generated_reply": (
                "[NO PUBLIC REPLY — Quarantined by Spam & Security Filter]"
            ),
        }
    )
    critical_reply_chain = _wrap_reply("critical_escalation_reply", CRITICAL_REPLY_PROMPT)
    clarification_reply_chain = _wrap_reply("vague_clarification_reply", CLARIFICATION_REPLY_PROMPT)
    billing_reply_chain = _wrap_reply("billing_support_reply", BILLING_REPLY_PROMPT)
    technical_reply_chain = _wrap_reply("technical_support_reply", TECHNICAL_REPLY_PROMPT)
    general_reply_chain = _wrap_reply("general_support_reply", GENERAL_REPLY_PROMPT)

    return RunnableBranch(
        (
            lambda x: x["is_spam"] or x["prompt_injection_detected"],
            spam_security_chain,
        ),
        (
            lambda x: (
                x["severity"] == "Critical"
                or x["legal_threat"]
                or x["social_media_threat"]
                or x["safety_or_security_risk"]
            ),
            critical_reply_chain,
        ),
        (
            lambda x: x["is_vague"],
            clarification_reply_chain,
        ),
        (
            lambda x: x["category"] == "Billing",
            billing_reply_chain,
        ),
        (
            lambda x: x["category"] == "Technical",
            technical_reply_chain,
        ),
        general_reply_chain,
    )


def _create_support_ticket(payload: dict[str, Any]) -> SupportTicket:
    """Step 9: Assemble the final structured SupportTicket from analysis + reply."""
    state = payload["analysis"]
    reply_info = payload["reply"]

    is_urgent = (
        state["prompt_injection_detected"]
        or state["severity"] == "Critical"
        or state["legal_threat"]
        or state["social_media_threat"]
        or state["safety_or_security_risk"]
    )

    if is_urgent:
        priority = "URGENT"
    elif state["is_spam"] or state["is_vague"] or state["severity"] == "Low":
        priority = "Low"
    elif state["severity"] == "High":
        priority = "High"
    else:
        priority = "Medium"

    if state["is_spam"] or state["prompt_injection_detected"]:
        assigned_team = "Spam & Security Filter"
    elif is_urgent:
        assigned_team = "Escalation Team"
    elif state["category"] == "Billing":
        assigned_team = "Billing Support"
    elif state["category"] == "Technical":
        assigned_team = "Technical Support"
    else:
        assigned_team = "General Support"

    human_review_required = bool(
        priority in {"URGENT", "High"}
        or state["prompt_injection_detected"]
        or state["is_vague"]
        or state["sarcasm_detected"]
        or state["language_style"] != "English"
    )

    generated_reply = reply_info["generated_reply"]

    return SupportTicket(
        ticket_id=state["ticket_id"],
        channel=state["channel"],
        original_text=state["ticket_text"],
        category=state["category"],
        priority=priority,
        assigned_team=assigned_team,
        human_review_required=human_review_required,
        sentiment=state["sentiment"],
        severity=state["severity"],
        sarcasm_detected=state["sarcasm_detected"],
        language_style=state["language_style"],
        is_spam=state["is_spam"],
        is_vague=state["is_vague"],
        prompt_injection_detected=state["prompt_injection_detected"],
        legal_threat=state["legal_threat"],
        social_media_threat=state["social_media_threat"],
        safety_or_security_risk=state["safety_or_security_risk"],
        topics=state["topics_list"],
        routing_branch=reply_info["routing_branch"],
        generated_reply=generated_reply,
        routing_queue=assigned_team,
        response_draft=generated_reply,
    )


def build_ticket_triage_chain(llm: BaseChatModel | None = None) -> Runnable:
    """Step 10: Integrate preprocessing, parallel analysis, conditional routing, and ticket creation."""
    active_llm = llm or configure_llm()
    parallel_analysis = build_parallel_analysis_chain(active_llm)
    reply_router = build_reply_router(active_llm)

    return (
        RunnableLambda(parse_ticket_input)
        | parallel_analysis
        | RunnableLambda(_merge_analysis_state)
        | RunnableParallel(
            analysis=RunnablePassthrough(),
            reply=reply_router,
        )
        | RunnableLambda(_create_support_ticket)
    )


def render_workflow_graph(llm: BaseChatModel | None = None) -> str:
    """Render the complete LangChain Runnable workflow as ASCII via grandalf."""
    chain = build_ticket_triage_chain(llm=llm)
    return chain.get_graph().draw_ascii()


def triage_ticket(
    raw_input: Union[str, Mapping[str, Any], ParsedTicket],
    llm: BaseChatModel | None = None,
) -> SupportTicket:
    """Execute the full end-to-end ticket triage workflow for a single input."""
    chain = build_ticket_triage_chain(llm=llm)
    return chain.invoke(raw_input)
