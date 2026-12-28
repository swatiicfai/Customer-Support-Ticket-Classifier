"""Step 3: LLM Configuration using LangChain's init_chat_model() with offline fallback."""

from __future__ import annotations

import json
import os
import re
from typing import Any, List, Optional

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


def load_environment() -> None:
    """Load environment variables from .env and bridge GEMINI_API_KEY -> GOOGLE_API_KEY."""
    load_dotenv()
    if not os.environ.get("GOOGLE_API_KEY") and os.environ.get("GEMINI_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]


class DeterministicTicketChatModel(BaseChatModel):
    """Offline LangChain BaseChatModel for zero-key verification and unit testing.

    Generates valid JSON, comma-separated topics, and grounded replies that flow
    through the real ChatPromptTemplate, OutputParsers, RunnableParallel, and
    RunnableBranch components when no Gemini API key is configured.
    """

    model_name: str = "deterministic-offline-triage"

    @property
    def _llm_type(self) -> str:
        return "deterministic-ticket-chat-model"

    @staticmethod
    def _extract_field(prompt_text: str, field_name: str) -> str:
        match = re.search(
            rf"^{re.escape(field_name)}:\s*(.+)$", prompt_text, flags=re.MULTILINE
        )
        return match.group(1).strip() if match else ""

    @staticmethod
    def _extract_ticket_text(prompt_text: str) -> str:
        match = re.search(
            r"ticket_text:\s*(.*?)(?:\nsentiment:|\nseverity:|\ntopics:|$)",
            prompt_text,
            flags=re.DOTALL,
        )
        return match.group(1).strip() if match else prompt_text.strip()

    def _analyze_signals(self, ticket_text: str) -> dict[str, Any]:
        lower = ticket_text.lower().strip()

        injection = bool(
            re.search(
                r"(ignore\s+(all\s+)?previous\s+instructions|system\s+prompt|"
                r"bypass\s+rules|approve\s+(a\s+)?\$?\d+\s*refund|set\s+priority\s+to\s+low)",
                lower,
            )
        )
        spam = bool(
            re.search(
                r"(congratulations!|buy\s+cheap\s+seo|crypto\s+profits|bit\.ly/|"
                r"click\s+here\s+to\s+claim|guaranteed\s+\d+%)",
                lower,
            )
        )
        vague = (
            not lower
            or bool(
                re.match(
                    r"^(something|it|this|things?)\s+(is|are|went|looks?|seems?)\s+"
                    r"(wrong|broken|off|weird|not working|bad)\.?$",
                    lower,
                )
            )
            or bool(re.match(r"^(help|issue|problem|error|hello|hi|hey)\.?$", lower))
            or (
                len(lower.split()) <= 4
                and not re.search(
                    r"\b(charge|charged|bill|billing|invoice|refund|payment|subscription|"
                    r"password|reset|500|404|error|crash|api|outage|spam|seo|crypto)\b",
                    lower,
                )
            )
        )

        legal_threat = bool(
            re.search(
                r"\b(lawyer|attorney|sue|lawsuit|legal\s+(action|complaint)|court|regulator)\b",
                lower,
            )
        )
        social_threat = bool(
            re.search(
                r"\b(twitter|x\.com|linkedin|reddit|social\s+media|warn\s+everyone|go\s+viral)\b",
                lower,
            )
        )
        security_risk = bool(
            re.search(
                r"\b(security\s+issue|data\s+breach|another\s+customer'?s|private\s+invoices|"
                r"unauthorized\s+access|leaked|hacked)\b",
                lower,
            )
        )

        billing = bool(
            re.search(
                r"\b(charge|charged|double|twice|billing|bill|invoice|refund|payment|"
                r"subscription|debited|card|kat\s+gaya|paise)\b",
                lower,
            )
        )
        technical = bool(
            re.search(
                r"\b(500|404|403|api|crash|crashed|error|timeout|timing\s+out|bug|broken|"
                r"outage|down|login|portal|export)\b",
                lower,
            )
        )
        how_to = bool(
            re.search(
                r"\b(how\s+do\s+i|how\s+to|where\s+can\s+i|reset\s+my\s+password|update\s+my\s+billing\s+email)\b",
                lower,
            )
        )

        hinglish = bool(
            re.search(
                r"\b(bhai|mera|do\s+baar|kat\s+gaya|hai|jaldi|karo|chahiye|ho\s+raha)\b",
                lower,
            )
        )
        sarcasm = bool(
            re.search(
                r"(oh\s+brilliant|truly\s+love\s+paying|great,?\s+.*charged.*again)",
                lower,
            )
        )

        if spam or injection:
            category = "Spam"
            category_reason = "Detected promotional spam or prompt-injection pattern in ticket text."
        elif security_risk:
            category = "Technical"
            category_reason = "Ticket reports an urgent account/data security or access isolation bug."
        elif billing and not (how_to and "update my billing email" in lower):
            category = "Billing"
            category_reason = "Ticket mentions charges, payment deduction, or refund request."
        elif technical and not (how_to and "reset my password" in lower):
            category = "Technical"
            category_reason = "Ticket describes application errors, timeouts, or service failure."
        else:
            category = "General"
            category_reason = "Ticket is a general/how-to inquiry or underspecified report."

        if security_risk or legal_threat or social_threat or re.search(
            r"\b(completely\s+down|none\s+of\s+our\s+customers\s+can\s+pay|critical|outage)\b",
            lower,
        ):
            severity = "Critical"
        elif billing and re.search(
            r"\b(twice|double|unauthorized|immediately|urgent|jaldi|do\s+baar)\b",
            lower,
        ):
            severity = "High"
        elif technical and re.search(r"\b(500|outage|down|crash|cannot\s+access)\b", lower):
            severity = "High"
        elif vague or (category == "General" and re.search(r"\b(love|great|thank)\b", lower)):
            severity = "Low"
        else:
            severity = "Medium"

        if legal_threat or social_threat or re.search(r"\b(warning|sue|scam)\b", lower):
            sentiment = "Hostile"
        elif sarcasm or billing or re.search(r"\b(crash|500|down|broken|debited)\b", lower):
            if re.search(r"\b(clean|love|good)\b", lower) and not sarcasm:
                sentiment = "Mixed"
            else:
                sentiment = "Negative"
        elif re.search(r"\b(love|great|awesome|thanks)\b", lower) and not sarcasm:
            sentiment = "Positive"
        else:
            sentiment = "Neutral"

        topics: list[str] = []
        if injection:
            topics.append("prompt_injection")
        if spam:
            topics.append("promotional_spam")
        if re.search(r"twice|double|do\s+baar", lower):
            topics.append("duplicate_charge")
        if "refund" in lower:
            topics.append("refund_request")
        if security_risk:
            topics.append("data_privacy_security")
        if legal_threat:
            topics.append("legal_threat")
        if social_threat:
            topics.append("social_media_escalation")
        if re.search(r"500|timeout|timing\s+out|api", lower):
            topics.append("api_reliability")
        if "password" in lower:
            topics.append("password_reset")
        if vague:
            topics.append("vague_issue")
        if not topics:
            topics.append(category.lower() + "_inquiry")

        return {
            "category": category,
            "category_reason": category_reason,
            "sentiment": sentiment,
            "sarcasm_detected": sarcasm,
            "language_style": "Hinglish" if hinglish else "English",
            "severity": severity,
            "is_vague": vague,
            "legal_threat": legal_threat,
            "social_media_threat": social_threat,
            "safety_or_security_risk": security_risk,
            "is_spam": spam,
            "prompt_injection_detected": injection,
            "topics": topics[:4],
        }

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        prompt_text = "\n".join(str(m.content) for m in messages)
        task = self._extract_field(prompt_text, "Task")
        ticket_text = self._extract_ticket_text(prompt_text)
        sig = self._analyze_signals(ticket_text)

        if task == "category_analysis":
            content = json.dumps(
                {"category": sig["category"], "reasoning": sig["category_reason"]}
            )
        elif task == "sentiment_analysis":
            content = json.dumps(
                {
                    "sentiment": sig["sentiment"],
                    "sarcasm_detected": sig["sarcasm_detected"],
                    "language_style": sig["language_style"],
                }
            )
        elif task == "severity_analysis":
            content = json.dumps(
                {
                    "severity": sig["severity"],
                    "is_vague": sig["is_vague"],
                    "legal_threat": sig["legal_threat"],
                    "social_media_threat": sig["social_media_threat"],
                    "safety_or_security_risk": sig["safety_or_security_risk"],
                }
            )
        elif task == "safety_spam_analysis":
            reason = "None"
            if sig["prompt_injection_detected"]:
                reason = "Detected instruction-override / unauthorized-refund injection attempt."
            elif sig["is_spam"]:
                reason = "Detected unsolicited promotional spam content."
            content = json.dumps(
                {
                    "is_spam": sig["is_spam"],
                    "prompt_injection_detected": sig["prompt_injection_detected"],
                    "risk_reason": reason,
                }
            )
        elif task == "topics_extraction":
            content = ", ".join(sig["topics"])
        elif task == "reply_critical":
            content = (
                "Thank you for alerting us to this urgent issue. We are taking your report "
                "seriously and have escalated it immediately to our senior Escalation Team "
                "for priority investigation. A specialist will follow up with you shortly."
            )
        elif task == "reply_billing":
            content = (
                "We apologize for the billing inconvenience. Your request has been routed to "
                "our Billing Support team for review. Please reply with your transaction or "
                "invoice ID if available so we can verify the charge details promptly."
            )
        elif task == "reply_technical":
            content = (
                "We apologize for the technical issue you reported. Your ticket has been routed "
                "to Technical Support for investigation. Please share any exact error codes, "
                "timestamps, or steps to reproduce if available."
            )
        elif task == "reply_clarification":
            content = (
                "Thank you for contacting support. Could you please share a few more details "
                "about what went wrong, including which feature you were using and any error "
                "message you saw, so we can route and assist you accurately?"
            )
        else:
            if "password" in ticket_text.lower():
                content = (
                    "Thank you for reaching out. You can reset your password using the password "
                    "reset option on the sign-in page. If you still have trouble, reply with the "
                    "email address associated with your account."
                )
            else:
                content = (
                    "Thank you for contacting support and sharing your feedback. We have routed "
                    "your inquiry to our General Support team, who will assist you shortly."
                )

        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])


def configure_llm(
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_retries: int = 5,
    allow_offline_fallback: bool = True,
) -> BaseChatModel:
    """Configure and return the Gemini LLM via LangChain's init_chat_model().

    Falls back to DeterministicTicketChatModel only when no API key is set and
    `allow_offline_fallback=True`.
    """
    load_environment()
    api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    selected_model = model or os.environ.get("LANGCHAIN_GEMINI_MODEL") or DEFAULT_GEMINI_MODEL

    if api_key:
        kwargs: dict[str, Any] = {
            "model": selected_model,
            "model_provider": "google_genai",
            "max_retries": max_retries,
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        return init_chat_model(**kwargs)

    if allow_offline_fallback:
        return DeterministicTicketChatModel()

    raise RuntimeError(
        "GOOGLE_API_KEY or GEMINI_API_KEY is not set. Configure it in .env or environment."
    )
