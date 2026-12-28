"""CLI entrypoint for running the LangChain Customer Support Ticket Triage workflow."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

from ticket_triage.chains import build_ticket_triage_chain, render_workflow_graph
from ticket_triage.config import DeterministicTicketChatModel, configure_llm
from ticket_triage.scenarios import SYNTHETIC_TEST_SCENARIOS


def _extract_retry_seconds(error: Exception, default: float = 45.0) -> float:
    """Parse Gemini retryDelay/retry-in hints from a rate-limit exception message."""
    msg = str(error)
    match = re.search(r"retry\s+in\s+(\d+(?:\.\d+)?)s", msg, flags=re.IGNORECASE)
    if match:
        return max(float(match.group(1)) + 2.0, 5.0)
    return default


def invoke_with_rate_limit_retry(
    chain: Any,
    ticket_input: Any,
    max_retries: int = 3,
    sleep_fn: Any = time.sleep,
) -> Any:
    """Invoke a LangChain runnable with automatic backoff on 429 rate-limit errors."""
    for attempt in range(max_retries + 1):
        try:
            return chain.invoke(ticket_input)
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            is_rate_limit = "429" in msg or "RESOURCE_EXHAUSTED" in msg or "RateLimit" in type(exc).__name__
            if not is_rate_limit or attempt >= max_retries:
                raise
            wait_s = _extract_retry_seconds(exc)
            print(
                f"Rate limit hit (429 RESOURCE_EXHAUSTED). Waiting {wait_s:.1f}s before retry {attempt + 1}/{max_retries}...",
                file=sys.stderr,
            )
            sleep_fn(wait_s)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="End-to-End LangChain Customer Support Ticket Classifier & Triage CLI"
    )
    parser.add_argument("--ticket", type=str, help="Single ticket string to triage.")
    parser.add_argument(
        "--scenarios",
        action="store_true",
        help="Run synthetic Step 11 test scenarios.",
    )
    parser.add_argument(
        "--scenario-id",
        type=str,
        help="Run a single scenario by ID (e.g. S04-negative-billing).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of scenarios or batch items executed.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=None,
        help="Seconds to pause between tickets on live LLM (defaults to 25s on live Free Tier, 0s offline).",
    )
    parser.add_argument("--file", type=str, help="JSON file containing a list of tickets.")
    parser.add_argument(
        "--graph",
        action="store_true",
        help="Print the LangChain Runnable graph rendered with grandalf.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force deterministic offline chat model instead of Gemini API.",
    )
    args = parser.parse_args()

    llm = (
        DeterministicTicketChatModel()
        if args.offline
        else configure_llm(allow_offline_fallback=True)
    )

    if args.graph:
        print(render_workflow_graph(llm=llm))
        return

    chain = build_ticket_triage_chain(llm=llm)
    is_offline = isinstance(llm, DeterministicTicketChatModel)
    delay_s = 0.0 if is_offline else (25.0 if args.delay is None else max(0.0, args.delay))

    if args.scenario_id:
        matches = [s for s in SYNTHETIC_TEST_SCENARIOS if s["id"] == args.scenario_id]
        if not matches:
            available = ", ".join(s["id"] for s in SYNTHETIC_TEST_SCENARIOS)
            raise SystemExit(f"Unknown --scenario-id '{args.scenario_id}'. Choose from: {available}")
        item = matches[0]
        ticket = invoke_with_rate_limit_retry(chain, item["input"])
        print(
            json.dumps(
                {
                    "id": item["id"],
                    "scenario": item["scenario"],
                    "is_synthetic": item["is_synthetic"],
                    "result": ticket.model_dump(),
                },
                indent=2,
            )
        )
        return

    if args.scenarios:
        items = SYNTHETIC_TEST_SCENARIOS[: args.limit] if args.limit else SYNTHETIC_TEST_SCENARIOS
        results = []
        total = len(items)
        for idx, item in enumerate(items, start=1):
            print(f"[{idx}/{total}] Triaging {item['id']} ({item['scenario']})...", file=sys.stderr)
            ticket = invoke_with_rate_limit_retry(chain, item["input"])
            results.append(
                {
                    "id": item["id"],
                    "scenario": item["scenario"],
                    "is_synthetic": item["is_synthetic"],
                    "result": ticket.model_dump(),
                }
            )
            if idx < total and delay_s > 0:
                print(f"Pacing {delay_s:.0f}s to stay within Gemini Free Tier 15 RPM limit...", file=sys.stderr)
                time.sleep(delay_s)
        print(json.dumps(results, indent=2))
        return

    if args.file:
        items = json.loads(Path(args.file).read_text(encoding="utf-8"))
        if args.limit:
            items = items[: args.limit]
        tickets = []
        total = len(items)
        for idx, item in enumerate(items, start=1):
            print(f"[{idx}/{total}] Triaging ticket...", file=sys.stderr)
            tickets.append(invoke_with_rate_limit_retry(chain, item).model_dump())
            if idx < total and delay_s > 0:
                time.sleep(delay_s)
        print(json.dumps(tickets, indent=2))
        return

    sample = args.ticket or SYNTHETIC_TEST_SCENARIOS[3]["input"]
    result = invoke_with_rate_limit_retry(chain, sample)
    print(json.dumps(result.model_dump(), indent=2))


if __name__ == "__main__":
    main()
