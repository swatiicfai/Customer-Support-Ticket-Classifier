"""CLI entrypoint for running the LangChain Customer Support Ticket Triage workflow."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ticket_triage.chains import build_ticket_triage_chain, render_workflow_graph
from ticket_triage.config import configure_llm
from ticket_triage.scenarios import SYNTHETIC_TEST_SCENARIOS


def main() -> None:
    parser = argparse.ArgumentParser(
        description="End-to-End LangChain Customer Support Ticket Classifier & Triage CLI"
    )
    parser.add_argument("--ticket", type=str, help="Single ticket string to triage.")
    parser.add_argument(
        "--scenarios",
        action="store_true",
        help="Run all 13 synthetic Step 11 test scenarios.",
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

    llm = configure_llm(allow_offline_fallback=True)
    if args.offline:
        from ticket_triage.config import DeterministicTicketChatModel

        llm = DeterministicTicketChatModel()

    if args.graph:
        print(render_workflow_graph(llm=llm))
        return

    chain = build_ticket_triage_chain(llm=llm)

    if args.scenarios:
        results = []
        for item in SYNTHETIC_TEST_SCENARIOS:
            ticket = chain.invoke(item["input"])
            results.append(
                {
                    "id": item["id"],
                    "scenario": item["scenario"],
                    "is_synthetic": item["is_synthetic"],
                    "result": ticket.model_dump(),
                }
            )
        print(json.dumps(results, indent=2))
        return

    if args.file:
        items = json.loads(Path(args.file).read_text(encoding="utf-8"))
        tickets = [chain.invoke(item).model_dump() for item in items]
        print(json.dumps(tickets, indent=2))
        return

    sample = args.ticket or SYNTHETIC_TEST_SCENARIOS[3]["input"]
    result = chain.invoke(sample)
    print(json.dumps(result.model_dump(), indent=2))


if __name__ == "__main__":
    main()
