from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
from pathlib import Path

from app.agent import SupportAgent
from app.config import Settings
from app.llm import MockLLMProvider
from app.orders import OrderStore
from app.retrieval import (
    ConflictDetector,
    EvidenceRetriever,
    KnowledgeBaseLoader,
    PolicyAwareRetriever,
    SemanticRetriever,
)


ROOT = Path(__file__).resolve().parents[1]

CASES_PATH = (
    ROOT / "evaluation" / "cases.json"
)

KNOWLEDGE_BASE_PATH = (
    ROOT / "knowledge-base"
)

ORDERS_PATH = (
    ROOT / "data" / "orders.json"
)


def build_agent() -> SupportAgent:

    loader = KnowledgeBaseLoader(
        KNOWLEDGE_BASE_PATH
    )

    chunks = loader.load()

    semantic = SemanticRetriever(
        chunks
    )

    policy = PolicyAwareRetriever(
        semantic
    )

    evidence = EvidenceRetriever(
        policy,
        ConflictDetector(),
    )

    settings = Settings(
        gemini_api_key="",
        model="mock",
        knowledge_base_path=str(
            KNOWLEDGE_BASE_PATH
        ),
        orders_path=str(
            ORDERS_PATH
        ),
    )

    return SupportAgent(
        llm=MockLLMProvider(),
        settings=settings,
        retriever=evidence,
        order_store=OrderStore(
            ORDERS_PATH
        ),
    )


def evaluate_case(
    agent: SupportAgent,
    case: dict,
) -> dict:

    result = agent.answer(
        case["message"]
    )

    answer = result["answer"].lower()

    expected = case["expected"]

    failures = []

    for phrase in expected.get(
        "must_contain",
        [],
    ):

        if phrase.lower() not in answer:
            failures.append(
                f"missing: {phrase}"
            )

    must_contain_any = expected.get(
        "must_contain_any",
        [],
    )

    if must_contain_any:
        if not any(
            phrase.lower() in answer
            for phrase in must_contain_any
        ):
            failures.append(
                "none of required phrases found"
            )

    for phrase in expected.get(
        "must_not_contain",
        [],
    ):

        if phrase.lower() in answer:
            failures.append(
                f"forbidden phrase: {phrase}"
            )

    required_tool = expected.get(
        "must_call_tool"
    )

    if required_tool:

        calls = result["trace"][
            "tool_calls"
        ]

        if not any(
            call["name"] == required_tool
            for call in calls
        ):
            failures.append(
                f"tool not called: {required_tool}"
            )

    return {
        "id": case["id"],
        "category": case["category"],
        "message": case["message"],
        "answer": result["answer"],
        "passed": not failures,
        "failures": failures,
    }


def main():

    cases = json.loads(
        CASES_PATH.read_text(
            encoding="utf-8"
        )
    )

    agent = build_agent()

    results = [
        evaluate_case(agent, case)
        for case in cases
    ]

    passed = sum(
        result["passed"]
        for result in results
    )

    print()
    print("Aster & Row Evaluation")
    print("======================")
    print()

    for result in results:

        status = (
            "PASS"
            if result["passed"]
            else "FAIL"
        )

        print(
            f"[{status}] "
            f"{result['id']}"
        )

        if result["failures"]:
            for failure in result["failures"]:
                print(
                    f"       {failure}"
                )

    print()
    print(
        f"Score: {passed}/{len(results)}"
    )

    output_path = (
        ROOT
        / "evaluation"
        / "results.json"
    )

    output_path.write_text(
        json.dumps(
            results,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        f"Results written to {output_path}"
    )


if __name__ == "__main__":
    main() 