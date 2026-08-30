from pathlib import Path

from app.retrieval import (
    KnowledgeBaseLoader,
    SemanticRetriever,
)
from app.retrieval import PolicyAwareRetriever

KNOWLEDGE_BASE_PATH = (
    Path(__file__).resolve().parents[1]
    / "knowledge-base"
)


def build_retriever():
    loader = KnowledgeBaseLoader(
        KNOWLEDGE_BASE_PATH
    )

    chunks = loader.load()

    return SemanticRetriever(chunks)


def test_semantic_retrieval_understands_return_question():
    retriever = build_retriever()

    results = retriever.search(
        "Can I send this item back?"
    )

    assert results

    assert any(
        result.chunk.filename
        == "01-returns-policy-current.md"
        for result in results
    )


def test_semantic_retrieval_finds_warranty():
    retriever = build_retriever()

    results = retriever.search(
        "How long is my product covered if something goes wrong?"
    )

    assert results

    assert any(
        "warranty"
        in result.chunk.text.lower()
        or "warranty"
        in result.chunk.heading.lower()
        for result in results
    )


def test_semantic_results_have_scores():
    retriever = build_retriever()

    results = retriever.search(
        "international delivery"
    )

    assert results

    assert all(
        isinstance(result.score, float)
        for result in results
    )

def test_semantic_retrieval_prefers_active_policy():
    loader = KnowledgeBaseLoader(
        KNOWLEDGE_BASE_PATH
    )

    chunks = loader.load()

    semantic_retriever = SemanticRetriever(
        chunks
    )

    retriever = PolicyAwareRetriever(
        semantic_retriever
    )

    results = retriever.search(
        "Can I send this item back?"
    )

    assert results

    first = results[0].chunk

    assert first.status == "active"
    assert first.policy_authority == "official"
    assert first.audience == "customer"