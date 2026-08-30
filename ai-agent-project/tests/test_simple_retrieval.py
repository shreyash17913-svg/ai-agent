from pathlib import Path

from app.retrieval import (
    KnowledgeBaseLoader,
    PolicyAwareRetriever,
    SimpleRetriever,
)


KNOWLEDGE_BASE_PATH = (
    Path(__file__).resolve().parents[1]
    / "knowledge-base"
)


def build_retriever():
    loader = KnowledgeBaseLoader(
        KNOWLEDGE_BASE_PATH
    )

    chunks = loader.load()

    return SimpleRetriever(chunks)


def test_returns_policy_can_be_retrieved():
    retriever = build_retriever()

    results = retriever.search(
        "How many days do I have to return an item?"
    )

    assert results

    filenames = [
        result.chunk.filename
        for result in results
    ]

    assert (
        "01-returns-policy-current.md"
        in filenames
    )


def test_shipping_query_finds_shipping_information():
    retriever = build_retriever()

    results = retriever.search(
        "How long does shipping take?"
    )

    assert results

    assert any(
        "shipping"
        in result.chunk.text.lower()
        or "shipping"
        in result.chunk.heading.lower()
        for result in results
    )


def test_retrieval_result_contains_score():
    retriever = build_retriever()

    results = retriever.search(
        "warranty for drinkware"
    )

    assert results

    assert all(
        result.score > 0
        for result in results
    )


def test_active_policy_is_ranked_above_legacy_policy():
    loader = KnowledgeBaseLoader(
        KNOWLEDGE_BASE_PATH
    )

    chunks = loader.load()

    base_retriever = SimpleRetriever(chunks)

    retriever = PolicyAwareRetriever(
        base_retriever
    )

    results = retriever.search(
        "How many days do I have to return an item?"
    )

    assert results

    first = results[0].chunk

    assert (
        first.filename
        == "01-returns-policy-current.md"
    )

    assert first.status == "active"

    assert (
        first.policy_authority
        == "official"
    )