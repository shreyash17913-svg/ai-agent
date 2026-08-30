from pathlib import Path

from app.retrieval import (
    ConflictDetector,
    EvidenceRetriever,
    KnowledgeBaseLoader,
    PolicyAwareRetriever,
    SemanticRetriever,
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

    semantic = SemanticRetriever(chunks)

    policy_aware = PolicyAwareRetriever(
        semantic
    )

    return EvidenceRetriever(
        policy_aware,
        ConflictDetector(),
    )


def test_evidence_retriever_returns_structured_response():
    retriever = build_retriever()

    response = retriever.search(
        "How long do I have to return an item?"
    )

    assert response.results

    assert response.conflicts == []


def test_evidence_retriever_can_find_relevant_policy():
    retriever = build_retriever()

    response = retriever.search(
        "Can I send this item back?"
    )

    filenames = {
        result.chunk.filename
        for result in response.results
    }

    assert (
        "01-returns-policy-current.md"
        in filenames
    )