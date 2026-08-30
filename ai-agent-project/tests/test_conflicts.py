from pathlib import Path

from app.models import RetrievalResult
from app.retrieval import (
    ConflictDetector,
    KnowledgeBaseLoader,
)


KNOWLEDGE_BASE_PATH = (
    Path(__file__).resolve().parents[1]
    / "knowledge-base"
)


def test_breeze_tumbler_conflict_is_detected():
    loader = KnowledgeBaseLoader(
        KNOWLEDGE_BASE_PATH
    )

    chunks = loader.load()

    relevant_chunks = [
        chunk
        for chunk in chunks
        if chunk.filename in {
            "11-product-care.md",
            "12-breeze-tumbler-product-card.md",
        }
    ]

    results = [
        RetrievalResult(
            chunk=chunk,
            score=1.0,
        )
        for chunk in relevant_chunks
    ]

    detector = ConflictDetector()

    conflicts = detector.detect(results)

    assert conflicts

    assert conflicts[0].topic == "dishwasher safety"

    source_files = {
        source.filename
        for source in conflicts[0].sources
    }

    assert (
        "11-product-care.md"
        in source_files
    )

    assert (
        "12-breeze-tumbler-product-card.md"
        in source_files
    )
def test_unrelated_active_documents_are_not_conflicts():
    loader = KnowledgeBaseLoader(
        KNOWLEDGE_BASE_PATH
    )

    chunks = loader.load()

    relevant_chunks = [
        chunk
        for chunk in chunks
        if chunk.filename in {
            "05-domestic-shipping.md",
            "06-international-shipping.md",
        }
    ]

    results = [
        RetrievalResult(
            chunk=chunk,
            score=1.0,
        )
        for chunk in relevant_chunks
    ]

    detector = ConflictDetector()

    conflicts = detector.detect(results)

    assert conflicts == []

def test_internal_documents_are_excluded_from_customer_conflicts():
    loader = KnowledgeBaseLoader(
        KNOWLEDGE_BASE_PATH
    )

    chunks = loader.load()

    internal_chunks = [
        chunk
        for chunk in chunks
        if chunk.audience == "internal"
    ]

    results = [
        RetrievalResult(
            chunk=chunk,
            score=1.0,
        )
        for chunk in internal_chunks
    ]

    detector = ConflictDetector()

    conflicts = detector.detect(results)

    assert conflicts == []