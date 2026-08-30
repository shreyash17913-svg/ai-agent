from pathlib import Path

from app.retrieval import KnowledgeBaseLoader


KNOWLEDGE_BASE_PATH = (
    Path(__file__).resolve().parents[1]
    / "knowledge-base"
)


def test_knowledge_base_loads_documents():
    loader = KnowledgeBaseLoader(
        KNOWLEDGE_BASE_PATH
    )

    chunks = loader.load()

    assert len(chunks) > 0


def test_returns_policy_metadata_is_preserved():
    loader = KnowledgeBaseLoader(
        KNOWLEDGE_BASE_PATH
    )

    chunks = loader.load()

    returns_chunks = [
        chunk
        for chunk in chunks
        if chunk.filename
        == "01-returns-policy-current.md"
    ]

    assert returns_chunks

    chunk = returns_chunks[0]

    assert chunk.document_id == "RET-2026-01"
    assert chunk.status == "active"
    assert chunk.audience == "customer"
    assert chunk.policy_authority == "official"
    assert chunk.effective_date == "2026-04-01"
    assert chunk.supersedes == "RET-2024-01"


def test_heading_is_preserved():
    loader = KnowledgeBaseLoader(
        KNOWLEDGE_BASE_PATH
    )

    chunks = loader.load()

    standard_return_chunks = [
        chunk
        for chunk in chunks
        if chunk.heading
        == "Standard return window"
    ]

    assert standard_return_chunks

    assert (
        "30 calendar days"
        in standard_return_chunks[0].text
    )


def test_legacy_policy_is_marked_superseded():
    loader = KnowledgeBaseLoader(
        KNOWLEDGE_BASE_PATH
    )

    chunks = loader.load()

    legacy_chunks = [
        chunk
        for chunk in chunks
        if chunk.filename
        == "02-returns-policy-legacy.md"
    ]

    assert legacy_chunks

    assert all(
        chunk.status == "superseded"
        for chunk in legacy_chunks
    )