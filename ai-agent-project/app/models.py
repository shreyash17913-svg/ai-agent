from dataclasses import dataclass
from typing import Optional


@dataclass
class DocumentChunk:
    text: str
    filename: str
    heading: str

    document_id: str
    title: str
    status: str
    audience: str
    policy_authority: str

    effective_date: Optional[str] = None
    last_reviewed: Optional[str] = None
    supersedes: Optional[str] = None
    superseded_by: Optional[str] = None


@dataclass
class RetrievalResult:
    chunk: DocumentChunk
    score: float

@dataclass
class RetrievalConflict:
    topic: str
    sources: list[DocumentChunk]

@dataclass
class RetrievalResponse:
    results: list[RetrievalResult]
    conflicts: list[RetrievalConflict]