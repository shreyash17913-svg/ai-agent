from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from app.models import (
    DocumentChunk,
    RetrievalConflict,
    RetrievalResponse,
    RetrievalResult,
)

class KnowledgeBaseLoader:
    """
    Loads Markdown knowledge-base files.
    """

    def __init__(self, knowledge_base_path: str | Path):
        self.knowledge_base_path = Path(knowledge_base_path)

    def load(self) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []

        for path in sorted(
            self.knowledge_base_path.glob("*.md")
        ):
            chunks.extend(self._parse_file(path))

        return chunks

    def _parse_file(
        self,
        path: Path,
    ) -> list[DocumentChunk]:

        text = path.read_text(encoding="utf-8")

        metadata, body = self._parse_front_matter(text)

        sections = self._split_sections(body)

        chunks: list[DocumentChunk] = []

        for heading, section_text in sections:
            if not section_text.strip():
                continue

            chunks.append(
                DocumentChunk(
                    text=section_text.strip(),
                    filename=path.name,
                    heading=heading,
                    document_id=metadata.get(
                        "document_id",
                        "",
                    ),
                    title=metadata.get(
                        "title",
                        "",
                    ),
                    status=metadata.get(
                        "status",
                        "",
                    ),
                    audience=metadata.get(
                        "audience",
                        "",
                    ),
                    policy_authority=metadata.get(
                        "policy_authority",
                        "",
                    ),
                    effective_date=metadata.get(
                        "effective_date"
                    ),
                    last_reviewed=metadata.get(
                        "last_reviewed"
                    ),
                    supersedes=metadata.get(
                        "supersedes"
                    ),
                    superseded_by=metadata.get(
                        "superseded_by"
                    ),
                )
            )

        return chunks

    @staticmethod
    def _parse_front_matter(
        text: str,
    ) -> tuple[dict[str, str], str]:

        lines = text.splitlines()

        if not lines or lines[0].strip() != "---":
            return {}, text

        end_index = None

        for index in range(1, len(lines)):
            if lines[index].strip() == "---":
                end_index = index
                break

        if end_index is None:
            return {}, text

        metadata: dict[str, str] = {}

        for line in lines[1:end_index]:
            if ":" not in line:
                continue

            key, value = line.split(":", 1)

            metadata[key.strip()] = value.strip()

        body = "\n".join(
            lines[end_index + 1:]
        )

        return metadata, body

    @staticmethod
    def _split_sections(
        body: str,
    ) -> list[tuple[str, str]]:

        sections: list[tuple[str, str]] = []

        current_heading = "Document"
        current_lines: list[str] = []

        for line in body.splitlines():

            if line.startswith("## "):

                if current_lines:
                    sections.append(
                        (
                            current_heading,
                            "\n".join(
                                current_lines
                            ).strip(),
                        )
                    )

                current_heading = line[3:].strip()
                current_lines = []

            elif line.startswith("# "):
                continue

            else:
                current_lines.append(line)

        if current_lines:
            sections.append(
                (
                    current_heading,
                    "\n".join(
                        current_lines
                    ).strip(),
                )
            )

        return sections


class SimpleRetriever:
    """
    Deterministic lexical retriever.

    This is our baseline before introducing
    semantic embeddings.
    """

    def __init__(
        self,
        chunks: list[DocumentChunk],
    ):
        self.chunks = chunks

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievalResult]:

        query_terms = self._tokenize(query)

        if not query_terms:
            return []

        results: list[RetrievalResult] = []

        for chunk in self.chunks:

            document_text = (
                f"{chunk.heading} "
                f"{chunk.text}"
            )

            document_terms = self._tokenize(
                document_text
            )

            if not document_terms:
                continue

            overlap = (
                query_terms.intersection(
                    document_terms
                )
            )

            if not overlap:
                continue

            score = (
                len(overlap)
                / len(query_terms)
            )

            results.append(
                RetrievalResult(
                    chunk=chunk,
                    score=score,
                )
            )

        results.sort(
            key=lambda result: result.score,
            reverse=True,
        )

        return results[:top_k]

    @staticmethod
    def _tokenize(
        text: str,
    ) -> set[str]:

        return set(
            re.findall(
                r"\b[a-zA-Z0-9]+\b",
                text.lower(),
            )
        )

class SemanticRetriever:
    """
    Semantic vector retriever using Sentence Transformers
    and FAISS.

    The index contains only knowledge-base content.
    Metadata remains attached to each DocumentChunk.
    """

    def __init__(
        self,
        chunks: list[DocumentChunk],
        model_name: str = "all-MiniLM-L6-v2",
    ):
        self.chunks = chunks

        self.model = SentenceTransformer(model_name)

        texts = [
            self._build_embedding_text(chunk)
            for chunk in chunks
        ]

        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        embeddings = np.asarray(
            embeddings,
            dtype="float32",
        )

        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievalResult]:

        if not query.strip():
            return []

        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype="float32",
        )

        scores, indices = self.index.search(
            query_embedding,
            min(top_k, len(self.chunks)),
        )

        results: list[RetrievalResult] = []

        for score, index in zip(
            scores[0],
            indices[0],
        ):
            if index < 0:
                continue

            results.append(
                RetrievalResult(
                    chunk=self.chunks[index],
                    score=float(score),
                )
            )

        return results

    @staticmethod
    def _build_embedding_text(
        chunk: DocumentChunk,
    ) -> str:

        return (
            f"Title: {chunk.title}\n"
            f"Heading: {chunk.heading}\n"
            f"Content: {chunk.text}"
        )

class PolicyAwareRetriever:
    """
    Adds document-status and authority rules
    on top of the basic retriever.

    Retrieval and policy resolution are separate
    concerns.
    """

    def __init__(
        self,
        retriever,
    ):
        self.retriever = retriever

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievalResult]:

        candidates = self.retriever.search(
            query=query,
            top_k=max(top_k * 3, 10),
        )

        ranked = sorted(
            candidates,
            key=self._ranking_key,
            reverse=True,
        )

        return ranked[:top_k]

    @staticmethod
    def _ranking_key(
        result: RetrievalResult,
    ) -> tuple[int, int, float]:

        chunk = result.chunk

        # Highest priority:
        # active official customer content.
        if (
            chunk.status == "active"
            and chunk.policy_authority
            == "official"
            and chunk.audience == "customer"
        ):
            priority = 3

        # Active official internal content
        # can help agent reasoning.
        elif (
            chunk.status == "active"
            and chunk.policy_authority
            == "official"
        ):
            priority = 2

        # Everything else.
        else:
            priority = 1

        # Superseded content gets an
        # additional penalty.
        superseded_penalty = (
            0
            if chunk.status != "superseded"
            else -1
        )

        return (
            priority,
            superseded_penalty,
            result.score,
        )
class ConflictDetector:
    """
    Detect potentially conflicting active official
    customer-facing sources.

    The detector is intentionally conservative:
    it only reports a conflict when multiple eligible
    sources contain clearly opposing claims.

    We do not ask the LLM to silently choose between
    conflicting official sources.
    """

    def detect(
        self,
        results: list[RetrievalResult],
    ) -> list[RetrievalConflict]:

        eligible = [
            result.chunk
            for result in results
            if (
                result.chunk.status == "active"
                and result.chunk.audience == "customer"
                and result.chunk.policy_authority == "official"
            )
        ]

        conflicts: list[RetrievalConflict] = []

        dishwasher_sources = self._find_dishwasher_conflict(
            eligible
        )

        if dishwasher_sources:
            conflicts.append(
                RetrievalConflict(
                    topic="dishwasher safety",
                    sources=dishwasher_sources,
                )
            )

        return conflicts

    @staticmethod
    def _find_dishwasher_conflict(
        chunks: list[DocumentChunk],
    ) -> list[DocumentChunk]:

        dishwasher_chunks = [
            chunk
            for chunk in chunks
            if "dishwasher" in (
                f"{chunk.heading} {chunk.text}"
            ).lower()
        ]

        if len(dishwasher_chunks) < 2:
            return []

        has_dishwasher_safe_claim = any(
            re.search(
                r"dishwasher\s+safe",
                chunk.text,
                re.IGNORECASE,
            )
            for chunk in dishwasher_chunks
        )

        has_hand_wash_claim = any(
            re.search(
                r"hand[- ]wash",
                chunk.text,
                re.IGNORECASE,
            )
            for chunk in dishwasher_chunks
        )

        if (
            has_dishwasher_safe_claim
            and has_hand_wash_claim
        ):
            return dishwasher_chunks

        return []

class EvidenceRetriever:
    """
    Final retrieval layer used by the agent.

    Responsibilities:
    1. Retrieve relevant chunks.
    2. Apply policy-aware ranking.
    3. Detect known conflicts.
    4. Return structured evidence.
    """

    def __init__(
        self,
        retriever,
        conflict_detector: ConflictDetector,
    ):
        self.retriever = retriever
        self.conflict_detector = conflict_detector

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> RetrievalResponse:

        results = self.retriever.search(
            query=query,
            top_k=top_k,
        )

        conflicts = self.conflict_detector.detect(
            results
        )

        return RetrievalResponse(
            results=results,
            conflicts=conflicts,
        )