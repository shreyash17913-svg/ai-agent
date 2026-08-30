# Aster & Row Support Agent

A customer-support AI agent designed for the Aster & Row technical assessment.

The system combines policy retrieval, evidence grounding, conflict detection, order lookup tools, conversation state, and prompt-injection protection.

The project is designed so the core application can be tested and demonstrated locally without requiring a paid LLM API.

---

## Features

- Policy question answering using retrieval-augmented generation (RAG)
- Structured retrieval evidence with document and heading metadata
- Current-vs-legacy policy handling
- Conflict detection between official policy documents
- Order lookup through a dedicated tool
- Safe handling of unknown orders
- Multi-turn conversation context
- Prompt-injection protection
- Provider abstraction for LLM integrations
- Deterministic local mock provider
- Optional Gemini provider
- Automated unit and integration-style tests
- Evaluation suite with six representative scenarios

---

## Architecture

The application is separated into several layers:

```text
                    ┌──────────────────────┐
                    │      User / CLI      │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │    SupportAgent      │
                    │                      │
                    │ orchestration layer  │
                    └───────┬───────┬──────┘
                            │       │
               ┌────────────┘       └─────────────┐
               ▼                                  ▼
     ┌──────────────────┐               ┌──────────────────┐
     │ EvidenceRetriever│               │   OrderStore     │
     │                  │               │                  │
     │ semantic search  │               │ order lookup     │
     │ policy awareness │               │ safe responses   │
     │ conflict detect  │               │                  │
     └────────┬─────────┘               └────────┬─────────┘
              │                                  │
              └────────────────┬─────────────────┘
                               ▼
                    ┌──────────────────────┐
                    │     LLMProvider      │
                    │                      │
                    │ Mock / Gemini        │
                    └──────────────────────┘