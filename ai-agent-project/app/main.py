from app.agent import SupportAgent
from app.config import load_settings
from app.llm import MockLLMProvider
from app.orders import OrderStore
from app.retrieval import (
    ConflictDetector,
    EvidenceRetriever,
    KnowledgeBaseLoader,
    PolicyAwareRetriever,
    SemanticRetriever,
)


def build_agent() -> SupportAgent:
    settings = load_settings()

    loader = KnowledgeBaseLoader(
        settings.knowledge_base_path
    )

    chunks = loader.load()

    semantic_retriever = SemanticRetriever(
        chunks
    )

    policy_retriever = PolicyAwareRetriever(
        semantic_retriever
    )

    evidence_retriever = EvidenceRetriever(
        policy_retriever,
        ConflictDetector(),
    )

    order_store = OrderStore(
        settings.orders_path
    )

    # Use the deterministic local provider for the CLI.
    #
    # This allows the complete application to run without
    # requiring an external API key or billing-enabled
    # Gemini project.
    llm = MockLLMProvider()

    return SupportAgent(
        llm=llm,
        settings=settings,
        retriever=evidence_retriever,
        order_store=order_store,
    )


def main():
    agent = build_agent()

    print("Aster & Row Support Agent")
    print("Type 'exit' to quit.")
    print()

    previous_conversation_id = None

    while True:

        user_message = input(
            "You: "
        ).strip()

        if user_message.lower() == "exit":
            break

        if not user_message:
            continue

        try:
            result = agent.answer(
                user_message,
                previous_conversation_id=(
                    previous_conversation_id
                ),
            )

            previous_conversation_id = (
                result["conversation_id"]
            )

            print()
            print(
                "Agent:",
                result["answer"],
            )
            print()

            print("--- Trace ---")
            print(
                result["trace"]
            )
            print("-------------")
            print()

        except Exception as exc:
            print()
            print(
                "Agent error:",
                exc,
            )
            print()


if __name__ == "__main__":
    main()