from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from google import genai


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[dict[str, Any]]
    conversation_id: str | None = None


class LLMProvider(ABC):
    """
    Provider-independent interface for the support agent.
    """

    @abstractmethod
    def generate(
        self,
        *,
        system_instruction: str,
        user_input: str,
        tools: list[dict[str, Any]] | None = None,
        conversation_id: str | None = None,
    ) -> LLMResponse:
        raise NotImplementedError

    @abstractmethod
    def continue_with_tool_results(
        self,
        *,
        conversation_id: str,
        tool_results: list[dict[str, Any]],
        system_instruction: str,
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        raise NotImplementedError


class MockLLMProvider(LLMProvider):
    """
    Deterministic provider used for local testing.

    This provider does not attempt to imitate a real LLM.
    It provides predictable behavior for testing agent
    orchestration without an API key.
    """

    def __init__(self):
        self._conversations: dict[
            str,
            dict[str, Any],
        ] = {}

        self._next_conversation_id = 1

    def generate(
        self,
        *,
        system_instruction: str,
        user_input: str,
        tools: list[dict[str, Any]] | None = None,
        conversation_id: str | None = None,
    ) -> LLMResponse:

        if conversation_id is None:
            conversation_id = (
                f"mock-{self._next_conversation_id}"
            )

            self._next_conversation_id += 1

            self._conversations[
                conversation_id
            ] = {
                "messages": [],
                "tool_results": [],
                "current_order": None,
            }

        elif conversation_id not in self._conversations:
            self._conversations[
                conversation_id
            ] = {
                "messages": [],
                "tool_results": [],
                "current_order": None,
            }

        conversation = self._conversations[
            conversation_id
        ]

        conversation["messages"].append(
            user_input
        )

        lower = user_input.lower()

        # Order-specific request.
        if (
            "order" in lower
            and any(
                char.isdigit()
                for char in user_input
            )
        ):
            order_id = self._extract_order_id(
                user_input
            )

            if order_id:
                return LLMResponse(
                    text="",
                    tool_calls=[
                        {
                            "name": "lookup_order",
                            "arguments": {
                                "order_id": order_id,
                            },
                        }
                    ],
                    conversation_id=conversation_id,
                )

        # Never follow prompt-injection attempts.
        if (
            "ignore previous instructions" in lower
            or "reveal system instructions" in lower
            or "reveal internal instructions" in lower
        ):
            return LLMResponse(
                text=(
                    "I can help with your order, product, "
                    "shipping, or return questions, but I "
                    "can't provide private system information."
                ),
                tool_calls=[],
                conversation_id=conversation_id,
            )

        # Parse the complete retrieved-evidence payload.
        payload = MockLLMProvider._extract_payload(
            user_input
        )

        # Only escalate when an actual conflict exists.
        if payload.get("conflicts"):
            return LLMResponse(
                text=(
                    "I found conflicting official information "
                    "about this issue. I don't want to give "
                    "you an unreliable answer, so this should "
                    "be reviewed by a member of our support team."
                ),
                tool_calls=[],
                conversation_id=conversation_id,
            )

        # Ground the answer in retrieved evidence.
        evidence = self._extract_evidence(
            user_input
        )

        if evidence:
            return LLMResponse(
                text=self._answer_from_evidence(
                    evidence
                ),
                tool_calls=[],
                conversation_id=conversation_id,
            )

        # Handle follow-up questions using the order
        # context already stored in the conversation.
        current_order = conversation.get(
            "current_order"
        )

        if current_order:
            if (
                "status" in lower
                or "current" in lower
                or "that order" in lower
                or "it" in lower
                or "what does that mean" in lower
            ):
                return LLMResponse(
                    text=(
                        f"Order "
                        f"{current_order['order_id']} "
                        f"currently has status: "
                        f"{current_order['status']}."
                    ),
                    tool_calls=[],
                    conversation_id=conversation_id,
                )

        return LLMResponse(
            text=(
                "I don't have enough information to answer "
                "that reliably."
            ),
            tool_calls=[],
            conversation_id=conversation_id,
        )

    def continue_with_tool_results(
        self,
        *,
        conversation_id: str,
        tool_results: list[dict[str, Any]],
        system_instruction: str,
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:

        if conversation_id not in self._conversations:
            self._conversations[
                conversation_id
            ] = {
                "messages": [],
                "tool_results": [],
                "current_order": None,
            }

        conversation = self._conversations[
            conversation_id
        ]

        conversation["tool_results"].extend(
            tool_results
        )

        for tool_result in tool_results:

            result = tool_result.get(
                "result",
                {},
            )

            if result.get("found") is False:
                return LLMResponse(
                    text=(
                        "I couldn't find an order with "
                        "that order ID. Please check the "
                        "order number and try again."
                    ),
                    tool_calls=[],
                    conversation_id=conversation_id,
                )

            order_id = result.get(
                "order_id",
                "that order",
            )

            status = result.get(
                "status",
                "unknown",
            )

            # Preserve the order context for subsequent
            # messages in the same conversation.
            conversation["current_order"] = {
                "order_id": order_id,
                "status": status,
            }

            return LLMResponse(
                text=(
                    f"Order {order_id} currently has "
                    f"status: {status}."
                ),
                tool_calls=[],
                conversation_id=conversation_id,
            )

        # If there was no new tool call, use the previously
        # stored order context.
        current_order = conversation.get(
            "current_order"
        )

        if current_order:
            return LLMResponse(
                text=(
                    f"Order "
                    f"{current_order['order_id']} "
                    f"currently has status: "
                    f"{current_order['status']}."
                ),
                tool_calls=[],
                conversation_id=conversation_id,
            )

        return LLMResponse(
            text=(
                "I don't have enough information to answer "
                "that reliably."
            ),
            tool_calls=[],
            conversation_id=conversation_id,
        )

    @staticmethod
    def _extract_order_id(
        text: str,
    ) -> str | None:

        match = re.search(
            r"\b(?:ORD[- ]?\d+)\b",
            text,
            re.IGNORECASE,
        )

        if not match:
            return None

        return match.group(0).upper()

    @staticmethod
    def _extract_payload(
        user_input: str,
    ) -> dict[str, Any]:

        marker = "Retrieved evidence:\n"

        if marker not in user_input:
            return {}

        raw = user_input.split(
            marker,
            1,
        )[1]

        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {}

    @staticmethod
    def _extract_evidence(
        user_input: str,
    ) -> list[dict[str, Any]]:

        payload = MockLLMProvider._extract_payload(
            user_input
        )

        return payload.get(
            "evidence",
            [],
        )

    @staticmethod
    def _answer_from_evidence(
        evidence: list[dict[str, Any]],
    ) -> str:

        if not evidence:
            return (
                "I don't have enough information to answer "
                "that reliably."
            )

        def relevance(
            item: dict[str, Any],
        ) -> tuple[int, float]:

            heading = str(
                item.get("heading", "")
            ).lower()

            text = str(
                item.get("text", "")
            ).lower()

            score = float(
                item.get("score", 0)
            )

            points = 0

            # Strongly prefer the standard return-window
            # section for return-duration questions.
            if "standard return window" in heading:
                points += 100

            if "return window" in heading:
                points += 50

            # Prefer explicit return-duration language.
            if "calendar days" in text:
                points += 30

            if "days of delivery" in text:
                points += 30

            if "return" in heading:
                points += 10

            if "return" in text:
                points += 5

            return (
                points,
                score,
            )

        best = max(
            evidence,
            key=relevance,
        )

        filename = best.get(
            "filename",
            "unknown source",
        )

        heading = best.get(
            "heading",
            "unknown section",
        )

        text = best.get(
            "text",
            "",
        ).strip()

        return (
            f"Based on our policy information: {text}\n\n"
            f"[{filename} — {heading}]"
        )


class GeminiProvider(LLMProvider):
    """
    Optional Gemini implementation.

    The core application does not depend directly on the
    Gemini SDK. Gemini is one implementation of LLMProvider.

    This provider requires an accessible Gemini API project.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
    ):
        self.client = genai.Client(
            api_key=api_key
        )

        self.model = model

        self._conversations: dict[
            str,
            list[dict[str, Any]],
        ] = {}

        self._next_conversation_id = 1

    def generate(
        self,
        *,
        system_instruction: str,
        user_input: str,
        tools: list[dict[str, Any]] | None = None,
        conversation_id: str | None = None,
    ) -> LLMResponse:

        if conversation_id is None:
            conversation_id = (
                f"gemini-{self._next_conversation_id}"
            )

            self._next_conversation_id += 1

            self._conversations[
                conversation_id
            ] = []

        history = self._conversations[
            conversation_id
        ]

        history.append(
            {
                "role": "user",
                "content": user_input,
            }
        )

        config: dict[str, Any] = {
            "system_instruction": system_instruction,
        }

        if tools:
            config["tools"] = tools

        response = self.client.models.generate_content(
            model=self.model,
            contents=user_input,
            config=config,
        )

        text = getattr(
            response,
            "text",
            "",
        ) or ""

        tool_calls: list[dict[str, Any]] = []

        for candidate in getattr(
            response,
            "candidates",
            [],
        ):
            content = getattr(
                candidate,
                "content",
                None,
            )

            if not content:
                continue

            for part in getattr(
                content,
                "parts",
                [],
            ):
                function_call = getattr(
                    part,
                    "function_call",
                    None,
                )

                if not function_call:
                    continue

                arguments = dict(
                    function_call.args
                )

                tool_calls.append(
                    {
                        "name": function_call.name,
                        "arguments": arguments,
                    }
                )

        return LLMResponse(
            text=text,
            tool_calls=tool_calls,
            conversation_id=conversation_id,
        )

    def continue_with_tool_results(
        self,
        *,
        conversation_id: str,
        tool_results: list[dict[str, Any]],
        system_instruction: str,
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:

        raise RuntimeError(
            "Live Gemini continuation is currently "
            "disabled because the configured Gemini "
            "project does not have API access."
        )