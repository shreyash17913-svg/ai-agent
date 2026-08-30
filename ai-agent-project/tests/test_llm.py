from app.llm import MockLLMProvider


def test_mock_provider_creates_conversation():

    provider = MockLLMProvider()

    response = provider.generate(
        system_instruction="You are a support agent.",
        user_input="Hello",
    )

    assert response.conversation_id is not None
    assert response.text


def test_mock_provider_requests_order_tool():

    provider = MockLLMProvider()

    response = provider.generate(
        system_instruction="You are a support agent.",
        user_input="Can you check order ORD-1007?",
    )

    assert response.tool_calls

    call = response.tool_calls[0]

    assert call["name"] == "lookup_order"

    assert (
        call["arguments"]["order_id"]
        == "ORD-1007"
    )


def test_mock_provider_handles_tool_result():

    provider = MockLLMProvider()

    first = provider.generate(
        system_instruction="You are a support agent.",
        user_input="Check order ORD-1007",
    )

    final = provider.continue_with_tool_results(
        conversation_id=first.conversation_id,
        tool_results=[
            {
                "name": "lookup_order",
                "result": {
                    "order_id": "ORD-1007",
                    "status": "shipped",
                },
            }
        ],
        system_instruction="You are a support agent.",
    )

    assert final.text
    assert "ORD-1007" in final.text
    assert "shipped" in final.text