import os

import pytest
from google import genai

from app.config import load_settings


@pytest.mark.integration
def test_gemini_connection():
    if os.getenv("RUN_GEMINI_TESTS") != "1":
        pytest.skip(
            "Gemini integration tests disabled. "
            "Set RUN_GEMINI_TESTS=1 to enable."
        )

    settings = load_settings()

    client = genai.Client(
        api_key=settings.gemini_api_key
    )

    response = client.models.generate_content(
        model=settings.model,
        contents="Reply with exactly: GEMINI_OK",
    )

    assert response.text
    assert "GEMINI_OK" in response.text