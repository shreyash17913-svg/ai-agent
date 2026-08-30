from dataclasses import dataclass
import os

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str
    model: str
    knowledge_base_path: str
    orders_path: str


def load_settings() -> Settings:
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set."
        )

    return Settings(
        gemini_api_key=api_key,
        model=os.getenv(
            "GEMINI_MODEL",
            "gemini-3.7-flash",
        ),
        knowledge_base_path=os.getenv(
            "KNOWLEDGE_BASE_PATH",
            "knowledge-base",
        ),
        orders_path=os.getenv(
            "ORDERS_PATH",
            "data/orders.json",
        ),
    )