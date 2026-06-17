"""OpenAI API settings (credentials read from environment only)."""

from __future__ import annotations

import os


def gpt_chat_completions_url() -> str:
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/chat/completions"


def gpt_auth_headers() -> dict[str, str]:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "Set OPENAI_API_KEY when using --backbone gpt4o."
        )
    return {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
