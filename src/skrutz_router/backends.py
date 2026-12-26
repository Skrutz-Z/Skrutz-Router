"""Optional language-model backend. Uses only the standard library (urllib).

Without a backend, the agent still answers chat, arithmetic and extractive summaries
and says plainly when a request needs a language model.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Protocol

DEFAULT_MODEL = "claude-haiku-5-5"


class BackendError(RuntimeError):
    """Raised when the language-model API cannot give an answer."""


class Backend(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str: ...


class AnthropicBackend:
    name = "anthropic"
    API_URL = "https://api.anthropic.com/v1/messages"

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 1024,
        timeout: float = 60.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.max_tokens = max_tokens
        self.timeout = timeout

    def complete(self, system: str, user: str) -> str:
        body = json.dumps(
            {
                "model": self.model,
                "max_tokens": self.max_tokens,
                "system": system,
                "messages": [{"role": "user", "content": user}],
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            self.API_URL,
            data=body,
            method="POST",
            headers={
                "content-type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.load(response)
        except urllib.error.HTTPError as exc:
            raise BackendError(f"API returned HTTP {exc.code}") from exc
        except urllib.error.URLError as exc:
            raise BackendError(f"could not reach the API: {exc.reason}") from exc
        parts = [
            block.get("text", "")
            for block in payload.get("content", [])
            if block.get("type") == "text"
        ]
        return "".join(parts).strip()

    @classmethod
    def from_env(cls) -> AnthropicBackend | None:
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            return None
        return cls(key, model=os.environ.get("SKRUTZ_MODEL", DEFAULT_MODEL))
