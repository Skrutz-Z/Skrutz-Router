import io
import json

from skrutz_router import backends
from skrutz_router.backends import AnthropicBackend


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_anthropic_backend_builds_a_valid_request(monkeypatch):
    seen = {}

    def fake_urlopen(request, timeout):
        seen["url"] = request.full_url
        seen["headers"] = {k.lower(): v for k, v in request.header_items()}
        seen["body"] = json.loads(request.data)
        reply = {"content": [{"type": "text", "text": "hi"}]}
        return _FakeResponse(json.dumps(reply).encode("utf-8"))

    monkeypatch.setattr(backends.urllib.request, "urlopen", fake_urlopen)
    out = AnthropicBackend("secret-key", model="test-model").complete("sys", "user text")

    assert out == "hi"
    assert seen["url"] == AnthropicBackend.API_URL
    assert seen["headers"]["x-api-key"] == "secret-key"
    assert seen["headers"]["anthropic-version"] == "2023-06-01"
    assert seen["body"]["model"] == "test-model"
    assert seen["body"]["system"] == "sys"
    assert seen["body"]["messages"] == [{"role": "user", "content": "user text"}]


def test_from_env_returns_none_without_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert AnthropicBackend.from_env() is None
