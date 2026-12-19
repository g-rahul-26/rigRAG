"""Rate-limit handling for the web app: give up quickly when asked to, and show a friendly message. No network."""
import pytest

from config import settings
from generation.llm import BUSY_MESSAGE, DAILY_MESSAGE, LLM, LLMError, Provider, friendly_error


class _RateLimited(Exception):
    status_code = 429

    def __init__(self):
        super().__init__("Error code: 429 - Rate limit reached for model, tokens per minute")
        self.response = None


class _AlwaysBusy:
    def __init__(self):
        self.calls = 0
        self.chat = self
        self.completions = self

    def create(self, **kw):
        self.calls += 1
        raise _RateLimited()


def test_rate_limit_gives_up_without_waiting_when_cap_is_zero(monkeypatch):
    monkeypatch.setattr(settings, "rate_limit_max_wait", 0)
    llm = LLM([Provider("p1", "http://localhost:1", "k", "m", "m"), Provider("p2", "http://localhost:1", "k", "m", "m")],
              use_cache=False)
    fakes = {name: _AlwaysBusy() for name in llm.clients}
    llm.clients = fakes
    with pytest.raises(LLMError) as err:
        llm.chat([{"role": "user", "content": "hi"}])
    assert all(f.calls == 1 for f in fakes.values())  # each provider tried once, no sleeping
    assert "RATE_LIMITED" in str(err.value)
    assert friendly_error(err.value) == BUSY_MESSAGE


def test_friendly_error_messages():
    assert friendly_error(LLMError("All LLM providers failed:\n  groq/x: DAILY_LIMIT (resets in ~2h)")) == DAILY_MESSAGE
    assert friendly_error(LLMError("All LLM providers failed:\n  nvidia/x: Error code: 503")) == BUSY_MESSAGE
    assert friendly_error(LLMError("All LLM providers failed:\n  nvidia/x: Error code: 401 invalid key")) is None
    assert friendly_error(ValueError("rate limit")) is None  # only LLM failures count as 'busy'
