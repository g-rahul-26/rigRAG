"""One client for three FREE providers (all speak the OpenAI API format):

  groq   -> https://console.groq.com     (free key, fast)
  gemini -> https://aistudio.google.com  (free key, backup)
  ollama -> https://ollama.com           (runs on your laptop, no key, no limits)

If one provider hits its rate limit or fails, the next one in LLM_PROVIDERS is tried.
Responses are cached on disk so re-running the same question costs no quota.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from dataclasses import dataclass

from config import settings


@dataclass
class Provider:
    name: str
    base_url: str
    api_key: str
    model: str
    fast_model: str


def available_providers() -> list[Provider]:
    table = {
        "groq": Provider("groq", "https://api.groq.com/openai/v1", settings.groq_api_key,
                         settings.groq_model, settings.groq_fast_model),
        "gemini": Provider("gemini", "https://generativelanguage.googleapis.com/v1beta/openai/",
                           settings.gemini_api_key, settings.gemini_model, settings.gemini_fast_model),
        "nvidia": Provider("nvidia", "https://integrate.api.nvidia.com/v1", settings.nvidia_api_key,
                           settings.nvidia_model, settings.nvidia_fast_model),
        "ollama": Provider("ollama", settings.ollama_base_url, "ollama", settings.ollama_model, settings.ollama_fast_model),
    }
    out = []
    for name in settings.llm_providers:
        p = table.get(name)
        if p and (p.api_key or name == "ollama"):
            out.append(p)
    return out


def judge_providers() -> list[Provider]:
    by_name = {p.name: p for p in available_providers()}
    out = []
    for name in settings.judge_providers:
        p = by_name.get(name)
        if p is None and name == "nvidia" and settings.nvidia_api_key:
            p = Provider("nvidia", "https://integrate.api.nvidia.com/v1", settings.nvidia_api_key,
                         settings.nvidia_model, settings.nvidia_fast_model)
        if p is None and name == "gemini" and settings.gemini_api_key:
            p = Provider("gemini", "https://generativelanguage.googleapis.com/v1beta/openai/",
                         settings.gemini_api_key, settings.gemini_model, settings.gemini_fast_model)
        if p:
            out.append(p)
    out = out or available_providers()
    if settings.judge_model:  # e.g. a different model family than the answer model, on the same provider
        out = [Provider(p.name, p.base_url, p.api_key, settings.judge_model, settings.judge_model) for p in out]
    return out


class LLMError(RuntimeError):
    pass


class _Cache:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, v TEXT)")

    def get(self, k):
        row = self.db.execute("SELECT v FROM c WHERE k=?", (k,)).fetchone()
        return row[0] if row else None

    def set(self, k, v):
        self.db.execute("INSERT OR REPLACE INTO c VALUES (?,?)", (k, v))
        self.db.commit()


class LLM:
    def __init__(self, providers: list[Provider] | None = None, use_cache: bool | None = None, timeout: float = 90):
        from openai import OpenAI

        self.providers = providers if providers is not None else available_providers()
        if not self.providers:
            raise LLMError("No LLM provider configured. Put GROQ_API_KEY in .env (free at console.groq.com) "
                           "or install Ollama and set LLM_PROVIDERS=ollama")
        self.clients = {p.name: OpenAI(base_url=p.base_url, api_key=p.api_key, max_retries=0, timeout=timeout)
                        for p in self.providers}
        use_cache = settings.use_cache if use_cache is None else use_cache
        self.cache = _Cache(settings.cache_dir / "llm_cache.sqlite") if use_cache else None
        self.calls = 0  # real (non-cached) API calls, shown in the UI

    def chat(self, messages: list[dict], fast: bool = False, temperature: float = 0.0,
             max_tokens: int = 900, json_mode: bool = False) -> str:
        # Cache key = the MODEL that answers (not the provider): the same model on Groq or NVIDIA shares answers,
        # but a different model (e.g. Gemini) never reuses another model's answers - that would mix models in an eval.
        def model_key(prov: Provider) -> str:
            model = prov.fast_model if fast else prov.model
            if prov.name == "nvidia":  # thinking on/off changes the answers
                extra = nvidia_extra_body(model)
                if extra:
                    model += "|" + json.dumps(extra, sort_keys=True)
            return hashlib.sha256(json.dumps([model, messages, temperature, json_mode], ensure_ascii=False).encode()).hexdigest()

        def legacy_key(prov: Provider) -> str:  # format used before this change (single-provider chain)
            chain = [(prov.name, prov.fast_model if fast else prov.model)]
            return hashlib.sha256(json.dumps([chain, messages, fast, temperature, json_mode], ensure_ascii=False).encode()).hexdigest()

        if self.cache:
            for prov in self.providers:
                for k in (model_key(prov), legacy_key(prov)):
                    hit = self.cache.get(k)
                    if hit is not None:
                        return hit

        errors = []
        for p in self.providers:
            model = p.fast_model if fast else p.model
            kwargs = dict(model=model, messages=messages, temperature=temperature,
                          max_tokens=max(max_tokens, settings.min_max_tokens.get(p.name, 0)))
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            if p.name == "groq" and "gpt-oss" in model:
                kwargs["extra_body"] = {"reasoning_effort": "low"}  # saves tokens on the free tier
            if p.name == "nvidia":
                extra = nvidia_extra_body(model)
                if extra:
                    kwargs["extra_body"] = extra
            attempt = 0
            waited = 0.0  # seconds spent waiting on this provider's rate limit
            while attempt < 6:
                attempt += 1
                try:
                    resp = self.clients[p.name].chat.completions.create(**kwargs)
                    text = (resp.choices[0].message.content or "").strip()
                    # some models put their reasoning inside <think>...</think> - keep only the final answer
                    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
                    self.calls += 1
                    # Reasoning models spend max_tokens on thinking first. If the answer came back empty because
                    # the budget ran out, retry with a bigger budget (up to 4 times the original, at least 2,000).
                    if not text and resp.choices[0].finish_reason == "length" and kwargs["max_tokens"] < 4000:
                        kwargs["max_tokens"] = min(4000, max(2000, kwargs["max_tokens"] * 4))
                        print(f"[{p.name}] empty answer (thinking used the token budget) - retrying with "
                              f"max_tokens={kwargs['max_tokens']}")
                        continue
                    if self.cache and text:
                        self.cache.set(model_key(p), text)
                    return text
                except Exception as e:  # noqa: BLE001 - we want to fall through to the next provider
                    msg = str(e)
                    low = msg.lower()
                    status = getattr(e, "status_code", None)
                    # 0) DAILY quota used up -> waiting won't help, go to the next provider immediately
                    if (status == 429 or "rate limit" in low) and _is_daily_limit(low):
                        when = re.search(r"try again in ([0-9hms.]+)", msg)
                        note = f" (resets in ~{when.group(1)})" if when else ""
                        print(f"[{p.name}] DAILY quota for {model} is used up{note}. Trying next provider...")
                        errors.append(f"{p.name}/{model}: DAILY_LIMIT{note}")
                        break
                    # 1) per-minute rate limit -> wait (resets every minute)
                    if status == 429 or "rate limit" in low:
                        wait = min(_retry_after(e) or 5 * attempt, 60)
                        if attempt < 6 and waited + wait <= settings.rate_limit_max_wait:
                            print(f"[{p.name}] rate limited, waiting {wait:.0f}s ...")
                            time.sleep(wait)
                            waited += wait
                            continue
                        errors.append(f"{p.name}/{model}: RATE_LIMITED ({msg[:120]})")
                        break
                    # 2) JSON mode failed / unsupported -> retry once as plain text (we parse JSON ourselves)
                    if json_mode and status == 400 and "response_format" in kwargs and (
                            "json" in low or "response_format" in low or "failed_generation" in low):
                        kwargs.pop("response_format", None)
                        continue
                    # 3) network blips / server errors -> retry with backoff
                    if (status is None or (isinstance(status, int) and status >= 500)) and attempt < 4 and (
                            "connection" in low or "timed out" in low or "timeout" in low or (status or 0) >= 500):
                        wait = 5 * 2 ** (attempt - 1)
                        print(f"[{p.name}] {msg[:60]} - retrying in {wait}s ...")
                        time.sleep(wait)
                        continue
                    errors.append(f"{p.name}/{model}: {msg[:200]}")
                    break
        raise LLMError("All LLM providers failed:\n  " + "\n  ".join(errors))

    def chat_json(self, messages: list[dict], fast: bool = True, max_tokens: int = 600) -> dict:
        text = self.chat(messages, fast=fast, max_tokens=max_tokens, json_mode=True)
        return parse_json(text)


_warned_bad_extra = False


def nvidia_extra_body(model: str) -> dict:
    """Extra request options for an NVIDIA call. Thinking-off applies only to the answer/fast models,
    never to the judge model (e.g. Mistral may reject the option)."""
    global _warned_bad_extra
    extra: dict = {}
    if settings.nvidia_extra_body:
        try:
            extra.update(json.loads(settings.nvidia_extra_body))
        except json.JSONDecodeError:
            if not _warned_bad_extra:
                print(f"[nvidia] NVIDIA_EXTRA_BODY is not valid JSON ({settings.nvidia_extra_body!r}) - ignored. "
                      "Tip: use NVIDIA_THINKING=off instead.")
                _warned_bad_extra = True
    is_answer_model = model in (settings.nvidia_model, settings.nvidia_fast_model) and model != settings.judge_model
    if settings.nvidia_thinking == "off" and is_answer_model:
        extra.setdefault("chat_template_kwargs", {})["enable_thinking"] = False
    return extra


BUSY_MESSAGE = ("The free AI services behind this demo are busy right now (rate limit reached). "
                "Please wait a minute and try again.")
DAILY_MESSAGE = ("The free daily AI quota for this demo is used up. Please try again later "
                 "(free quotas reset every day).")


def friendly_error(e: Exception) -> str | None:
    """A message for end users if the error is 'every provider is busy / out of quota', else None."""
    low = str(e).lower()
    if "daily_limit" in low:
        return DAILY_MESSAGE
    busy = ("rate_limited", "rate limit", "error code: 429", "error code: 502", "error code: 503", "error code: 529",
            "overloaded", "timed out", "timeout", "connection error", "temporarily unavailable")
    if isinstance(e, LLMError) and any(k in low for k in busy):
        return BUSY_MESSAGE
    return None


def _is_daily_limit(low_msg: str) -> bool:
    return any(k in low_msg for k in ("per day", "(tpd)", "(rpd)", "tokens per day", "requests per day", "daily"))


def _retry_after(e) -> float | None:
    try:
        h = e.response.headers.get("retry-after")
        return float(h) if h else None
    except Exception:
        return None


def parse_json(text: str) -> dict:
    """LLMs sometimes wrap JSON in ```json fences or add text around it."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    return {}
