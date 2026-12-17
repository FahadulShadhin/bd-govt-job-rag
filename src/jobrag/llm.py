"""LLM backends for answer generation over retrieved chunks.

Three backends behind one interface:

``local``
    An OpenAI-compatible server on this machine — LM Studio (default
    ``http://localhost:1234/v1``) or any ``llama-server``.  This is the
    default when one is reachable, which keeps answers on-device.
``api``
    Any OpenAI-compatible cloud endpoint, configured with
    ``OPENAI_API_KEY`` (+ optional ``OPENAI_BASE_URL`` / ``OPENAI_MODEL``).
``extractive``
    No model at all: quotes the matching fields out of the retrieved chunks
    with citations.  Always available, zero latency, and it cannot
    hallucinate a salary or an age limit — the right fallback.

Configuration comes from a ``.env`` file in the working directory (parsed
here with a few lines of code — no extra dependency) layered over the
process environment.  This module has no third-party imports of its own —
``openai`` is pulled in lazily inside ``LLMClient`` — so ``cli.py`` can
import ``BACKENDS`` from it without dragging the LLM stack into
``jobrag ocr``.

``.env`` keys
-------------
======================  ==================================================
``OPENAI_API_KEY``      cloud API key  → selects the ``api`` backend
``OPENAI_BASE_URL``     cloud endpoint (default ``https://api.openai.com/v1``)
``OPENAI_MODEL``        cloud model    (default ``gpt-4o-mini``)
``LM_API_TOKEN``        LM Studio auth token (LM Studio ≥ 0.3.29 requires one)
``JOBRAG_LM_BASE_URL``  local endpoint (default ``http://localhost:1234/v1``)
``JOBRAG_MODEL``        local model id (default: first model LM Studio has loaded)
``JOBRAG_TEMPERATURE``  sampling temperature (default 0.2 — facts, not flair)
``JOBRAG_MAX_TOKENS``   reply budget (default 1024)
``JOBRAG_CONTEXT_TOKENS`` model context window; 0/empty auto-detects the
                        loaded context for LM Studio and leaves cloud
                        endpoints unbounded
======================  ==================================================
"""

from __future__ import annotations

import json
import logging
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional

_logger = logging.getLogger(__name__)

#: Where the local OpenAI-compatible server usually lives.
DEFAULT_LOCAL_BASE_URL = "http://localhost:1234/v1"
DEFAULT_API_BASE_URL = "https://api.openai.com/v1"

#: Auto-detected when the user does not name a model in ``.env``.
DEFAULT_API_MODEL = "gpt-4o-mini"

BACKENDS = ("auto", "local", "api", "extractive")


class LLMError(RuntimeError):
    """A backend could not be reached, authorised, or understood."""


class ContextLengthError(LLMError):
    """The prompt did not fit the model's context window."""


_CONTEXT_ERROR_HINTS = (
    "prompt is too long",
    "maximum context length",
    "context length",
    "context_length_exceeded",
    "context window",
    "too many tokens",
    "token limit",
)


def is_context_length_error(exc: BaseException) -> bool:
    """True when *exc* means the prompt overflowed the model's context."""
    if isinstance(exc, ContextLengthError):
        return True
    text = str(exc).lower()
    return any(hint in text for hint in _CONTEXT_ERROR_HINTS)


_CONTEXT_LIMIT_PATTERNS = (
    # LM Studio / llama.cpp: "12953 tokens > 4562 maximum context length"
    re.compile(r">\s*(\d+)\s*(?:tokens?)?", re.IGNORECASE),
    # OpenAI-style: "maximum context length is 4096 tokens"
    re.compile(
        r"maximum context length(?:\s+is|\s+of)?\s*[:=]?\s*(\d+)",
        re.IGNORECASE,
    ),
    re.compile(r"context window(?:\s+is|\s+of)?\s*[:=]?\s*(\d+)", re.IGNORECASE),
)


def context_limit_from_error(exc: BaseException) -> Optional[int]:
    """Extract the server's context window from a context-length error.

    Returns ``None`` when the message names no usable number.  Used by the
    chat retry loop when the session was built without a detected window.
    """
    text = str(exc)
    for pattern in _CONTEXT_LIMIT_PATTERNS:
        match = pattern.search(text)
        if match:
            value = int(match.group(1))
            if value >= 256:
                return value
    return None


class _AuthRequired(Exception):
    """The local server answered, but refused us (401/403).  Private."""


# ---------------------------------------------------------------------
# .env loading
# ---------------------------------------------------------------------

def load_env_file(path: str | Path | None = None) -> Dict[str, str]:
    """Parse a dotenv-style file into ``os.environ``.

    Existing environment variables win over the file (the shell is the more
    explicit statement of intent), so this is safe to call repeatedly.

    Supports ``KEY=value``, optional ``export `` prefix, ``#`` comments and
    single/double-quoted values.  A missing file is not an error — most
    users run the extractive backend with no ``.env`` at all.
    """
    path = Path(path) if path else Path(".env")
    if not path.exists():
        return {}

    loaded: Dict[str, str] = {}
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            _logger.warning("%s:%d: no KEY=value here, skipped", path, line_no)
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]          # quotes protect everything inside
        else:
            # Strip an inline comment.  ``.env.example`` documents values as
            # ``JOBRAG_TEMPERATURE=0.2     # low: facts, not flair``, and a
            # user who uncomments only the leading ``#`` would otherwise get
            # an unparseable value.  A ``#`` counts as a comment only at the
            # start or after whitespace, so anchors/fragments survive.
            comment = re.search(r"(?:^|\s)#", value)
            if comment:
                value = value[: comment.start()].rstrip()
        if not key:
            continue
        loaded[key] = value
        # Never clobber the real environment.
        os.environ.setdefault(key, value)
    return loaded


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class LLMConfig:
    """Everything needed to talk to one backend."""

    backend: str                 # "local" | "api" | "extractive"
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    temperature: float = 0.2
    max_tokens: int = 1024
    #: Model context window in tokens; 0 means unknown/unbounded.
    context_tokens: int = 0

    @property
    def is_local(self) -> bool:
        return self.backend == "local"

    @property
    def prompt_budget(self) -> Optional[int]:
        """Tokens available for the prompt, reserving room for the reply.

        ``None`` when the context window is unknown; callers then leave the
        prompt unclipped and rely on the backend's own limit/retry.
        """
        if self.context_tokens <= 0:
            return None
        # Leave room for the reply plus a little protocol overhead.
        reserve = max(256, self.max_tokens + 64)
        return max(256, self.context_tokens - reserve)

    def describe(self) -> str:
        """One line for the chat header."""
        if self.backend == "extractive":
            return "extractive (quotes the index — no model)"
        origin = "LM Studio" if self.is_local else "API"
        host = self.base_url.split("//")[-1].rstrip("/")
        return f"{self.backend} · {origin} @ {host} · {self.model}"


def _float_env(key: str, default: float) -> float:
    try:
        return float(os.environ.get(key, "") or default)
    except ValueError:
        _logger.warning("%s is not a number, using %s", key, default)
        return default


def _int_env(key: str, default: int) -> int:
    try:
        return int(os.environ.get(key, "") or default)
    except ValueError:
        _logger.warning("%s is not an integer, using %s", key, default)
        return default


def local_reachable(base_url: str = DEFAULT_LOCAL_BASE_URL, timeout: float = 2.0) -> bool:
    """Is an OpenAI-compatible server listening on *base_url*?

    Any HTTP response — even ``401`` — proves the server is up; only a
    connection failure means it is not.  Used for ``backend=auto``.
    """
    url = base_url.rstrip("/") + "/models"
    headers = {"Authorization": f"Bearer {os.environ.get('LM_API_TOKEN', 'jobrag')}"} \
        if os.environ.get("LM_API_TOKEN") else {}
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout):
            return True
    except urllib.error.HTTPError:
        return True        # reachable, just refused this particular request
    except (urllib.error.URLError, OSError, TimeoutError):
        return False


def _local_models(base_url: str, timeout: float = 3.0) -> List[str]:
    """Model ids the local server has loaded (LM Studio lists them).

    Raises ``_AuthRequired`` on 401/403 so the caller can tell "no token
    configured" apart from "token rejected" — both arrive here as an empty
    list otherwise, and the wrong hint is worse than none.
    """
    url = base_url.rstrip("/") + "/models"
    headers = {}
    token = os.environ.get("LM_API_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return [m.get("id", "") for m in payload.get("data", []) if m.get("id")]
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise _AuthRequired(base_url) from exc
        _logger.debug("local server answered %s listing models", exc.code)
        return []
    except Exception as exc:  # auto-detect is a convenience, never a blocker
        _logger.debug("could not list local models: %s", exc)
        return []


def _local_context_length(
    base_url: str, model: str, timeout: float = 2.0
) -> int:
    """Ask LM Studio how large the loaded model's context window is.

    LM Studio exposes ``loaded_context_length`` (the actual server setting)
    and ``max_context_length`` on ``/api/v0/models`` — the standard
    ``/v1/models`` payload has neither.  A user can load a model with a small
    context (e.g. 4562 tokens); knowing that lets the prompt builder trim
    history instead of sending a prompt that the server rejects.  Any error
    or an older server without this endpoint simply yields 0 ("unknown").
    """
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    url = root + "/api/v0/models"
    headers = {}
    token = os.environ.get("LM_API_TOKEN") or os.environ.get("JOBRAG_LM_API_KEY")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception as exc:  # optional metadata, never a blocker
        _logger.debug("could not read local context length: %s", exc)
        return 0

    entries = payload.get("data") or []
    match = next((m for m in entries if m.get("id") == model), None)
    if match is None:
        match = next((m for m in entries if m.get("state") == "loaded"), None)
    if not match:
        return 0
    for key in ("loaded_context_length", "max_context_length"):
        value = match.get(key)
        if isinstance(value, int) and value > 0:
            return value
    return 0


def _resolve_local(
    temperature: float, max_tokens: int, context_tokens: int = 0
) -> LLMConfig:
    """Build the ``local`` config, or raise ``LLMError`` with the fix.

    ``temperature``/``max_tokens`` are passed in rather than re-read from the
    environment: ``resolve_config`` already read them once, and reading twice
    would log the same "not a number" warning twice.
    """
    base_url = os.environ.get("JOBRAG_LM_BASE_URL", DEFAULT_LOCAL_BASE_URL).rstrip("/")
    if not local_reachable(base_url):
        raise LLMError(
            f"no local server at {base_url} — start LM Studio's server "
            "(Developer tab → Load model) or set JOBRAG_LM_BASE_URL in .env"
        )
    has_token = bool(
        os.environ.get("LM_API_TOKEN") or os.environ.get("JOBRAG_LM_API_KEY")
    )
    model = os.environ.get("JOBRAG_MODEL", "")
    if not model:
        try:
            models = _local_models(base_url)
        except _AuthRequired:
            # LM Studio 401s both when no token is configured and when the
            # wrong one is — the two mistakes need different instructions.
            if not has_token:
                raise LLMError(
                    f"{base_url} needs an auth token (LM Studio ≥ 0.3.29) — "
                    "put LM_API_TOKEN in .env; .env.example shows where the "
                    "token lives"
                ) from None
            raise LLMError(
                f"{base_url} rejected the auth token — LM Studio shows it "
                "next to its server toggle; check LM_API_TOKEN in .env "
                "(copy .env.example)"
            ) from None
        model = (models or [""])[0]
    if not model:
        raise LLMError(
            f"{base_url} has no model loaded — open LM Studio and load one, "
            "or set JOBRAG_MODEL in .env"
        )
    # LM Studio's auth token; older servers ignore the header entirely.
    api_key = os.environ.get("LM_API_TOKEN") or os.environ.get("JOBRAG_LM_API_KEY") \
        or "jobrag"
    if context_tokens <= 0:
        context_tokens = _local_context_length(base_url, model)
    return LLMConfig(
        backend="local",
        base_url=base_url,
        api_key=api_key,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        context_tokens=context_tokens,
    )


def _resolve_api(
    temperature: float, max_tokens: int, context_tokens: int = 0
) -> LLMConfig:
    """Build the ``api`` config, or raise ``LLMError`` when no key is set."""
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise LLMError(
            "backend=api needs OPENAI_API_KEY — put it in .env "
            "(see .env.example)"
        )
    return LLMConfig(
        backend="api",
        base_url=os.environ.get("OPENAI_BASE_URL", DEFAULT_API_BASE_URL).rstrip("/"),
        api_key=api_key,
        model=os.environ.get("OPENAI_MODEL") or os.environ.get("JOBRAG_MODEL")
        or DEFAULT_API_MODEL,
        temperature=temperature,
        max_tokens=max_tokens,
        context_tokens=context_tokens,
    )


def resolve_config(backend: str = "auto") -> LLMConfig:
    """Work out which backend to use from ``.env`` + the environment.

    ``auto`` prefers a configured cloud key, then a *working* local server,
    and otherwise degrades to the extractive backend — so the chat UI
    always runs, even with nothing configured.  Explicit backends are
    honoured strictly and raise ``LLMError`` when they cannot work, so a
    misconfiguration is reported instead of silently downgraded.
    """
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")

    load_env_file()
    temperature = _float_env("JOBRAG_TEMPERATURE", 0.2)
    max_tokens = _int_env("JOBRAG_MAX_TOKENS", 1024)
    context_tokens = max(0, _int_env("JOBRAG_CONTEXT_TOKENS", 0))

    if backend == "extractive":
        return LLMConfig(
            backend="extractive", temperature=temperature, max_tokens=max_tokens,
            context_tokens=context_tokens,
        )

    if backend == "api":
        return _resolve_api(temperature, max_tokens, context_tokens)

    if backend == "local":
        return _resolve_local(temperature, max_tokens, context_tokens)

    # backend == "auto"
    if os.environ.get("OPENAI_API_KEY"):
        return _resolve_api(temperature, max_tokens, context_tokens)
    try:
        return _resolve_local(temperature, max_tokens, context_tokens)
    except LLMError as exc:
        # Degrade rather than refuse: the extractive answerer is always
        # correct, and the warning says exactly how to get a real backend.
        _logger.warning("%s — falling back to the extractive answerer", exc)
        return LLMConfig(
            backend="extractive", temperature=temperature, max_tokens=max_tokens,
            context_tokens=context_tokens,
        )


# ---------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------

class LLMClient:
    """Thin wrapper over an OpenAI-compatible chat endpoint, with streaming.

    The ``openai`` package is imported lazily so the OCR path never loads it
    and ``backend=extractive`` never needs it installed at all.
    """

    def __init__(self, config: LLMConfig):
        if config.backend == "extractive":
            raise ValueError("the extractive backend needs no client")
        self.config = config
        self._client = None

    @property
    def model(self) -> str:
        return self.config.model

    @property
    def backend(self) -> str:
        return self.config.backend

    @property
    def prompt_budget(self) -> Optional[int]:
        return self.config.prompt_budget

    def _ensure(self):
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover - guard only
                raise LLMError(
                    "the `openai` package is required for this backend: "
                    "`uv pip install openai`"
                ) from exc
            self._client = OpenAI(
                base_url=self.config.base_url,
                api_key=self.config.api_key,
                timeout=120.0,
            )
        return self._client

    def _request(self, messages: List[Dict[str, str]], stream: bool):
        client = self._ensure()
        try:
            return client.chat.completions.create(
                model=self.config.model,
                messages=messages,  # type: ignore[arg-type]
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                stream=stream,
            )
        except Exception as exc:
            raise self._explain(exc) from exc

    def _explain(self, exc: Exception) -> LLMError:
        """Turn an SDK exception into an actionable message."""
        name = type(exc).__name__
        text = str(exc)
        if is_context_length_error(exc):
            return ContextLengthError(
                f"prompt is too long for {self.config.model!r}'s context "
                f"window ({text}) — lower chunks per answer, start a new "
                "chat, or raise the context length in LM Studio / "
                "JOBRAG_CONTEXT_TOKENS"
            )
        if "Connection" in name or "connect" in text.lower():
            return LLMError(
                f"cannot reach {self.config.base_url} — is the server running?"
            )
        if "Authentication" in name or "401" in text or "invalid_api_key" in text:
            if self.config.is_local:
                hint = "set LM_API_TOKEN in .env (LM Studio → Developer → auth token)"
            else:
                hint = "check OPENAI_API_KEY in .env"
            return LLMError(f"authorisation failed: {hint}")
        if "NotFound" in name or "model" in text.lower() and "exist" in text.lower():
            return LLMError(
                f"model {self.config.model!r} not found on {self.config.base_url} "
                "— set JOBRAG_MODEL/OPENAI_MODEL in .env"
            )
        return LLMError(f"{name}: {text}")

    def complete(self, messages: List[Dict[str, str]]) -> str:
        """Blocking completion; returns the full reply text."""
        response = self._request(messages, stream=False)
        try:
            return response.choices[0].message.content or ""
        except Exception as exc:
            raise self._explain(exc) from exc

    def stream(self, messages: List[Dict[str, str]]) -> Iterator[str]:
        """Yield the reply in chunks as they arrive."""
        response = self._request(messages, stream=True)
        try:
            for chunk in response:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    yield delta
        except LLMError:
            raise
        except Exception as exc:
            raise self._explain(exc) from exc
