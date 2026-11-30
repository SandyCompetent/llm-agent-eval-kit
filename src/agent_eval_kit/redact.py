"""Best-effort secret redaction for anything that ends up in logs, reports or errors.

Values come from three places:

* environment variables whose names look like credentials (``*_API_KEY``, ``*_TOKEN``...)
* values registered at runtime, for example HTTP target auth headers
* well-known key shapes (OpenAI/Anthropic ``sk-...``, Google ``AIza...``, bearer tokens)
"""

from __future__ import annotations

import os
import re
import threading

MASK = "***"
_MIN_SECRET_LENGTH = 8
_SECRET_ENV_SUFFIXES = ("_KEY", "_TOKEN", "_SECRET", "_PASSWORD", "_API_KEY")

_PLAIN_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"AIza[0-9A-Za-z_\-]{30,}"),
)
_BEARER_PATTERN = re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/\-]{8,}=*")

_registered: set[str] = set()
_lock = threading.Lock()


def register_secret(value: str | None) -> None:
    """Mask ``value`` wherever :func:`redact` is applied from now on."""
    if value and len(value) >= _MIN_SECRET_LENGTH:
        with _lock:
            _registered.add(value)


def _known_secrets() -> list[str]:
    env_values = {
        value
        for name, value in os.environ.items()
        if name.upper().endswith(_SECRET_ENV_SUFFIXES) and len(value) >= _MIN_SECRET_LENGTH
    }
    with _lock:
        values = env_values | _registered
    # Longest first so a secret that contains another secret is masked whole.
    return sorted(values, key=len, reverse=True)


def redact(text: str) -> str:
    """Return ``text`` with known secrets and key-shaped strings replaced by ``***``."""
    if not text:
        return text
    for secret in _known_secrets():
        text = text.replace(secret, MASK)
    for pattern in _PLAIN_PATTERNS:
        text = pattern.sub(MASK, text)
    return _BEARER_PATTERN.sub(lambda m: f"{m.group(1)}{MASK}", text)
