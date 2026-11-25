"""One judge call to the Anthropic API.

The key is read from the environment. Put ``ANTHROPIC_API_KEY=...`` in a
``.env`` file at the repository root (see ``.env.example``) or export it.
"""
from __future__ import annotations

import json
import os
import re
import sys

#: The paper's labels were produced by Claude Opus 5. Set DYAFDB_JUDGE_MODEL to
#: judge with another model, and keep one model for a whole batch.
DEFAULT_MODEL = "claude-opus-5"
MAX_TOKENS = 16000

_client = None


def _load_env() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass


def model() -> str:
    _load_env()
    return os.environ.get("DYAFDB_JUDGE_MODEL", DEFAULT_MODEL)


def _get_client():
    global _client
    if _client is None:
        import anthropic
        _load_env()
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise SystemExit("Anthropic API key missing. Set ANTHROPIC_API_KEY in .env "
                             "or the environment.")
        _client = anthropic.Anthropic()
    return _client


def ask(prompt: str, system: str, timeout: float = 180.0) -> dict | None:
    """Send one prompt and return the JSON object in the reply, or None.

    None means the call failed, the model declined, or the reply held no JSON
    object. The caller leaves such a run unlabelled, so a later pass retries it.
    """
    import anthropic
    try:
        response = _get_client().with_options(timeout=timeout).messages.create(
            model=model(), max_tokens=MAX_TOKENS, system=system,
            messages=[{"role": "user", "content": prompt}])
    except anthropic.AuthenticationError:
        raise SystemExit("Anthropic API key invalid. Set ANTHROPIC_API_KEY in .env "
                         "or the environment.")
    except anthropic.RateLimitError as e:
        print(f"    judge call rate limited after retries: {e.message}", file=sys.stderr)
        return None
    except anthropic.APIStatusError as e:
        print(f"    judge call failed ({e.status_code}): {e.message}", file=sys.stderr)
        return None
    except anthropic.APIConnectionError as e:
        print(f"    judge call failed (connection): {e}", file=sys.stderr)
        return None
    if response.stop_reason == "refusal":
        return None
    text = "".join(b.text for b in response.content if b.type == "text")
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
