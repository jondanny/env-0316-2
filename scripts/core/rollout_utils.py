"""
Shared utilities for game environment rollout functions.
"""
import re

REASONING_TAG_PAIRS = [
    ("think", "think"),
    ("thinking", "thinking"),
    ("reasoning", "reasoning"),
    ("thought", "thought"),
    ("reflection", "reflection"),
]


def remove_reasoning_tags(text: str) -> str:
    """Remove reasoning/thinking tags from model output."""
    cleaned = text
    for tag_name, close_name in REASONING_TAG_PAIRS:
        cleaned = re.sub(
            rf"<{tag_name}>.*?</{close_name}>",
            "",
            cleaned,
            flags=re.DOTALL | re.IGNORECASE,
        )
        close_tag = f"</{close_name}>"
        if close_tag in cleaned:
            cleaned = cleaned.split(close_tag)[-1]
        open_match = re.search(rf"<{tag_name}>", cleaned, flags=re.IGNORECASE)
        if open_match:
            cleaned = cleaned[: open_match.start()]
    cleaned = re.sub(r"\n\s*\n\s*\n", "\n\n", cleaned)
    return cleaned.strip()


def requests_post_with_retry(
    url: str,
    json: dict,
    timeout: int,
    max_retries: int = 3,
    backoff_factor: float = 1.0,
):
    """
    POST request with exponential backoff retry.
    """
    import requests
    import time

    last_exc = None
    for attempt in range(max_retries):
        try:
            res = requests.post(url, json=json, timeout=timeout)
            res.raise_for_status()
            return res
        except Exception as e:
            last_exc = e
            if attempt < max_retries - 1:
                sleep_time = backoff_factor * (2**attempt)
                time.sleep(sleep_time)
    raise last_exc
