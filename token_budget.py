"""Rough token estimation and prompt trimming (no external tokenizer)."""


def estimate_tokens(text: str) -> int:
    """Approximate tokens: ~4 chars/token for English, min 1 per word chunk."""
    if not text:
        return 0
    return max(len(text) // 4, len(text.split()))


def trim_to_budget(text: str, max_tokens: int) -> str:
    """Trim text from the middle so head (instructions) and tail survive."""
    if estimate_tokens(text) <= max_tokens:
        return text
    keep_chars = max_tokens * 4
    head = text[: keep_chars // 2]
    tail = text[-keep_chars // 2 :]
    return head + "\n...[trimmed]...\n" + tail
