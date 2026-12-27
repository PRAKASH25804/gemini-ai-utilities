"""Safely extract a JSON object/array from an LLM response."""
import json
import re


def extract_json(text: str):
    """Return parsed JSON from model output, or None if none is valid.

    Handles ```json code fences and stray prose around the JSON block.
    """
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    candidates = [fenced.group(1)] if fenced else []
    candidates.append(text)
    for candidate in candidates:
        candidate = candidate.strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
        start = min(
            [i for i in (candidate.find("{"), candidate.find("[")) if i != -1],
            default=-1,
        )
        if start == -1:
            continue
        for end in range(len(candidate), start, -1):
            try:
                return json.loads(candidate[start:end])
            except json.JSONDecodeError:
                continue
    return None


if __name__ == "__main__":
    print(extract_json('Here you go: ```json\n{"score": 93}\n```'))
