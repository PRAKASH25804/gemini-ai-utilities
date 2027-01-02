# Gemini AI Utilities

Small, practical Python utilities for working with the Google Gemini API —
the patterns I reuse across CampusAI, SuccessAI and AI Interview Prep.

## Utilities
- `retry.py` — exponential-backoff retry wrapper for flaky API calls
- `json_extract.py` — safely extract JSON from LLM responses (handles code fences and stray text)
- `token_budget.py` — rough token estimation and prompt trimming to a budget
- `text_chunking.py` — paragraph-aware splitting of long text into overlapping chunks for prompts / RAG (`test_text_chunking.py` covers it)
- `llm_cache.py` — in-memory TTL + LRU cache for model responses, keyed by model/prompt/parameters (`test_llm_cache.py` covers it)

## Usage
```python
from json_extract import extract_json
data = extract_json(model_response_text)
```

```python
from retry import with_retry
result = with_retry(lambda: model.generate_content(prompt))
```

```python
from text_chunking import split_into_chunks
chunks = split_into_chunks(long_document, max_chars=1200, overlap_chars=150)
```

```python
from llm_cache import LLMResponseCache, make_cache_key

cache = LLMResponseCache(max_size=128, ttl_seconds=3600)
key = make_cache_key("gemini-2.0-flash", prompt, {"temperature": 0.2})
response = cache.get_or_compute(key, lambda: model.generate_content(prompt).text)
```

No API keys are stored in this repo. Set `GEMINI_API_KEY` in your environment.

## Author
Prakash S — https://prakash-portfolio-xi.vercel.app
