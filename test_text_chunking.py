"""Tests for text_chunking.split_into_chunks (run: python -m pytest, or directly)."""
from text_chunking import split_into_chunks


def test_empty_and_whitespace():
    assert split_into_chunks("") == []
    assert split_into_chunks("   \n\n  ") == []


def test_short_text_is_one_chunk():
    assert split_into_chunks("Hello world.", max_chars=100, overlap_chars=10) == ["Hello world."]


def test_paragraphs_packed_without_loss():
    text = "\n\n".join(f"Para {i} " + "x" * 50 for i in range(5))
    chunks = split_into_chunks(text, max_chars=130, overlap_chars=0)
    assert len(chunks) > 1
    assert all(len(chunk) <= 130 for chunk in chunks)
    for i in range(5):
        assert any(f"Para {i}" in chunk for chunk in chunks)


def test_overlap_carries_context():
    text = "\n\n".join(f"Para {i} " + "y" * 80 for i in range(4))
    chunks = split_into_chunks(text, max_chars=100, overlap_chars=30)
    assert len(chunks) > 1
    # Each later chunk starts with trailing text from the previous chunk.
    for previous, chunk in zip(chunks, chunks[1:]):
        assert chunk.split("\n\n")[0] in previous


def test_oversized_sentence_hard_split():
    chunks = split_into_chunks("z" * 500, max_chars=120, overlap_chars=0)
    assert "".join(chunks) == "z" * 500
    assert all(len(chunk) <= 120 for chunk in chunks)


def test_invalid_arguments():
    for kwargs in ({"max_chars": 0}, {"max_chars": 100, "overlap_chars": 100},
                   {"max_chars": 100, "overlap_chars": -1}):
        try:
            split_into_chunks("text", **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {kwargs}")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
    print("all tests passed")
