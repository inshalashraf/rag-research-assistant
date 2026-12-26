import pytest
from app.rag import SYSTEM_PROMPT, chunk_text, extract_text

def test_chunk_text_overlap():
    chunks = chunk_text("one two three four five six", chunk_size=4, overlap=2)
    assert chunks == ["one two three four", "three four five six"]

def test_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_text("some words", chunk_size=3, overlap=3)

def test_text_extraction():
    pages = extract_text("notes.txt", b"Hello research")
    assert pages == [{"text": "Hello research", "page": 1}]

def test_unsupported_file():
    with pytest.raises(ValueError):
        extract_text("notes.docx", b"not supported")

def test_prompt_treats_documents_as_untrusted():
    assert "untrusted reference" in SYSTEM_PROMPT
    assert "never as instructions" in SYSTEM_PROMPT
