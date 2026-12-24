from chunking import TextChunk
from vector_store import ChromaVectorStore


def test_chroma_store_upserts_and_retrieves_chunks(tmp_path):
    store = ChromaVectorStore(tmp_path / "chroma")
    first = TextChunk("a", "manual.txt", 0, "Inspect belt tension")
    second = TextChunk("b", "safety.txt", 0, "Isolate equipment before repair")

    store.upsert_chunks([first, second], [[1.0, 0.0], [0.0, 1.0]])
    matches = store.search([0.95, 0.05], top_k=1)

    assert len(matches) == 1
    assert matches[0].source == "manual.txt"
    assert matches[0].text == "Inspect belt tension"
    assert matches[0].distance >= 0


def test_chroma_upsert_removes_obsolete_chunks(tmp_path):
    store = ChromaVectorStore(tmp_path / "chroma")
    old = TextChunk("old", "manual.txt", 0, "Old instruction")
    new = TextChunk("new", "manual.txt", 0, "Updated instruction")

    store.upsert_chunks([old], [[1.0, 0.0]])
    store.upsert_chunks([new], [[1.0, 0.0]])

    matches = store.search([1.0, 0.0], top_k=3)
    assert [match.text for match in matches] == ["Updated instruction"]


def test_chroma_store_rejects_mismatched_embedding_count(tmp_path):
    store = ChromaVectorStore(tmp_path / "chroma")
    chunk = TextChunk("a", "manual.txt", 0, "Instruction")

    try:
        store.upsert_chunks([chunk], [])
    except ValueError as exc:
        assert "one embedding" in str(exc)
    else:
        raise AssertionError("Expected ValueError")
