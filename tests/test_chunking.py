import pytest

from chunking import chunk_documents
from document_loader import TextDocument


def test_chunk_documents_preserves_source_and_splits_long_text():
    document = TextDocument(
        source="manual.txt",
        content=("Inspect the belt and rollers. " * 30).strip(),
    )

    chunks = chunk_documents([document], chunk_size=100, chunk_overlap=10)

    assert len(chunks) > 1
    assert all(chunk.source == "manual.txt" for chunk in chunks)
    assert all(len(chunk.text) <= 100 for chunk in chunks)
    assert len({chunk.id for chunk in chunks}) == len(chunks)


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [(0, 0), (100, 100), (100, -1)],
)
def test_chunk_documents_rejects_invalid_sizes(chunk_size, chunk_overlap):
    with pytest.raises(ValueError):
        chunk_documents(
            [TextDocument(source="manual.txt", content="text")],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
