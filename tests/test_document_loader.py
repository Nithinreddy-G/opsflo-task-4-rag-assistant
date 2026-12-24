import pytest

from document_loader import DocumentLoadError, load_documents


def test_load_documents_returns_sorted_text_files(tmp_path):
    (tmp_path / "b.txt").write_text("Second source text", encoding="utf-8")
    (tmp_path / "a.txt").write_text("First source text", encoding="utf-8")
    (tmp_path / "ignored.md").write_text("Not a text source", encoding="utf-8")

    documents = load_documents(tmp_path)

    assert [document.source for document in documents] == ["a.txt", "b.txt"]
    assert documents[0].content == "First source text"


def test_load_documents_rejects_directory_without_text_files(tmp_path):
    with pytest.raises(DocumentLoadError, match="No .txt"):
        load_documents(tmp_path)


def test_load_documents_rejects_missing_directory(tmp_path):
    with pytest.raises(DocumentLoadError, match="does not exist"):
        load_documents(tmp_path / "missing")
