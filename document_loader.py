from dataclasses import dataclass
from pathlib import Path


class DocumentLoadError(RuntimeError):
    pass


@dataclass(frozen=True)
class TextDocument:
    source: str
    content: str


def load_documents(directory: str | Path) -> list[TextDocument]:
    document_directory = Path(directory)
    if not document_directory.is_dir():
        raise DocumentLoadError(f"Document directory does not exist: {document_directory}")

    files = sorted(document_directory.glob("*.txt"))
    if not files:
        raise DocumentLoadError(f"No .txt maintenance documents found in {document_directory}")

    documents: list[TextDocument] = []
    for path in files:
        try:
            content = path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise DocumentLoadError(f"Could not read document {path.name}: {exc}") from exc
        if content:
            documents.append(TextDocument(source=path.name, content=content))

    if not documents:
        raise DocumentLoadError(f"No non-empty text documents found in {document_directory}")
    return documents
