from dataclasses import dataclass
from hashlib import sha256

from langchain_text_splitters import RecursiveCharacterTextSplitter

from document_loader import TextDocument


@dataclass(frozen=True)
class TextChunk:
    id: str
    source: str
    index: int
    text: str


def chunk_documents(
    documents: list[TextDocument],
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[TextChunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be at least zero and smaller than chunk_size")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        add_start_index=False,
    )
    chunks: list[TextChunk] = []
    for document in documents:
        for index, text in enumerate(splitter.split_text(document.content)):
            chunk_id = sha256(f"{document.source}:{index}".encode("utf-8")).hexdigest()
            chunks.append(
                TextChunk(
                    id=chunk_id,
                    source=document.source,
                    index=index,
                    text=text,
                )
            )
    return chunks
