from pathlib import Path

import chromadb

from chunking import TextChunk
from models import RetrievedChunk


class ChromaVectorStore:
    def __init__(
        self,
        persist_directory: str | Path,
        collection_name: str = "maintenance_documents",
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.persist_directory))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_chunks(
        self,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Every text chunk must have exactly one embedding")
        if not chunks:
            raise ValueError("At least one text chunk is required")

        expected_ids = {chunk.id for chunk in chunks}
        existing = self.collection.get(include=["metadatas"])
        stale_ids = [
            chunk_id
            for chunk_id in existing["ids"]
            if chunk_id not in expected_ids
        ]
        if stale_ids:
            self.collection.delete(ids=stale_ids)

        self.collection.upsert(
            ids=[chunk.id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            embeddings=embeddings,
            metadatas=[
                {"source": chunk.source, "chunk_index": chunk.index}
                for chunk in chunks
            ],
        )

    def search(self, embedding: list[float], top_k: int = 3) -> list[RetrievedChunk]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        count = self.collection.count()
        if count == 0:
            return []

        matches = self.collection.query(
            query_embeddings=[embedding],
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"],
        )
        documents = matches["documents"][0]
        metadatas = matches["metadatas"][0]
        distances = matches["distances"][0]
        return [
            RetrievedChunk(
                source=metadata["source"],
                text=document,
                distance=distance,
            )
            for document, metadata, distance in zip(documents, metadatas, distances)
        ]
