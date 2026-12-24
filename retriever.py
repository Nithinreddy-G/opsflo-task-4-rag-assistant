from chunking import chunk_documents
from document_loader import load_documents
from embeddings import OllamaEmbeddings
from models import RetrievedChunk
from vector_store import ChromaVectorStore


class MaintenanceRetriever:
    def __init__(
        self,
        document_directory: str,
        embeddings: OllamaEmbeddings,
        vector_store: ChromaVectorStore,
    ) -> None:
        self.document_directory = document_directory
        self.embeddings = embeddings
        self.vector_store = vector_store

    def index_documents(self, chunk_size: int = 500, chunk_overlap: int = 50) -> int:
        documents = load_documents(self.document_directory)
        chunks = chunk_documents(documents, chunk_size, chunk_overlap)
        vectors = [self.embeddings.embed_text(chunk.text) for chunk in chunks]
        self.vector_store.upsert_chunks(chunks, vectors)
        return len(chunks)

    def retrieve(self, question: str, top_k: int = 3) -> list[RetrievedChunk]:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must be a non-empty string")
        if len(question) > 2000:
            raise ValueError("Question must not exceed 2000 characters")
        query_embedding = self.embeddings.embed_text(question.strip())
        return self.vector_store.search(query_embedding, top_k=top_k)
