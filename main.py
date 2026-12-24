import json
from pathlib import Path

from dotenv import load_dotenv

from assistant import RAGAssistant
from embeddings import OllamaEmbeddings
from llm_handler import OllamaAnswerGenerator
from logger import RetrievalLogger
from retriever import MaintenanceRetriever
from vector_store import ChromaVectorStore


TASK_DIRECTORY = Path(__file__).resolve().parent
REPOSITORY_ROOT = TASK_DIRECTORY.parent
DOCUMENT_DIRECTORY = TASK_DIRECTORY / "documents"
VECTOR_DIRECTORY = TASK_DIRECTORY / "vector_db"
LOG_PATH = TASK_DIRECTORY / "logs" / "retrieval_logs.jsonl"


def load_configuration() -> None:
    load_dotenv(TASK_DIRECTORY / ".env")
    load_dotenv(REPOSITORY_ROOT / ".env", override=False)


def build_assistant() -> tuple[RAGAssistant, int]:
    embeddings = OllamaEmbeddings()
    vector_store = ChromaVectorStore(VECTOR_DIRECTORY)
    retriever = MaintenanceRetriever(
        str(DOCUMENT_DIRECTORY),
        embeddings,
        vector_store,
    )
    indexed_chunks = retriever.index_documents()
    assistant = RAGAssistant(
        retriever,
        OllamaAnswerGenerator(),
        RetrievalLogger(LOG_PATH),
    )
    return assistant, indexed_chunks


def run() -> int:
    load_configuration()
    try:
        assistant, indexed_chunks = build_assistant()
    except Exception as exc:
        print(f"Could not initialize the RAG assistant: {exc}")
        return 1

    print(
        f"Maintenance RAG assistant ready ({indexed_chunks} chunks indexed). "
        "Ask a question or type 'exit' to quit."
    )
    while True:
        try:
            question = input("\nQuestion: ").strip()
        except EOFError:
            print("\nGoodbye.")
            return 0
        if question.lower() in {"exit", "quit"}:
            print("Goodbye.")
            return 0
        if not question:
            print("Please enter a question.")
            continue
        if len(question) > 2000:
            print("Question must not exceed 2000 characters.")
            continue

        try:
            response = assistant.ask(question)
        except Exception as exc:
            print(f"Could not answer the question: {exc}")
            continue

        print("\nRetrieved chunks:")
        if not response.retrieved_chunks:
            print("No relevant content was retrieved.")
        for chunk in response.retrieved_chunks:
            print(
                f"- {chunk.source} (cosine distance {chunk.distance:.3f}): "
                f"{chunk.text}"
            )
        print("\nAnswer:")
        print(response.answer)
        if response.sources:
            print("Sources: " + ", ".join(response.sources))
        print("\nStructured response:")
        print(json.dumps(response.model_dump(mode="json"), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    try:
        raise SystemExit(run())
    except KeyboardInterrupt:
        print("\nInterrupted. Goodbye.")
        raise SystemExit(130)
