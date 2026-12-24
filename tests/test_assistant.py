import json

from assistant import NO_CONTEXT_ANSWER, RAGAssistant
from logger import RetrievalLogger
from models import GenerationDecision, RetrievedChunk


class FakeRetriever:
    def __init__(self, chunks):
        self.chunks = chunks

    def retrieve(self, question, top_k=3):
        return self.chunks


class FakeGenerator:
    def __init__(self, decision):
        self.decision = decision
        self.calls = 0

    def generate(self, question, chunks):
        self.calls += 1
        return self.decision


def test_assistant_returns_grounded_sources_and_logs_chunks(tmp_path):
    chunk = RetrievedChunk(
        source="maintenance_manual.txt",
        text="Inspect belt tension and roller alignment.",
        distance=0.2,
    )
    generator = FakeGenerator(
        GenerationDecision(
            supported=True,
            answer="Inspect belt tension and roller alignment.",
        )
    )
    log_path = tmp_path / "logs" / "retrieval.jsonl"
    assistant = RAGAssistant(
        FakeRetriever([chunk]),
        generator,
        RetrievalLogger(log_path),
    )

    response = assistant.ask("What should I inspect?")

    logged = json.loads(log_path.read_text(encoding="utf-8").strip())
    assert response.supported is True
    assert response.sources == ["maintenance_manual.txt"]
    assert logged["retrieved_chunks"][0]["text"] == chunk.text
    assert logged["answer"] == response.answer


def test_assistant_refuses_when_retrieval_is_far_from_question(tmp_path):
    chunk = RetrievedChunk(
        source="maintenance_manual.txt",
        text="Inspect belt tension.",
        distance=1.2,
    )
    generator = FakeGenerator(
        GenerationDecision(supported=True, answer="Unsupported content.")
    )
    assistant = RAGAssistant(
        FakeRetriever([chunk]),
        generator,
        RetrievalLogger(tmp_path / "retrieval.jsonl"),
    )

    response = assistant.ask("Who invented the telephone?")

    assert response.supported is False
    assert response.answer == NO_CONTEXT_ANSWER
    assert response.sources == []
    assert generator.calls == 0
