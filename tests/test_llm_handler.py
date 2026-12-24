from types import SimpleNamespace

import pytest

from llm_handler import GenerationError, OllamaAnswerGenerator
from models import RetrievedChunk


class FakeChatClient:
    def __init__(self, content):
        self.content = content
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(message=SimpleNamespace(content=self.content))


def test_generator_uses_retrieved_context_and_structured_schema():
    client = FakeChatClient(
        '{"supported":true,"answer":"Check belt tension. [maintenance_manual.txt]"}'
    )
    generator = OllamaAnswerGenerator(model="llama3.2:3b", client=client)
    chunks = [
        RetrievedChunk(
            source="maintenance_manual.txt",
            text="Inspect belt tension regularly.",
            distance=0.2,
        )
    ]

    decision = generator.generate("How do I check the belt?", chunks)

    assert decision.supported is True
    assert "belt tension" in decision.answer
    call = client.calls[0]
    assert call["model"] == "llama3.2:3b"
    assert "Inspect belt tension regularly." in call["messages"][1]["content"]
    assert call["format"]["type"] == "object"


def test_generator_returns_unsupported_decision():
    generator = OllamaAnswerGenerator(
        client=FakeChatClient(
            '{"supported":false,"answer":"The excerpts do not cover this."}'
        )
    )

    decision = generator.generate(
        "Who invented the telephone?",
        [
            RetrievedChunk(
                source="manual.txt",
                text="Inspect belt tension.",
                distance=0.3,
            )
        ],
    )

    assert decision.supported is False


def test_generator_rejects_invalid_json():
    generator = OllamaAnswerGenerator(client=FakeChatClient("not json"))

    with pytest.raises(GenerationError, match="invalid JSON"):
        generator.generate(
            "Question?",
            [
                RetrievedChunk(
                    source="manual.txt",
                    text="Manual content",
                    distance=0.1,
                )
            ],
        )


def test_generator_does_not_call_llm_without_retrieved_context():
    client = FakeChatClient("{}")
    generator = OllamaAnswerGenerator(client=client)

    decision = generator.generate("Question?", [])

    assert decision.supported is False
    assert client.calls == []
