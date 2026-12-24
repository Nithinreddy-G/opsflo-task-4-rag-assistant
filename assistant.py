from pathlib import Path

from llm_handler import OllamaAnswerGenerator
from logger import RetrievalLogger
from models import RAGResponse
from retriever import MaintenanceRetriever


NO_CONTEXT_ANSWER = (
    "The maintenance knowledge base does not provide enough information to answer."
)
MAX_COSINE_DISTANCE = 0.85


class RAGAssistant:
    def __init__(
        self,
        retriever: MaintenanceRetriever,
        answer_generator: OllamaAnswerGenerator,
        logger: RetrievalLogger,
    ) -> None:
        self.retriever = retriever
        self.answer_generator = answer_generator
        self.logger = logger

    def ask(self, question: str, top_k: int = 3) -> RAGResponse:
        chunks = self.retriever.retrieve(question, top_k=top_k)
        if chunks and min(chunk.distance for chunk in chunks) <= MAX_COSINE_DISTANCE:
            decision = self.answer_generator.generate(question, chunks)
        else:
            decision = None

        supported = decision is not None and decision.supported
        answer = decision.answer if supported else NO_CONTEXT_ANSWER
        response = RAGResponse(
            question=question,
            answer=answer,
            supported=supported,
            sources=sorted({chunk.source for chunk in chunks}) if supported else [],
            retrieved_chunks=chunks,
        )
        self.logger.log(response)
        return response
