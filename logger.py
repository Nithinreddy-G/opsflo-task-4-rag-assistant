import json
from pathlib import Path

from models import RAGResponse


class RetrievalLogger:
    def __init__(self, log_path: str | Path) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, response: RAGResponse) -> None:
        with self.log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(
                json.dumps(response.model_dump(mode="json"), ensure_ascii=False) + "\n"
            )
