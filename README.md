# Task 4: Retrieval-Based AI Assistant

## Overview

This CLI RAG assistant answers maintenance questions using three local
maintenance documents. It loads and chunks the text, creates local Ollama
embeddings, stores the vectors in persistent ChromaDB, retrieves relevant
chunks, and asks a local LLM to answer only from those chunks. Retrieved
content and answers are also written to a JSON Lines log.

No API key or paid hosted service is used.

## Components

- `document_loader.py`: reads UTF-8 `.txt` documents and source names.
- `chunking.py`: splits text with `RecursiveCharacterTextSplitter` (500
  characters, 50-character overlap).
- `embeddings.py`: requests document/query embeddings from Ollama.
- `vector_store.py`: persists vectors and metadata in ChromaDB with cosine
  distance.
- `retriever.py`: indexes documents and retrieves top matching chunks.
- `llm_handler.py`: generates schema-validated JSON answers using only
  retrieved context.
- `assistant.py`: rejects empty/low-relevance retrieval and logs each response.
- `main.py`: provides the interactive terminal interface.

## Requirements

- Python 3.10+
- Ollama running locally at `http://localhost:11434`
- `llama3.2:3b` for answer generation
- `nomic-embed-text` for local embeddings

Install Ollama for Windows from https://ollama.com/download if it is not
already installed. Start the Ollama application or service.

## Windows PowerShell setup

Run from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

Verify the local server and models:

```powershell
ollama list
Invoke-RestMethod http://localhost:11434/api/tags
```

If the Ollama server is not already running, start it in a separate terminal:

```powershell
ollama serve
```

## Configuration

Defaults are used if there is no `.env` file. Optional settings can be copied
from the template:

```powershell
Copy-Item .env.example .env
```

The template contains:

```dotenv
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2:3b
OLLAMA_EMBEDDING_MODEL=nomic-embed-text
```

No credentials are required. `.env`, the Chroma database, and generated logs
are ignored by Git.

## Run

From the repository root:

```powershell
python main.py
```

Ask a maintenance question at the prompt. Type `exit` or `quit` to close the
assistant. Startup loads the documents, chunks them, creates embeddings, and
upserts the chunks in `vector_db/`.

Examples:

- "How should I investigate unusual conveyor vibration?"
- "What should I do before repairing a machine?"
- "What should I do if a temperature sensor is not responding?"
- "Who invented the telephone?"

## Example response shape

```json
{
  "question": "How should I investigate unusual conveyor vibration?",
  "answer": "Stop and isolate the equipment, then check belt tension and roller alignment.",
  "supported": true,
  "sources": ["troubleshooting_guide.txt"],
  "retrieved_chunks": [
    {
      "source": "troubleshooting_guide.txt",
      "text": "Unusual conveyor vibration can be associated with incorrect belt tension...",
      "distance": 0.31
    }
  ],
  "created_at": "2026-12-24T10:00:00+00:00"
}
```

This is an illustrative response shape, not a live model result. The actual
retrieved text and distance depend on the local model and installed documents.

The local live run was verified with the conveyor-vibration question and an
unsupported telephone-history question. It retrieved 8 document chunks during
indexing, answered the maintenance question from the cited manual/troubleshooting
chunks, and returned the knowledge-base fallback for the unrelated question.
The actual outputs and retrieved evidence are saved in
[`sample_outputs/rag_live_results.json`](./sample_outputs/rag_live_results.json).

When no sufficiently relevant context is found, the assistant returns:

> The maintenance knowledge base does not provide enough information to answer.

Every question, retrieved chunk, source, distance, and final answer is appended
to `logs/retrieval_logs.jsonl`.

## Tests

Tests use mock Ollama clients and a temporary Chroma store. They do not make
model requests:

```powershell
python -m pytest tests -v
```

## Design choices and limitations

- ChromaDB provides local persistent vector storage.
- Ollama keeps both embeddings and generation local and free of API charges.
- Recursive character splitting at 500/50 retains nearby context while keeping
  prompt excerpts bounded.
- A cosine-distance cutoff and a strict answer prompt help avoid unsupported
  answers; prompt instructions alone cannot guarantee that a generative model
  will never hallucinate.
- The included documents are a small demonstration knowledge base, not
  equipment-specific manufacturer instructions.
- Production use needs document versioning, retrieval evaluation, citations
  validated against source chunks, access control, audit retention, and human
  review for safety-critical advice.
