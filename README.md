# DocuMind AI

A production-focused document intelligence API for ingesting files, indexing them with hybrid retrieval, and answering questions using Retrieval-Augmented Generation (RAG).

## Features

- Multi-format upload support (`.txt`, `.md`, `.rst`, `.pdf`)
- Chunking and vector indexing with ChromaDB
- Hybrid retrieval (vector + BM25) using rank fusion
- LLM-backed answer generation with source chunks
- API key protection for non-health endpoints
- Basic tests and developer tooling

## Project Layout

```text
documind-ai/
├── src/docintel/
│   ├── api/
│   │   ├── main.py
│   │   ├── models.py
│   │   └── routes.py
│   ├── core/
│   │   ├── auth.py
│   │   └── config.py
│   └── services/
│       ├── document_store.py
│       ├── generation.py
│       ├── retrieval.py
│       └── vector_store.py
├── tests/
├── pyproject.toml
├── Makefile
├── Dockerfile
└── .env.example
```

## Quick Start

### 1) Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2) Configure

```bash
cp .env.example .env
```

Set:

- `OPENAI_API_KEY`
- `API_KEY` (your app auth token)

Optional:

- `CHROMA_HOST` / `CHROMA_PORT` if using external Chroma.

### 3) Run

```bash
make dev
```

Open docs: [http://localhost:8000/docs](http://localhost:8000/docs)

## API Overview

### Health

- `GET /api/v1/health`

### Documents

- `POST /api/v1/documents/upload` (multipart form upload)
- `GET /api/v1/documents`
- `GET /api/v1/documents/{doc_id}`
- `DELETE /api/v1/documents/{doc_id}`
- `DELETE /api/v1/documents`

### Query

- `POST /api/v1/query`

All document and query endpoints require:

```http
X-API-Key: <your-api-key>
```

## Example Query Request

```json
{
  "question": "Summarize the key findings in the uploaded policy document.",
  "top_k": 5,
  "alpha": 0.6
}
```

## Production Notes

- Use a managed Chroma deployment (or dedicated vector DB) for scale.
- Put the API behind a gateway and rotate API keys.
- Replace JSON metadata persistence with PostgreSQL for multi-instance writes.
- Add structured logging and tracing for distributed environments.

## Running Tests

```bash
make test
```

## **License**

MIT License — see the [LICENSE](LICENSE) file.

