# SPEC.md — My Notes Study Bot

## Overview

A fully local Retrieval-Augmented Generation (RAG) chatbot that answers
questions based exclusively on the student's own PDF lecture notes.
No external APIs or cloud services are required at runtime.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                     INGESTION (once)                    │
│                                                         │
│  ./notes/**/*.pdf                                       │
│        │                                                │
│        ▼                                                │
│  PyPDFLoader (LangChain)                                │
│        │                                                │
│        ▼                                                │
│  RecursiveCharacterTextSplitter                         │
│  chunk_size=1000, overlap=200                           │
│        │                                                │
│        ▼                                                │
│  HuggingFace Embeddings                                 │
│  (all-MiniLM-L6-v2, 384-dim)                            │
│        │                                                │
│        ▼                                                │
│  ChromaDB (persisted to ./chroma_db_notes/)             │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│                    QUERY (per request)                  │
│                                                         │
│  User Question (Streamlit UI)                           │
│        │                                                │
│        ▼                                                │
│  Embed question with all-MiniLM-L6-v2                   │
│        │                                                │
│        ▼                                                │
│  ChromaDB similarity search → Top 10 chunks             │
│        │                                                │
│        ▼                                                │
│  Prompt Template (context + question)                   │
│        │                                                │
│        ▼                                                │
│  Llama3:8b via Ollama (local LLM)                       │
│        │                                                │
│        ▼                                                │
│  StrOutputParser → Streamlit Chat Response              │
└─────────────────────────────────────────────────────────┘
```

---

## File Structure

```
mandai-study-bot/
├── main.py              # RAG pipeline (load, chunk, embed, chain)
├── app.py               # Streamlit chat UI
├── pyproject.toml       # uv dependency management
├── uv.lock              # Locked dependency versions
├── .python-version      # Python 3.12
├── .gitignore
├── SPEC.md              # This document
├── chat-transcript.md   # AI assistant conversation transcript
└── notes/               # Student PDF notes (not committed to git)
```

---

## Data Source

- **Type:** Personal PDF lecture notes
- **Location:** `./notes/` directory
- **Organisation:** Subfolders by module (e.g. `./notes/SC1003/`, `./notes/SC1005/`)
- **Loader:** `PyPDFLoader` via `DirectoryLoader` (LangChain)
- **Source citation:** Each chunk is prepended with `[Source: <file_path>]`
  so the LLM can cite which module and file it used in its answer

---

## Chunking Strategy

| Parameter     | Value                          |
| ------------- | ------------------------------ |
| Splitter      | RecursiveCharacterTextSplitter |
| Chunk size    | 1000 tokens                    |
| Chunk overlap | 200 tokens                     |

**Rationale:**

- `RecursiveCharacterTextSplitter` tries to split on natural boundaries
  (paragraphs → sentences → words) before falling back to characters,
  preserving semantic coherence within each chunk.
- 1000-token chunks are large enough to contain a complete concept but
  small enough for precise retrieval.
- 200-token overlap prevents important context from being lost at chunk
  boundaries.

---

## Embedding Model

| Parameter  | Value                                    |
| ---------- | ---------------------------------------- |
| Library    | `langchain-huggingface`                  |
| Model      | `sentence-transformers/all-MiniLM-L6-v2` |
| Dimensions | 384                                      |
| Runs       | Fully local (no API key required)        |

**Rationale:**

- `all-MiniLM-L6-v2` is a lightweight, fast, and well-performing
  sentence embedding model suitable for semantic similarity tasks.
- Running locally avoids API costs and keeps all student data private.

---

## Vector Storage

| Parameter         | Value                |
| ----------------- | -------------------- |
| Store             | ChromaDB             |
| Persist directory | `./chroma_db_notes/` |
| Top-K retrieval   | 10                   |

**Rationale:**

- ChromaDB runs entirely locally with no setup beyond pip install.
- Persisting to disk means the vector store survives app restarts
  without re-embedding.

---

## Language Model

| Parameter | Value              |
| --------- | ------------------ |
| Model     | `llama3:8b`        |
| Provider  | Ollama (local)     |
| Library   | `langchain-ollama` |

**Rationale:**

- Llama3:8b is a capable open-source model that runs locally,
  ensuring zero cost and full data privacy.

---

## Prompt Engineering

```
You are a helpful study assistant. Answer the question based ONLY
on the following context taken from the student's notes.
The context includes a [Source: ...] tag showing which file and
module the notes came from.

Context:
{context}

Question: {question}

Instructions:
- Answer in a clear, structured way using bullet points or
  numbered steps where appropriate.
- Always mention which file or module the information came from.
- If the answer cannot be found in the context, respond with:
  "I don't have notes on this topic. Please check your lecture
  slides directly."
- Do NOT make up information that is not in the context.
```

**Key decisions:**

- `ONLY` is emphasised to prevent hallucination beyond the notes.
- Source citation is instructed explicitly to make retrieval traceable.
- A fallback phrase is defined so the model gracefully handles
  out-of-scope questions instead of guessing.

---

## Package Management

- Managed with [`uv`](https://astral.sh/uv)
- Dependencies declared in `pyproject.toml`
- Exact versions locked in `uv.lock` for reproducibility

### Setup Commands

```bash
# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install all dependencies
uv sync

# Pull the LLM
ollama pull llama3

# Run the app
uv run streamlit run app.py
```
