# Notebook RAG (Streamlit + LangGraph)

## Why LangGraph
LangGraph is a strong fit for this project because it supports stateful, multi-step agent workflows with explicit graph structure, conditional routing, and iterative retrieval. Those capabilities map directly to the required phases (analysis → planning → retrieval → answering → verification) and make it easy to add cycles when the verifier requests more context.

## Features
- Notebook management with SQLite metadata and per-notebook ChromaDB collections
- File uploads (PDF, TXT, MD, DOCX) and URL ingestion (with Playwright fallback)
- Hybrid retrieval (vector + BM25) with optional cross-encoder reranking
- LangGraph agent with query analysis, retrieval planning, multi-step reasoning, verification
- Run-level audit trail + user feedback (thumbs up/down)
- Export chat history and notebook reports

## Setup
1. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Configure environment variables:

```bash
cp .env.example .env
```

Populate the API keys you plan to use.

3. (Optional) Install Playwright browsers:

```bash
playwright install chromium
```

4. Run the app:

```bash
streamlit run app.py
```

## Environment Variables
- `OPENAI_API_KEY`
- `OPENROUTER_API_KEY`
- `CEREBRAS_API_KEY`
- `GEMINI_API_KEY`

## Usage
1. Create a notebook in the sidebar.
2. Upload files or add URLs in the Documents tab.
3. Click **Process Files** to chunk and embed.
4. Ask questions in the Chat tab.
5. Inspect run logs, add feedback, and export reports in Analytics.

## Architecture Overview

```
notebook-webpage_rag/
├── app.py
├── agents/
├── utils/
├── config/
├── uploaded_files/
├── vector_db/
└── notebooks.db
```

### Agent Workflow (LangGraph)
```mermaid
graph TD
    A[Analyze Query] --> B[Plan Retrieval]
    B --> C[Retrieve]
    C --> D[Generate Answer]
    D -->|needs verification| E[Verify]
    E -->|needs more context| C
    E -->|ok| F[End]
    D -->|no docs| F
```

### How the Agent Decides to Retrieve More
The verifier node checks for missing citations, inconsistencies, or gaps. If it returns `needs_more_context = true`, the graph loops back to the retriever. The retriever re-queries using sub-questions identified during analysis, then merges and reranks results.

### Multi-hop Questions
The query analyzer proposes sub-questions. When the retrieval planner marks `multi_step=true`, the retriever runs searches for each sub-question and merges results. This allows comparisons and multi-hop reasoning (e.g., "Compare X and Y").

### Source Attribution Strategy
Chunks carry source metadata (file name or URL, page, chunk index). The answer generator is prompted to cite sources in `[Source: ..., Page: X]` format, and the UI provides a structured source list per response.

### Hallucination Mitigation
- Retrieval-augmented context is required for answer generation.
- The verifier checks citations and alignment with sources.
- If no relevant chunks are found, the system returns a clear fallback response.

## Configuration
Edit `config/config.yaml` to tune:
- Chunking (size, overlap)
- Retrieval (top_k, threshold, hybrid weight, rerank toggle)
- LLM providers and models

Prompts live in `config/prompt_config.yaml`.

## Error Handling
- Provider/API errors are caught and surfaced in UI.
- Document parsing failures are logged and skipped.
- Missing dependencies (e.g., Playwright) degrade gracefully to requests + BeautifulSoup.

## Tests (Optional)
Run the test suite:

```bash
pytest -q
```

## Notes
- For Ollama, ensure the server is running at `http://localhost:11434` and the model is pulled.
- For JavaScript-heavy pages, Playwright is used when available.
