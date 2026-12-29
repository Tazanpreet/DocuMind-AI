# DocuMind AI

Enterprise document intelligence with citations. **NLP + RAG + Generative.**
Upload PDFs, Word files or text, then ask questions. Every answer is grounded in your documents and carries `[n]` citations pointing to the source file, page and passage.

## Architecture

```
Upload -> Loaders (PDF/DOCX/TXT) -> NLP (clean, sentence split, chunk, keywords, entities)
      -> Hybrid index: BM25 (lexical) + dense vectors (semantic) -> Reciprocal Rank Fusion
Question -> top-k chunks -> Generator (Ollama LLM or extractive fallback) -> answer + citations
```

| Pillar | Where | What it does |
|---|---|---|
| NLP | `app/nlp.py` | Cleaning, tokenization, stopwords, sentence-aware chunking with overlap, keyword + entity extraction |
| RAG | `app/retrieval.py`, `app/store.py` | Own BM25 implementation + dense retrieval (TF-IDF/LSA by default, MiniLM if installed), fused with RRF |
| Generative | `app/generation.py` | Local LLM via Ollama with a citation-forcing prompt, or a zero-dependency extractive fallback |

Everything is free and runs locally (no paid APIs).

## Run (Windows PowerShell)

```powershell
cd documind
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://localhost:8000 and upload `sample_docs/acme_policy.txt`. API docs are at http://localhost:8000/docs.

### Optional upgrades (still free)

- Better semantic search: `pip install sentence-transformers`
- Real generative answers: install [Ollama](https://ollama.com), run `ollama pull llama3.2`, then
  ```powershell
  $env:OLLAMA_MODEL="llama3.2"
  uvicorn app.main:app --reload
  ```

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/documents` | Upload a file (multipart `file`) |
| GET | `/api/documents` | List documents with keywords and entities |
| DELETE | `/api/documents/{id}` | Remove a document |
| POST | `/api/ask` | `{ "question": "...", "top_k": 5, "doc_ids": [] }` returns answer, citations, retrieval scores |
| GET | `/api/health` | Active retrieval and generation backends |

## Tests

```powershell
pytest -q
```

## Limits and next steps

- Scanned PDFs need OCR first (e.g. Tesseract).
- Index is in-memory and rebuilt on each upload, which is fine up to a few thousand chunks. For more, swap in FAISS or Chroma.
- Ideas: reranker (cross-encoder), conversation memory, per-document access control, evaluation set with recall@k.
