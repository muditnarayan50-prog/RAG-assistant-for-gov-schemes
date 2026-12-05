# Government Schemes RAG Assistant

A local-first retrieval-augmented generation (RAG) assistant for Indian government schemes. It answers questions in English or Hindi using retrieved scheme text, cites the exact supporting passages, and abstains when the evidence or citation checks are insufficient.

## Current system

- **React interface:** TypeScript/React single-page app with a typed API client, request cancellation/retry, direct answers, structured scheme discovery, exact source panels, safe Markdown, Hindi text, responsive layouts, and keyboard-accessible dialogs. It starts empty, without mock answer data.
- **FastAPI adapter:** serves the built React app and `/api/*` from one local URL. It wraps the existing answer pipeline rather than reimplementing it, and uses non-streaming request/response calls.
- **Existing RAG core:** `AnswerGenerator` remains the single answer path for retrieval, optional reranking, broad discovery, context construction, generation, citation validation, and abstention.
- **Local by default:** Ollama is the default provider. Groq is available only when `GROQ_API_KEY` is configured and the user explicitly selects it.
- **Detailed-only React UI:** React always sends `detail: "detailed"`. The API still accepts `brief` and `detailed` to preserve existing backend and Streamlit behavior.
- **Streamlit fallback:** `app.py` remains available and uses the same RAG core.

## System architecture

### Runtime

```mermaid
flowchart TD
    U[User question] --> R[React SPA<br/>frontend/src]
    U --> S[Streamlit fallback<br/>app.py]

    R -->|GET /api/health<br/>GET /api/capabilities<br/>POST /api/answers| A[FastAPI<br/>api.py]
    A --> V[AnswerApplication<br/>api_service.py]
    V -->|lazy per-provider generator<br/>serialized generation| G[AnswerGenerator<br/>answer.py]
    S --> G

    G --> Q[resolve.py<br/>question type and scheme scope]
    G --> B{Broad-group question?}
    B -->|Yes| D[discovery.py<br/>up to 10 distinct schemes]
    B -->|No| T[retrieve.py<br/>dense or opt-in hybrid]

    T --> F[(FAISS index<br/>chunk metadata)]
    T --> L[(Optional FTS5<br/>lexical sidecar)]
    T -->|named-scheme| K[rerank.py]
    T -->|other question types| C[Context builder]
    K --> C
    D --> C

    C --> E{Enough retrieval evidence?}
    E -->|No| N[Safe abstention]
    E -->|Yes| X[Answer construction<br/>LLM or deterministic discovery]
    X -->|LLM path| L2[llm.py]
    L2 --> Y[Local Ollama<br/>or optional Groq]
    Y --> V2{Citation validation}
    X -->|deterministic path| V2
    V2 -->|valid| O[AnswerResult]
    V2 -->|invalid citation<br/>or model not found| N
    N --> O

    O -->|text, exact citations,<br/>discovery metadata| V
    V -->|typed JSON response| R
```

`AnswerApplication` lazily creates and caches one `AnswerGenerator` per provider and serializes generation per provider. Health and capability checks do not load the embedding model or LLM.

### Offline data and index pipeline

```mermaid
flowchart LR
    A[myScheme JSONL] --> B[prepare_chunks.py<br/>clean section-level chunks]
    B --> C[data/chunks.json]
    C --> D[index.py<br/>BAAI/bge-m3 embeddings]
    D --> E[(FAISS index<br/>chunks.json<br/>build_info.json)]
    E --> F[Runtime retrieval]
    C --> G[build_lexical_index.py<br/>optional]
    G --> H[(FTS5 lexical.sqlite3)]
    H --> F
```

The active index contains 30,928 chunks. Runtime loading checks row count, embedding model, and artifact fingerprint. The optional lexical sidecar must also match the index fingerprint.

## Request and answer flow

1. **Validate:** FastAPI accepts questions up to 1,000 characters, language `English` or `Hindi`, detail `brief` or `detailed`, and provider `local` or `groq`.
2. **Resolve scope:** `resolve.py` classifies the question as named-scheme, comparison, broad-group, ambiguous, or unanswerable and identifies any explicit scheme scope.
3. **Retrieve evidence:**
   - Named-scheme questions use scoped retrieval and the configured reranker.
   - Broad-group questions use discovery to select up to 10 distinct schemes, with reviewed tags as seeds and global retrieval filling remaining slots.
   - The default retrieval mode is dense; hybrid FTS5 + RRF retrieval is opt-in.
4. **Build exact context:** cited passages retain their original text and chunk identity. Citation enrichment adds no retrieval or LLM call.
5. **Generate or abstain:** local Ollama generates by default. Weak retrieval, out-of-scope citations, invalid citation numbers, missing citations, or a model `not found` response produce abstention.
6. **Format the response:** FastAPI returns text, answer mode, provider/language, exact citations, and structured discovery metadata.
7. **Render:** React displays a direct answer, discovery cards, or an abstention state. It does not parse Markdown to reconstruct scheme cards.

### Answer shapes

| Shape | Behavior |
|---|---|
| Direct answer | Generated Markdown for a named scheme or comparison, with exact source passages. |
| Scheme discovery | Up to 10 distinct scheme cards, each with its own sections, citation numbers, and passages. The deterministic list is the default. |
| Abstention | A localized not-found response and reason without invented scheme cards or citations. |

### Citation contract

Each API citation includes `index`, `chunk_id`, `citation_key`, `slug`, scheme/section, source URL, retrieval metadata, and the exact passage `text`. Discovery responses additionally include `discovered_schemes` with per-scheme `citation_numbers` and `passages`, plus `discovery` metadata (`eligible_scheme_count`, `scope_source`, and `truncated`).

The React source panel displays these exact passages. Raw HTML is disabled in generated Markdown, and external links are restricted to safe protocols.

## Quick start with the prebuilt index

### 1. Install prerequisites

- Python and the packages in `requirements.txt`
- [Ollama](https://ollama.com/) with the configured local model
- Node.js and npm for the React build
- The prebuilt index, which is not stored in Git because of its size

Download `gov-schemes-data.zip` from [Google Drive](https://drive.google.com/file/d/1rWJnjgJ32cNJHfxtQvvd722taMiqZz9r/view?usp=sharing) and unzip it in the project folder. The runtime expects:

```text
data/index/faiss.index
data/index/chunks.json
data/index/build_info.json
data/scheme_aliases.json
data/scheme_tags.json
```

Install dependencies and pull the local model:

```powershell
python -m pip install -r requirements.txt
ollama pull qwen3:4b-instruct-2507-q4_K_M
```

The first run downloads the `BAAI/bge-m3` embedding model (about 2 GB). Rebuilding the index from scratch requires a CUDA GPU; running the prebuilt index does not.

### 2. Start the React app and API on one URL

```powershell
python start_frontend.py
```

Open **http://127.0.0.1:8000**. The launcher:

- builds `frontend/dist` only when it is missing;
- runs `npm ci` only when `frontend/node_modules` is absent;
- starts FastAPI on `127.0.0.1:8000`;
- serves the SPA, static assets, and API from the same origin.

Use `python start_frontend.py --build` after frontend changes. If the build is missing, FastAPI returns build instructions instead of an empty page. Unknown non-API paths fall back to the SPA for deep links, while unknown `/api/*` paths remain 404 responses.

### Streamlit fallback

```powershell
streamlit run app.py
```

### Frontend development with hot reload

Start the API from the project root:

```powershell
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

In another terminal:

```powershell
cd frontend
npm ci
npm run dev
```

Open **http://127.0.0.1:5173**. Vite proxies `/api` to port 8000. The API allows local development origins on ports 5173 and 3000.

## Local API

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | Process readiness, provider availability, generator initialization, and index-file presence. Does not load models. |
| `GET /api/capabilities` | Languages, supported detail modes, provider availability, default provider, and question limit. |
| `POST /api/answers` | Generate a direct, discovery, or abstention response. Also accepts the trailing-slash form. |
| `GET /` and non-API paths | Serve the built React app and SPA deep links. |

Example request:

```bash
curl -X POST http://127.0.0.1:8000/api/answers \
  -H "Content-Type: application/json" \
  -d '{"question":"What are the benefits of PM-KISAN?","language":"English","detail":"detailed","provider":"local"}'
```

React always sends `detailed`. Groq is disabled in the UI unless capabilities reports it configured, and a page reload resets the selected provider to local. Groq requests send the question and retrieved context to Groq; the UI warns before submission.

Errors use a consistent `{request_id, error: {code, message, retryable}}` shape. Error codes include `invalid_request`, `provider_unavailable`, `model_unavailable`, `index_unavailable`, `stale_artifacts`, `generation_failed`, `timeout`, and `internal_error`; stack traces and secrets are not returned.

## Build the index from source

Index building requires a CUDA-enabled PyTorch installation. Install a build compatible with the NVIDIA driver using the [official PyTorch instructions](https://pytorch.org/get-started/locally/). For example:

```powershell
py -3.12 -m venv .venv-gpu
.\.venv-gpu\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Confirm CUDA before indexing:

```powershell
python -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No CUDA device')"
```

Prepare chunks and build the index:

```powershell
python prepare_chunks.py myscheme_data/schemes.jsonl --out data --exclude-faq-from-index
python index.py --chunks data/chunks.json --out data/index
```

`index.py` is GPU-only. Keeping `--exclude-faq-from-index` reproduces the active index, where FAQs remain available as evaluation questions.

Build and validate the optional lexical sidecar:

```powershell
python build_lexical_index.py --chunks data/index/chunks.json --out data/index/lexical.sqlite3
python build_lexical_index.py --chunks data/index/chunks.json --out data/index/lexical.sqlite3 --check
```

If aliases or reviewed tags must be regenerated from `data/schemes_clean.json`, the existing local scratch utilities are:

```powershell
python scratch/build_aliases.py
python scratch/seed_tags.py
```

`seed_tags.py` marks tags `reviewed: false`. Unreviewed tags are not used as routing facts.

## Configuration and rollback

Model settings, retrieval mode, candidate limits, reranker, threshold, context sizes, answer detail modes, and index paths live in `config.yaml`. Keep `GROQ_API_KEY` and other secrets in `.env`; do not commit `.env`, raw scheme data, or index artifacts.

### Retrieval modes

- `retrieval.mode: "dense"` is the default and rollback path.
- `retrieval.mode: "hybrid"` enables scoped FTS5 lexical retrieval with equal-weight RRF. It requires the lexical sidecar.
- `retrieval.reranker.enabled: true` uses `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` on CPU for named-scheme questions only. Broad-group, comparison, ambiguous, and unanswerable questions stay on the dense path.
- Dense cosine remains the evidence gate. BM25, RRF, and reranker scores are stored separately and are never compared directly with the `0.35` cosine threshold.

To roll back, set `retrieval.reranker.enabled: false`; set `retrieval.mode: "dense"` as well if you also want to disable hybrid retrieval.

### Broad discovery

- `retrieval.discovery.enabled: true` returns up to 10 distinct schemes.
- `candidate_passages`, `max_schemes`, `passages_per_scheme`, `min_schemes`, and `max_context_chars` control discovery selection and context.
- `answer.discovery.use_llm: false` uses the fast deterministic list. Setting it to `true` enables slower generated summaries and citation validation.
- Set `retrieval.discovery.enabled: false` to return to the previous broad retrieval path.

### Answer detail

`config.yaml` and the API retain `brief` and `detailed` behavior. The React UI intentionally exposes no detail selector and always requests `detailed`; old saved browser preferences are normalized to `detailed`.

## Evaluation

Validate a versioned evaluation set without loading the embedding model or LLM:

```powershell
python evaluate.py --eval-set data/eval_accuracy_draft.jsonl --retrieval-only --dry-run
```

Run retrieval-only evaluation in one mode:

```powershell
python evaluate.py --eval-set data/eval_accuracy_draft.jsonl --retrieval-only --split development --mode dense --run-dir data/eval_results/my-dense-run
python evaluate.py --eval-set data/eval_accuracy_draft.jsonl --retrieval-only --split development --mode lexical --run-dir data/eval_results/my-lexical-run
python evaluate.py --eval-set data/eval_accuracy_draft.jsonl --retrieval-only --split development --mode hybrid --run-dir data/eval_results/my-hybrid-run
```

The draft evaluation files are human-unreviewed and must not be used for final accuracy claims. After review, save approved records as `data/eval_accuracy.jsonl` and approved tags as `data/scheme_tags.json` with `reviewed: true` only for verified entries.

Full answer evaluation calls the configured default LLM:

```powershell
python evaluate.py --eval-set data/eval_accuracy.jsonl --split development
```

## Tests and verification

Run the backend suite:

```powershell
python -m pytest -q --ignore=scratch
```

Run frontend checks:

```powershell
cd frontend
npm run lint
npm run typecheck
npm test -- --run
npm run build
```

Run browser tests (Chromium must be installed once):

```powershell
npx playwright install chromium
$env:PYTHON = "C:\Python313\python.exe"  # if `python` is not the project environment
npm run test:e2e
```

The Playwright suite serves the production build on port 8001 and includes real local direct, English/Hindi discovery, and abstention flows, plus mocked request-lifecycle scenarios and desktop/tablet/mobile layouts.

Latest recorded verification: **264 backend tests and 2 subtests passed**, **19 frontend unit tests passed**, and **15 Playwright tests passed**. Lint, typecheck, and production build passed. Live checks also covered five English/Hindi questions with detailed requests and valid citation data.

Automated axe and keyboard checks cover selected flows only; they are not a complete WCAG audit. Sample questions and tests do not establish comprehensive accuracy across all schemes.
