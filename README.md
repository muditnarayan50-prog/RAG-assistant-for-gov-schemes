# Government Schemes RAG Assistant

## Goal

This project answers questions in English or Hindi about Indian government schemes. Idt retrieves official scheme text, uses that text to generate an answer, and cites the passages use. If the retrieved evidence is too weak or does not contain the answer, the assistant abstains instead of guessing.

## How it works

```mermaid
flowchart TD
    A[myScheme source data] --> B[prepare_chunks.py<br/>clean and split scheme text]
    B --> C[index.py<br/>embed chunks and build FAISS index]
    D[User question] --> E[retrieve.py<br/>embed question and find top passages]
    C --> E
    E --> F{Best score meets threshold?}
    F -- No --> G[Return not found]
    F -- Yes --> H[answer.py<br/>build cited context]
    H --> I[llm.py<br/>local Ollama or optional Groq]
    I --> J[Answer with cited sources]
    K[app.py<br/>Streamlit interface] --> D
```

## Project pipeline

1. **Prepare data:** `prepare_chunks.py` cleans the myScheme JSONL source and creates section-level chunks in `data/chunks.json`.
2. **Build the search index:** `index.py` embeds chunks with `BAAI/bge-m3` and stores a FAISS index plus its matching chunk metadata. Index building is GPU-only; it writes resumable shards.
3. **Retrieve evidence:** `retrieve.py` embeds a question and finds the most relevant indexed passages.
4. **Check confidence and answer:** `answer.py` checks the retrieval score against the threshold in `config.yaml`, then builds a context and formats citations. Brief answers are the default; detailed mode expands sections for the strongest matching schemes when requested through `generate(detail="detailed")`.
5. **Generate locally or in the cloud:** `llm.py` uses Ollama by default. Groq is optional; cloud mode sends the question and retrieved context to Groq.
6. **Use and evaluate:** `app.py` provides the Streamlit chat UI. `evaluate.py` measures retrieval and answer behavior on the evaluation candidates.

## Quick start (no GPU needed)

The prebuilt search index is not in this repo because of its size. Download it first:

1. Download `gov-schemes-data.zip` from [Google Drive](https://drive.google.com/file/d/1rWJnjgJ32cNJHfxtQvvd722taMiqZz9r/view?usp=sharing).
2. Unzip it inside the project folder so you end up with `data/index/faiss.index`, `data/index/chunks.json`, and `data/index/build_info.json`.
3. Make sure `data/scheme_aliases.json` and `data/scheme_tags.json` are present. The resolver now fails clearly instead of silently disabling scheme routing when they are missing. If you have `data/schemes_clean.json`, regenerate them with:

```powershell
python scratch/build_aliases.py
python scratch/seed_tags.py
```

`seed_tags.py` marks every tag `reviewed: false`; reviewed tags improve broad-discovery seed coverage, but unreviewed tags are never used as routing facts. Broad discovery can still fill the remaining slots from global retrieval.

Then:

```bash
pip install -r requirements.txt
ollama pull qwen3:4b-instruct-2507-q4_K_M
streamlit run app.py
```

The first run also downloads the `BAAI/bge-m3` embedding model (about 2 GB). Rebuilding the index from scratch (see below) needs a CUDA GPU, and the raw myScheme data is not in this repo.

## React app and local API

With the Python requirements, search index, local Ollama model, and Node.js/npm available, build and serve the React app from the project root:

```powershell
python start_frontend.py
```

Open `http://127.0.0.1:8000`. FastAPI serves both the built SPA and `/api/*`. If `frontend/dist` is missing, the launcher builds it; after frontend changes, use `python start_frontend.py --build`. `npm ci` runs only when frontend dependencies are missing. Stop any existing process on port 8000 before launching another.

For development with Vite hot reload, start the API separately:

```powershell
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Then, in another terminal:

```powershell
cd frontend
npm ci
npm run dev
```

Open `http://127.0.0.1:5173`; Vite proxies `/api` to port 8000. Local Ollama remains the default. Groq is disabled unless `GROQ_API_KEY` is configured and must be explicitly selected; the UI warns that cloud mode sends the question and retrieved passages to Groq.

If the React app or API is unavailable, the unchanged Streamlit fallback is:

```powershell
streamlit run app.py
```

See [frontend/README.md](frontend/README.md) for frontend development and browser-test details.

## Run locally

Install dependencies in a Python environment:

```powershell
python -m pip install -r requirements.txt
```

Index building also requires a CUDA-enabled PyTorch install compatible with the machine's NVIDIA driver; `requirements.txt` does not install PyTorch.

### Set up GPU indexing on Windows

Create an isolated environment, then install PyTorch with CUDA support. Select **Windows**, **Pip**, **Python**, and a CUDA version supported by your NVIDIA driver on the [official PyTorch install page](https://pytorch.org/get-started/locally/) and use the generated install command. For example, for CUDA 12.8:

```powershell
py -3.12 -m venv .venv-gpu
.\.venv-gpu\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Confirm PyTorch can see the GPU before indexing:

```powershell
python -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No CUDA device')"
```

`index.py` is GPU-only and exits if CUDA is unavailable. The PyTorch selector is authoritative if the available CUDA wheel options change. See the [PyTorch installation guidance](https://docs.pytorch.org/get-started/) for selecting a CUDA-capable build.

Make sure Ollama is installed and the configured local model is available:

```powershell
ollama pull qwen3:4b-instruct-2507-q4_K_M
```

Prepare the chunks if needed, then build the FAISS index on a CUDA-enabled GPU. The active index excludes FAQs so they remain available as evaluation questions; keep `--exclude-faq-from-index` when reproducing it:

```powershell
python prepare_chunks.py myscheme_data/schemes.jsonl --out data --exclude-faq-from-index
python index.py --chunks data/chunks.json --out data/index
```

Build and validate the optional lexical sidecar after indexing:

```powershell
python build_lexical_index.py --chunks data/index/chunks.json --out data/index/lexical.sqlite3
python build_lexical_index.py --chunks data/index/chunks.json --out data/index/lexical.sqlite3 --check
```

Start the app:

```powershell
streamlit run app.py
```

Local Ollama is the default. To enable Groq, set `GROQ_API_KEY` in `.env`, then select cloud mode in the app. Cloud mode sends the question and retrieved passages to Groq.

## Configuration and data

Model settings, retrieval mode, candidate limits, reranker, threshold, context size, answer detail modes, and index paths are in `config.yaml`. Keep API keys in environment variables; do not commit `.env` or raw scheme data. The active index has 30,928 chunks and a matching `build_info.json`; runtime loading validates row count, model name, and fingerprint.

## Retrieval modes and rollback

- `retrieval.mode: "dense"` is the default and rollback path.
- `retrieval.mode: "hybrid"` enables scoped FTS5 lexical retrieval plus equal-weight RRF. It requires the lexical sidecar and its fingerprint check.
- `retrieval.reranker.enabled: true` enables the selected `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` reranker on CPU for **named-scheme questions only**. Broad-group, comparison, ambiguous, and unanswerable questions stay on the dense path. The first use downloads the model from Hugging Face; cache it before using `HF_HUB_OFFLINE=1`.
- Dense cosine remains the evidence gate. BM25, RRF, and reranker scores are stored separately and are never compared directly with the 0.35 cosine threshold.

To roll back, set `retrieval.reranker.enabled: false`; set `retrieval.mode: "dense"` as well if you also want to disable hybrid retrieval.

## Broad scheme discovery

- `retrieval.discovery.enabled: true` returns up to **10 distinct schemes** for broad-group questions.
- Reviewed tags act as seeds, and global retrieval fills the remaining slots. This avoids limiting discovery to the small reviewed tag set while preserving known examples.
- `answer.discovery.use_llm: false` uses a fast deterministic list with scheme name, state/level, section, and citations. Set it to `true` only if you want slower LLM-written summaries; the deterministic path is the default because it is faster and guarantees citation boundaries.
- `retrieval.discovery.max_schemes`, `passages_per_scheme`, and `candidate_passages` control the discovery list. `answer.discovery.max_words` and `num_predict` apply only to the optional LLM path.

To disable broad discovery and return to the previous broad retrieval path, set `retrieval.discovery.enabled: false`.

## Evaluation

Validate a versioned evaluation set without loading the embedding model or an LLM:

```powershell
python evaluate.py --eval-set data/eval_accuracy_draft.jsonl --retrieval-only --dry-run
```

Run retrieval-only evaluation in one mode, saving raw results:

```powershell
python evaluate.py --eval-set data/eval_accuracy_draft.jsonl --retrieval-only --split development --mode dense --run-dir data/eval_results/my-dense-run
python evaluate.py --eval-set data/eval_accuracy_draft.jsonl --retrieval-only --split development --mode lexical --run-dir data/eval_results/my-lexical-run
python evaluate.py --eval-set data/eval_accuracy_draft.jsonl --retrieval-only --split development --mode hybrid --run-dir data/eval_results/my-hybrid-run
```

The files `data/eval_accuracy_draft.jsonl` and `data/scheme_tags_review_draft.json` are **draft, human-unreviewed** artifacts. Do not use them for final accuracy claims. After review, save approved records as `data/eval_accuracy.jsonl` and approved tags as `data/scheme_tags.json` with `reviewed: true` only for verified entries.

Full answer evaluation calls the configured default LLM:

```powershell
python evaluate.py --eval-set data/eval_accuracy.jsonl --split development
```

## Tests

Run the backend tests without the experimental scratch directory:

```powershell
python -m pytest -q --ignore=scratch
```

Run frontend lint, type checking, unit tests, and a production build:

```powershell
cd frontend
npm run lint
npm run typecheck
npm test -- --run
npm run build
```

For browser QA, install Chromium once and run the Playwright suite. It uses port 8001 by default; set `PYTHON` if your backend environment uses another Python executable.

```powershell
npx playwright install chromium
npm run test:e2e
```

Browser checks include four real local answer flows, mocked request-lifecycle and long-content scenarios, four viewport sizes, and selected axe/keyboard checks. The accessibility checks are not a complete WCAG audit. No automated test submits a Groq request.

## Evaluation

```powershell
python evaluate.py --eval-set data/eval_accuracy.jsonl --split development
```
