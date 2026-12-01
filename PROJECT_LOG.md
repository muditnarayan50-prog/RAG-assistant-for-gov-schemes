# Local Multilingual RAG Assistant for Government Schemes — Project Log

## Overview

This project is a local-first RAG prototype for answering English and Hindi questions about Indian government schemes from collected myScheme passages. It includes chunk preparation, a GPU-built FAISS index, retrieval, answer generation, citations, abstention, and a Streamlit interface. The prototype has been exercised with manual runs and mocked regression cases, but full-scale retrieval accuracy, broad beneficiary-group routing, and reliable low-memory operation still need validation.

## Files Created

| File                | Purpose                                                               |
| ------------------- | --------------------------------------------------------------------- |
| `prepare_chunks.py` | Clean JSONL → section-level chunks (already existed)                  |
| `config.yaml`       | All configuration (no hardcoded values in code)                       |
| `index.py`          | Embed chunks with BAAI/bge-m3 → FAISS index                           |
| `retrieve.py`       | Query embedding + FAISS search → top-k chunks                         |
| `llm.py`            | Provider abstraction: Ollama (local) + Groq (cloud)                   |
| `answer.py`         | Pipeline: retrieve → threshold → prompt → generate → format citations |
| `app.py`            | Streamlit UI with provider toggle + cloud warning                     |
| `evaluate.py`       | Recall@5, MRR, abstention rate, latency                               |
| `requirements.txt`  | Python dependencies                                                   |
| `PROJECT_LOG.md`    | This file                                                             |
| `ERROR_LOG.txt`     | Error tracking                                                        |

---

## Pipeline Flow

```text
User question
      |
      v
Streamlit UI -> scheme resolver -> FAISS candidate retrieval
                                      |
                                      v
                         score threshold and optional scheme filter
                                      |
                         +------------+------------+
                         |                         |
                    insufficient                 sufficient
                         |                         |
                    abstain                 context -> LLM
                                                    |
                                                    v
                                         validate citations -> answer
```

For a named scheme, the current filter is applied after candidate retrieval. FAISS first searches a global candidate set; a selected scheme can therefore be missing from that set even when the question names it.

## Embedding and Index Build

The embedding model is `BAAI/bge-m3`. `index.py` is GPU-only: it exits before loading the model or reading input files when CUDA is unavailable. It uses `model.max_seq_length`, defaults to FP16, and writes normalized embeddings as float32 for FAISS.

| Setting | Current value / behavior |
|---|---|
| Device | CUDA only; no CPU fallback |
| GPU | NVIDIA RTX 3050 with 4 GB VRAM |
| Maximum sequence length | 512 tokens |
| Default batch size | 16; on CUDA OOM it halves and stays lower for later shards |
| Shards | 8 contiguous ranges, saved atomically and resumable |
| Benchmark mode | Embeds the first N chunks and reports throughput and projected full-file time; does not write an index |

The run record reports **84.67 chunks/second** for the GPU benchmark. Its sample size was not preserved in the available log. The full current `data/chunks.json` input, **30,928 chunks**, was then indexed in **404.78 seconds** (about 6 minutes 45 seconds). The stored build metadata records CUDA, FP16, 8 shards, and a 512-token limit. These are measured results for this input and machine, not a general speed guarantee.

The `.venv-gpu` environment uses Python 3.12 for index construction. The Streamlit application is run with `C:\Python313\python.exe` (Python 3.13); these are separate environments.

Shard metadata and embeddings are saved under `data/index/shards/`. Each completed shard is written to a temporary file and renamed into place, so a later run can skip completed shards. A fingerprint in `meta.json` prevents resuming with different input or model settings. The final build writes `faiss.index`, `chunks.json`, and `build_info.json`.



## Configuration (`config.yaml`)

All tunable params in one place:

- Embedding model, device, batch size
- FAISS index type (flat/ivf/hnsw)
- Retrieval: top_k, score_threshold, max_context_chars
- LLM: local Ollama model, temperature, `num_predict`, `num_ctx`, `num_gpu`, `num_thread`, `think`; Groq model, temperature, `max_tokens`
- UI: languages, citation display
- Evaluation: recall@k, MRR

---

## Running the Pipeline

### 1. Build or resume the GPU index

Run this from the project folder in PowerShell with the Python 3.12 `.venv-gpu` environment available:

```powershell
.\.venv-gpu\Scripts\python.exe index.py --chunks data/chunks.json --out data/index --shards 8 --batch-size 16 --max-seq-length 512
```

To run a benchmark only (no index output), replace the command arguments with `--benchmark N`, where `N` is the sample size you want to measure.

### 2. Run the app with the Python 3.13 environment

```powershell
C:\Python313\python.exe -m streamlit run app.py
```

For local answers, start Ollama separately and use the configured model:

```powershell
ollama pull qwen3:4b-instruct-2507-q4_K_M
```

The local model is configured in `config.yaml`. Groq is optional and requires `GROQ_API_KEY` in the environment; selecting Groq sends the prompt and retrieved context to the cloud.

### 3. Run evaluation

```powershell
C:\Python313\python.exe evaluate.py
```

The current full-scale retrieval evaluation has not yet been run and reviewed against manually verified passage-level relevance labels.

## Performance Notes

| Measurement | Observed result | Conditions / limitation |
|---|---:|---|
| GPU embedding benchmark | 84.67 chunks/second | RTX 3050 4 GB; benchmark sample size was not preserved |
| Current full index build | 30,928 chunks in 404.78 seconds | `.venv-gpu`, Python 3.12, CUDA, FP16, 8 shards |
| Live local answer generation | About 42 seconds per answer | User-reported manual run; CPU reached 100% |
| Ollama memory issue | Out-of-memory error observed | During a run where Streamlit used about 2 GB; memory headroom needs investigation |

The live answers were a manual smoke run, not a benchmark or statistically meaningful accuracy evaluation. The earlier 10-case answer report remains separate and contains false accepts in unanswerable cases.

## Abstention Logic

The system says "not found" / "नहीं मिला" when:

1. **Retrieval score < threshold** (default 0.35 cosine similarity)
2. **LLM responds with "not found"** (even if retrieval passed)

This prevents hallucination on low-confidence queries.

---

## Progress Log

Entries dated 2026-11-13 and 2026-11-14 are historical snapshots; later dated updates supersede their model and index settings. The current local model and index details are recorded above and in the later updates.

### 2026-11-13 — Completed Steps

1. ✅ **Rebuilt index** with 200 chunks (seed=42) — 2.5 min on CPU
   - Output: `data/index/{faiss.index, chunks.json, build_info.json}`

2. ✅ **Fixed `retrieve.py`** for Windows UTF-8 support
   - Loads paths from `config.yaml` (index.index_path, index.chunks_path)
   - Module-level caching of index, chunks, model
   - `sys.stdout.reconfigure(encoding="utf-8")` for Hindi/Devanagari output
   - Public `retrieve(question, k=None)` function with proper return format

3. ✅ **Verification queries** (all working):
   - English: "What is the eligibility for the post matric scholarship?" → score 0.6239
   - Hindi: "छात्रवृत्ति के लिए कौन आवेदन कर सकता है?" → score 0.6575
   - Unanswerable: "What is the price of a cricket bat in Mumbai?" → score 0.4000

4. ✅ **Installed Ollama** and pulled `qwen3:4b` (2.5 GB)
   - Updated `config.yaml` local model to `qwen3:4b`
   - Ollama server responding locally; `llm.py` now uses the native Python client instead of the `/v1` endpoint

5. ✅ **Updated `answer.py`** to use new `retrieve()` function
   - Removed dependency on `Retriever` class
   - Uses `retrieve()` directly with config path

### 2026-11-14 — Answer Pipeline Verification

1. ✅ **Tested `answer.py` with the three verification questions** using local Ollama (`qwen3:4b`)
   - English post-matric scholarship question: answer generated; best score 0.6239
   - Hindi scholarship question: answer generated; best score 0.6575
   - Unanswerable cricket-bat price question: abstained with "not found"; best score 0.4000

2. ✅ **Switched local generation to native Ollama and configured CPU settings**
   - `config.yaml`: `num_predict: 300`, `num_ctx: 4096`, `num_gpu: 0`, `num_thread: 4`, `think: false`
   - `llm.py` calls `ollama.chat`, removes `<think>...</think>` blocks, raises on empty output, and logs elapsed time when `LOG_LEVEL=debug`
   - Groq remains on the OpenAI-compatible provider with its existing configuration
   - `python -m py_compile llm.py`, mocked Ollama option/cleanup/logging checks, and Pylance diagnostics passed
   - The `ollama` Python package was installed in the current environment; `requirements.txt` was not changed

3. ✅ **Measured Hindi inference on CPU** with `LOG_LEVEL=debug` and `HF_HUB_OFFLINE=1`
   - `ollama ps` showed `qwen3:4b` using 100% CPU, 3.2 GB, and a 4096-token context
   - Ollama generation took 76.12 seconds; retrieval best score was 0.6575
   - The output hit the 300-token limit and included untagged reasoning, so the `<think>` tag filter did not remove it and the answer was truncated

4. ✅ **Handled Qwen3 reasoning and token-limit responses in `llm.py`**
   - Keeps text after the last `</think>`, removes remaining tagged blocks, then trims whitespace
   - Raises a specific error when a length-limited response is empty or starts with recognizable reasoning; also raises on any other empty cleaned response
   - Added `python llm.py --selftest` with mocked cases for closing-tag-only, paired tags, plain text, empty cleaned output, and token-exhausted reasoning
   - `python -m py_compile llm.py` and `python llm.py --selftest` passed; Groq behavior remains unchanged

### Next Steps (In Progress)

- [x] Test `answer.py` with the three verification questions
- [x] Run the app with local questions; manual results are recorded in the 2026-11-20 update
- [ ] Write `evaluate.py` with baseline and faithfulness metrics

---

## Next Steps

- [x] Fix detailed-mode cross-scheme contamination: a single scheme named explicitly in the question (for example PM-KISAN) must take priority over score-gap ambiguity; reserve multi-scheme context for questions that actually ask about multiple schemes or remain genuinely ambiguous.
- [x] Add a regression check that verifies detailed context and cited source slugs stay within the explicitly named scheme.
- [x] Build the current 30,928-chunk index.
- [ ] Run full-scale retrieval evaluation and re-test answer quality before threshold tuning.

---

## Progress Update — 2026-11-16

### Configuration and generation

- Local Ollama is configured for `qwen3:4b-instruct-2507-q4_K_M`. `think: null` makes `llm.py` omit the `think` argument for this non-thinking build; `python -m py_compile llm.py` and `python llm.py --selftest` passed during that change.
- Groq remains opt-in with `openai/gpt-oss-20b`, `reasoning_effort: low`, and `max_tokens: 2048`. No live Groq request was made during that configuration change.
- Brief and detailed answer settings are available. Brief is the default; detailed mode can expand scheme sections and request more local output tokens. Retrieval uses `top_k: 8`; brief context remains capped at 4,000 characters.
- `README.md` documents the goal, architecture, setup, and run commands.

### Indexing — corrected with completed run evidence

- `index.py` is GPU-only and supports resumable shards, a fingerprint check, FP16 by default, OOM batch-size reduction, and benchmark mode. `python -m py_compile index.py` passed during implementation.
- The GPU benchmark **did run** and reported **84.67 chunks per second** on the RTX 3050 4 GB. The benchmark sample size was not preserved in the available records.
- The full current input of **30,928 chunks** was embedded and indexed in **404.78 seconds** using CUDA, FP16, and 8 shards. The index metadata confirms the completed build.
- Index construction ran in `.venv-gpu` with Python 3.12. The application uses `C:\Python313\python.exe` with Python 3.13.

### Answer grounding and scheme routing

- `answer.py` filters the Sources list to valid cited passage numbers and distinguishes low-score abstention from a model `not found` response. Detailed mode expands sections for the top scheme and uses `focus_gap: 0.02` to identify close-scoring alternatives; `detailed.expand_top_schemes` is 1.
- A user-provided detailed PM-KISAN run previously included Namo Shetkari facts and cited that scheme. The suspected score-gap cause was not confirmed from the supplied output.
- Later resolver, scheme-filter, and citation-boundary changes were added to reduce cross-scheme contamination. The filter still runs after a global candidate search, so the intended scheme can be absent from the candidate set. Leakage risk is **reduced; not yet re-measured end to end**.

### Checks at that stage

- A YAML parser error reported while starting Streamlit was addressed by saving `config.yaml` as UTF-8 without a BOM; `yaml.safe_load` then succeeded and confirmed `top_k: 8` and `max_context_chars: 4000`.
- A Streamlit smoke check returned HTTP 200 at `http://localhost:8503`; that verified page loading only, not answer generation.

---

## Progress Update — 2026-11-19: Scheme Routing, Tag System, and Accuracy Safeguards

### Problem addressed

A detailed PM-KISAN response included Namo Shetkari facts and cited that other scheme. This prompted scheme resolution, filtering, and citation-boundary safeguards. The exact root cause was not confirmed from that output, and the changes do not establish zero end-to-end leakage.

### Implemented work

1. **Scheme resolver (`resolve.py`)** maps questions to named-scheme, comparison, broad-group, or ambiguous scopes. It handles English names, acronyms, and Hindi/Devanagari aliases.
2. **Aliases (`data/scheme_aliases.json`)** were generated from 4,995 scheme records, with canonical names and aliases.
3. **Tag data (`data/scheme_tags.json`)** stores beneficiary, eligibility-group, policy-area, and coverage tags. The generated tags are unreviewed and should not be treated as validated group labels.
4. **Filtered retrieval (`retrieve.py`)** accepts a slug filter. It first searches a global candidate set (currently up to 32 chunks for the configured query size), then applies the filter in Python. This can remove unrelated schemes from returned context, but it can also omit the named scheme if its chunks did not enter the global candidate set.
5. **Answer and citation safeguards (`answer.py`)** restrict detailed expansion to the selected scheme scope and reject out-of-scope citations in covered cases.
6. **Regression checks** cover named English and Hindi questions, comparisons, broad-group fixtures, and foreign-only citation rejection. Passing fixtures show those specific cases behave as expected; they are not a full-scale retrieval or end-to-end model evaluation.

### Current assessment

The routing and citation changes **reduced cross-scheme contamination risk; not yet re-measured end to end**. Full retrieval evaluation, broader answer re-runs, and candidate-time scheme filtering remain open work.

---

## Progress Update — 2026-11-20: Evaluation, UI, Provider, and Data Review

### Accuracy routing and citation changes

- Added a Brief/Detailed selector to `app.py`; it reads `answer.default_detail` from `config.yaml` (currently `brief`) and passes the selected value to `AnswerGenerator.generate()`.
- Tightened `answer.py` citation handling: invalid passage numbers and citations outside the explicitly named scheme/comparison scope cause abstention in the covered cases.
- `python -m py_compile app.py answer.py` and `git diff --check -- app.py answer.py` passed. Five mocked routing/citation regression cases passed on 2026-11-20. They do not constitute end-to-end model evaluation.

### Groq provider correction

- In `llm.py`, Groq-only `reasoning_effort` and `include_reasoning` options are passed using the OpenAI Python client's `extra_body` field.
- `python -m py_compile llm.py` and `git diff --check -- llm.py` passed. No live Groq API call was made; account access remains unverified.

### Application startup, environments, and live local runs

- The index was built in `.venv-gpu` with Python 3.12. The Streamlit application runs with `C:\Python313\python.exe` (Python 3.13); the environments are separate.
- A fresh Streamlit server started with a temporary config directory at `http://localhost:8504` and returned HTTP 200. The smoke-test server was stopped afterward. This checks the endpoint, not visual rendering.
- At the 2026-11-19 Ollama API check, Ollama was not running. In later user-reported live local runs, the PM-KISAN answer was correct, while Ayushman Bharat and Sukanya Samriddhi questions abstained. These are manual observations, not a labeled test set.
- Those local answers took about **42 seconds each**, with CPU usage reaching **100%**. An Ollama out-of-memory error was also observed while the Streamlit process used about **2 GB**. This indicates a memory-headroom problem in that setup; detailed memory profiling has not been done.

### Database and resolver findings

- Read-only SQLite inspection found 5,029 scheme records.
- 823 listing records have a tag containing `"student"`. This is a listing-tag count, not a manually audited eligibility count.
- 383 records have a disability/special-needs-related tag. 36 also mention a child-related term in the title or tags; this broad candidate count includes indirect cases and is not a verified total for schemes specifically serving children with special needs.
- All 4,995 current `scheme_tags.json` entries have `reviewed: false` (zero reviewed), so group-tag routing is not validated for these records.
- Resolver inspection found that `"special needs"` matches the alias for slug `cwsn` (Children With Special Needs Under Goa Sarva Shiksha Abhiyan). A broad query such as `"schemes for special needs children"` can therefore be treated as a named-scheme query and return only that scheme. Broad phrase precedence and reviewed tags remain open work.

### Index and evaluation status

- `data/index/build_info.json` and shard metadata report **30,928 indexed chunks**, `BAAI/bge-m3`, maximum sequence length 512, CUDA, FP16, 8 shards, batch size 16, and build time **404.78 seconds** (about 6 minutes 45 seconds).
- The GPU benchmark reported **84.67 chunks/second** on an RTX 3050 with 4 GB VRAM. The sample size was not preserved in the available run record.
- Full-scale retrieval accuracy has not yet been measured. `evaluate.py --full --retrieval-only` can evaluate candidate questions, but its Recall@5/MRR logic checks scheme presence rather than exact passage support or answer factuality.
- The separate 10-case `test_results.md` sample records 5/5 known-answer cases as passing; 2/5 unanswerable cases abstained and 3/5 were marked CHECK because an answer was produced. The later live PM-KISAN/Ayushman/Sukanya runs are not a rerun of that test set.
- The displayed 0.35 retrieval threshold is a heuristic, not a calibrated probability or evaluation metric.

### Evaluation dossier

- `FINAL_EVALUATION_DOSSIER.md` records requirements, architecture, data and module design, implementation, test evidence, user-reported live runs, performance, risks, and remaining work.
- No screenshot was captured. HTTP 200 is the available UI smoke evidence; it is not a screenshot or visual review.

### Remaining work

- Fix resolver precedence for broad phrases such as `"special needs children"`; add regression cases for broad group queries and alias collisions.
- Review and curate scheme tags before using them for broad-group filtering.
- Improve retrieval so an explicit scheme restriction applies during candidate selection, rather than searching the global top 32 and filtering afterward.
- Run full retrieval-only evaluation with human-verified passage relevance labels; re-run the answer sample after routing changes.
- Investigate Ollama memory use and verify repeated local answers without an out-of-memory failure.
- Capture presentation screenshots and collect stakeholder feedback if available.
