# Government Schemes RAG Assistant — Final Evaluation Dossier

**Prepared:** 20 November 2026

**Purpose:** Consolidated technical submission draft for the upcoming project evaluation.
**Evidence status:** Facts below are based on repository files, the recorded test report, current index metadata, a five-case routing regression run, and user-reported live local runs. Items marked *remaining* still need fresh demonstration or stakeholder confirmation.

## 1. Project summary

The Government Schemes RAG Assistant answers questions in English or Hindi using collected myScheme scheme passages. It retrieves relevant passages, sends only that context to a language model, cites the used passages, and abstains when the evidence is insufficient. The prototype is a local Streamlit application with Ollama as the private default provider and an optional Groq cloud provider.

## 2. Finalized system requirements

### Functional requirements

1. Accept scheme questions in English or Hindi.
2. Search section-level chunks derived from myScheme records.
3. Support exact-scheme questions, scheme comparisons, broad group questions, and general/ambiguous questions.
4. Generate brief or detailed answers. Brief remains the default; detailed mode may expand sections for the selected scheme.
5. Cite only passages included in the answer context, showing scheme, section, URL, and retrieved date.
6. Abstain when retrieval is below the configured threshold or the model reports that evidence is not found.
7. Keep local Ollama as the default; offer Groq only when configured and make the cloud data transfer visible in the UI.

### Non-functional and operational requirements

- Windows development uses two environments: `.venv-gpu` with Python 3.12 for GPU index construction, and `C:\Python313\python.exe` with Python 3.13 for the Streamlit application.
- Query-time embedding and retrieval are configured for CPU use; index construction is GPU-only and resumable.
- Store model and retrieval settings in `config.yaml`.
- Keep API keys in environment variables / `.env`, never in source control.
- Use citations and retrieved text as the evidence boundary; do not make eligibility decisions for users.
- Do not commit raw source dumps or secrets.

## 3. System architecture

```mermaid
flowchart TD
    SRC[myScheme source records] --> PREP[prepare_chunks.py\nclean and split sections]
    PREP --> CH[Chunk JSON with scheme metadata]
    CH --> IDX[index.py\nBGE-M3 embeddings + FAISS]
    IDX --> STORE[(FAISS index + chunk metadata)]
    Q[User question] --> UI[Streamlit app.py]
    UI --> RES[resolve.py\nquestion scope / scheme aliases]
    RES --> RET[retrieve.py\nBGE-M3 query embedding + FAISS search]
    STORE --> RET
    RET --> SCORE{Score >= configured threshold?}
    SCORE -- No --> ABST[Not found / abstain]
    SCORE -- Yes --> ANS[answer.py\ncontext, detail mode, citation validation]
    ANS --> LLM{llm.py provider}
    LLM --> LOC[Ollama local Qwen3]
    LLM -. optional cloud .-> GROQ[Groq GPT-OSS]
    LOC --> ANS
    GROQ --> ANS
    ANS --> OUT[Answer + cited sources]
    ABST --> UI
    OUT --> UI
```

**Current routing detail:** the resolver runs before retrieval, but the scheme filter is applied after a global candidate search (currently up to 32 chunks). This reduces cross-scheme context when matching chunks survive candidate selection; it can also omit the intended scheme. Cross-scheme risk is reduced, not yet re-measured end to end.

### Use-case diagram

```mermaid
flowchart LR
    U[User] --> UC1((Ask in English or Hindi))
    U --> UC2((Choose brief or detailed))
    U --> UC3((View answer and cited sources))
    U --> UC4((Ask about a named scheme or compare schemes))
    U --> UC5((Ask for schemes by group/topic))
    UC3 --> UC6((Review official source link))
    A[Administrator / developer] --> UC7((Prepare source chunks))
    A --> UC8((Build or resume GPU index))
    A --> UC9((Run retrieval / answer evaluation))
    UC1 -. includes .-> UC10((Resolve question scope))
    UC10 -. includes .-> UC11((Retrieve relevant passages))
    UC11 -. includes .-> UC12((Check evidence threshold))
    UC12 -. sufficient .-> UC13((Generate grounded answer))
    UC12 -. insufficient .-> UC14((Abstain))
```

### Data-flow diagram (level 1)

```mermaid
flowchart LR
    D1[(myScheme SQLite / JSONL)] --> P1[1. Parse, clean, chunk]
    P1 --> D2[(chunks.json + evaluation candidates)]
    D2 --> P2[2. GPU embed and index]
    P2 --> D3[(FAISS index + index metadata)]
    U[Question] --> P3[3. Resolve scheme / group]
    P3 --> P4[4. Embed query and retrieve]
    D3 --> P4
    P4 --> P5[5. Threshold and filter context]
    P5 -->|insufficient| U2[Not found]
    P5 -->|sufficient| P6[6. Local or optional cloud LLM]
    P6 --> P7[7. Validate citations and format]
    P7 --> U3[Answer with sources]
```

## 4. Data design

### Source database

`myscheme_data/myscheme.sqlite3` contains one `schemes` table. Its primary key is `slug`; stored fields include title, URL, listing metadata JSON, status, record version, detailed record JSON, collection error, and update timestamp. The current database contains **5,029 scheme rows**.

### Retrieval data

`prepare_chunks.py` creates section-level chunk records. Each chunk carries a stable ID, text, scheme name and slug, section, source URL, references, level/state, categories, and retrieved date. `data/index/chunks.json` aligns with the FAISS row order. The current index metadata reports **30,928 chunks**, BAAI/bge-m3, 512-token maximum sequence length, 8 shards, FP16 model execution, and a CUDA build time of **404.78 seconds** (about 6 minutes 45 seconds). The RTX 3050 4 GB benchmark reported **84.67 chunks per second**; its sample size was not preserved.

### Tags and aliases

- `data/scheme_aliases.json` maps recognized names and aliases to scheme slugs.
- `data/scheme_tags.json` stores beneficiary, eligibility-group, policy-area, and coverage tags by scheme slug.
- The current tag file has 4,995 entries; **0 are marked reviewed**, so group-tag routing should not be presented as validated or complete.

## 5. Module / component design

| Component | Responsibility |
|---|---|
| `prepare_chunks.py` | Normalize collected records and produce section-level chunk JSON and evaluation questions. |
| `index.py` | CUDA-only BGE-M3 embedding, resumable shard writes, FAISS build, metadata/fingerprint checks. |
| `resolve.py` | Map aliases to named schemes, comparisons, and recognized beneficiary/topic tags. |
| `retrieve.py` | Embed the query, search FAISS, apply score threshold and optional slug filter. |
| `answer.py` | Route, expand detailed context, build the prompt, validate citations, format abstentions and sources. |
| `llm.py` | Provider interface for Ollama and Groq; controls generation options and reasoning visibility. |
| `app.py` | Streamlit interface with provider, language, and brief/detailed controls. |
| `evaluate.py` | Calculate Recall@k, MRR, abstention, score and latency summaries. |
| SQLite database | Store collected scheme listing and detailed record data. |

## 6. Technology implementation

- **Language/runtime:** Python 3.13 on Windows.
- **UI:** Streamlit.
- **Embeddings:** Sentence Transformers with `BAAI/bge-m3`.
- **Vector search:** FAISS `IndexFlatIP`; normalized vectors make inner product equivalent to cosine similarity.
- **Index build:** PyTorch CUDA, FP16 model execution, 8 resumable shards.
- **Local generation:** Ollama, configured for `qwen3:4b-instruct-2507-q4_K_M`; CPU-oriented runtime settings.
- **Optional cloud generation:** Groq `openai/gpt-oss-20b`, low reasoning effort; Groq-specific fields are sent through the OpenAI client request body (`extra_body`). No live Groq call has verified account access.
- **Configuration:** YAML; local/cloud keys supplied through environment.

## 7. Working MVP / proof of concept

The Streamlit application is implemented. A fresh local launch returned HTTP 200 at `http://localhost:8504`; the smoke-test server was stopped afterward. This verifies the endpoint responds, not visual rendering or every application path.

User-reported live local runs produced a correct PM-KISAN answer and abstained for Ayushman Bharat and Sukanya Samriddhi. These were manual observations, not a labeled evaluation. Answers took about 42 seconds each and CPU usage reached 100%. An Ollama out-of-memory error was observed while Streamlit used about 2 GB. This is an operational memory issue to investigate; repeated memory profiling has not been done.

The app runs under `C:\Python313\python.exe` (Python 3.13). The index was built separately in `.venv-gpu` (Python 3.12).

## 8. Test cases and initial validation

### Routing/citation regression cases

| Case | Expected behavior | Latest result |
|---|---|---|
| PM-KISAN English question | Resolve to `pm-kisan` | Pass |
| PM-KISAN Hindi name | Resolve to `pm-kisan` | Pass |
| Compare PM-KISAN and Namo Shetkari | Resolve both slugs | Pass |
| Broad farmers query | Match group tags and ignore unreviewed tags | Pass in fixture |
| Foreign-only citation for named scheme | Abstain and show no foreign source | Pass |

The mocked routing/citation suite reported **5 passed**. It validates those specific code paths, not full retrieval quality or live-model accuracy.

### Recorded answer-evaluation sample

`test_results.md` contains ten recorded questions: five answerable and five marked unanswerable.

- All 5 answerable examples were marked PASS.
- 2 of 5 unanswerable examples correctly abstained.
- 3 of 5 unanswerable examples were marked CHECK because an answer was produced.
- Thus, 7 of 10 expected outcomes passed in this small recorded sample; this is not a representative accuracy score.
- The older sample reports about 25–50 seconds per answer. Separately, later manual local runs took about 42 seconds each with CPU at 100%; do not treat these runs as a controlled latency benchmark.

The later user-reported PM-KISAN, Ayushman Bharat, and Sukanya Samriddhi runs are separate from this ten-question report and have not been scored as a test set. `evaluate.py` supports Recall@5 and MRR, but no full evaluation report against human-verified passage labels is recorded. The 0.35 retrieval threshold is a heuristic, not a calibrated probability.

## 9. User / stakeholder feedback

Manual feedback and runs identified several issues and observations:

1. An earlier detailed PM-KISAN answer included Namo Shetkari facts and cited that other scheme. Later routing and citation safeguards were added; cross-scheme risk is reduced but has not been re-measured end to end.
2. A query about "special needs children" showed only one scheme. Inspection found that the phrase resolves as the alias `special needs` for one specific CWSN scheme; the tag file has no reviewed records.
3. Short two-line responses led to adding a brief/detailed selector. Brief remains the default.
4. In later user-reported manual runs, PM-KISAN received a correct answer, while Ayushman Bharat and Sukanya Samriddhi abstained. This is useful initial evidence, not formal stakeholder feedback or a representative accuracy test.
5. Local answers took about 42 seconds each at 100% CPU. Ollama also returned an out-of-memory error while the Streamlit process used about 2 GB, indicating limited memory headroom in that setup.

These are formative observations rather than a formal stakeholder survey.

## 10. Risks and mitigations

| Risk | Current status / mitigation |
|---|---|
| Cross-scheme contamination | Resolver, post-search scheme filtering, and citation checks reduce risk. Filtering still follows a global top-32 search, so the named scheme can be missing; end-to-end leakage has not been re-measured. |
| Resolver alias collision | Confirmed: generic "special needs" resolves to the CWSN scheme alias. Add broad phrase precedence and regression coverage. |
| Unreviewed/inaccurate tags | All 4,995 current tag records are unreviewed. Do not treat tag routing as complete until reviewed. |
| False answers for absent schemes | Existing 10-case report has 3 false accepts among 5 unanswerable questions. Improve evidence gating and evaluate again. |
| Threshold miscalibration | 0.35 is a heuristic; tune only with a labeled validation set. |
| Local model reliability | Ollama was unavailable at the 19 November API check; later manual answers succeeded, but an OOM error was observed with Streamlit using about 2 GB and answers took about 42 seconds at 100% CPU. Verify stable operation before demo. |
| Cloud privacy/access | Groq sends prompt/context off-device; keep opt-in and disclose it. Live model access remains unverified. |
| Evaluation bias | Current evaluation sample is small and contains scheme overlap; expand and label before claiming general accuracy. |

## 11. Performance and accuracy results

- **GPU benchmark:** 84.67 chunks per second on an RTX 3050 with 4 GB VRAM. The benchmark sample size was not preserved.
- **Index construction:** 30,928 chunks; CUDA, FP16; 8 shards; recorded build time 404.78 seconds (about 6 minutes 45 seconds). The index was built with Python 3.12 in `.venv-gpu`.
- **Live local generation:** about 42 seconds per answer, with CPU usage reaching 100%, in user-reported manual runs.
- **Memory issue:** Ollama returned an out-of-memory error while the Streamlit process used about 2 GB; memory headroom needs investigation.
- **Retrieval:** configured `top_k=8`; FAISS score cutoff 0.35, a heuristic rather than a calibrated probability.
- **Small recorded answer sample:** 7/10 expected outcomes; 3 false accepts among five intentionally unanswerable questions.
- **Mocked regression suite:** 5/5 cases pass for the covered routing/citation fixtures.
- **Full-scale retrieval accuracy:** not yet reported. Recall@5/MRR should be run on a manually validated, representative passage-level set before claiming final accuracy.

## 12. Screenshots / demo evidence

Evidence currently available: the updated Streamlit server returned HTTP 200 locally at `http://localhost:8504`; current UI/answer files compile. This is an endpoint smoke check, not a visual or model-generation test. No screenshot was captured in this dossier. For the presentation, capture:

1. Main UI showing language, provider, and Brief/Detailed selector.
2. A detailed named-scheme answer with its citations expanded.
3. A question with missing evidence showing the abstention behavior.

Demo startup from the project folder (PowerShell, using the system Python that has Streamlit):

```powershell
$env:STREAMLIT_CONFIG_DIR = "$env:TEMP\rag-assistant-streamlit"
New-Item -ItemType Directory -Force -Path $env:STREAMLIT_CONFIG_DIR
C:\Python313\python.exe -m streamlit run app.py
```

For a local-model demo, start Ollama separately and verify the configured model with `ollama list`. If using Groq, provide `GROQ_API_KEY` in the environment and identify the demo as cloud mode.

## 13. Work completed and remaining

### Completed

- Implemented preprocessing, GPU-only sharded indexing, FAISS retrieval, provider abstraction, Streamlit UI, answer formatting, alias resolver, tag file generation, and an evaluation script.
- Built the current 30,928-chunk index and stored index metadata.
- Added Brief/Detailed UI selection and strict rejection of invalid/out-of-scope citations.
- Fixed Groq parameter transport through the OpenAI SDK request body.
- Passed the current five-case routing/citation regression suite and syntax/whitespace checks on recently changed UI, answer, and provider code.

### Remaining before final evaluation

1. Capture the three UI screenshots and verify the current page after latest UI changes.
2. Investigate Ollama memory pressure and repeat live local runs without an out-of-memory failure; alternatively verify Groq access without exposing the key.
3. Fix generic phrase/alias collision for "special needs children"; add a broad-query regression test.
4. Review/curate tags before using them for beneficiary-group routing.
5. Improve filtered search so the named scheme restriction is applied during candidate selection, not only after a global top-32 search.
6. Re-run the 10-case evaluation after the citation/routing changes; investigate the three false accepts.
7. Run retrieval-only evaluation and record Recall@5/MRR against human-verified target slugs.
8. Collect brief stakeholder feedback and add it as a dated note.

## 14. Evaluation statement

The project has a local-first RAG prototype, a GPU-built FAISS index of 30,928 chunks, a Streamlit interface, source citations, five passing mocked routing/citation cases, and user-reported live local runs. The GPU benchmark reported 84.67 chunks per second and the full current index build took 404.78 seconds. Manual runs included a correct PM-KISAN answer and abstentions for Ayushman Bharat and Sukanya Samriddhi, alongside slow CPU-bound generation and an Ollama out-of-memory event. The older recorded answer sample still contains false accepts, and cross-scheme risk is reduced but not yet re-measured end to end. Remaining work includes group-query routing, reviewed tags, candidate-time scheme filtering, memory reliability, and full-scale retrieval and answer evaluation. No claim of production readiness or comprehensive scheme coverage is made.
