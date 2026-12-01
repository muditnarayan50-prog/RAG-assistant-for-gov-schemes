# Routed Hybrid RAG and Reranking Implementation Plan

> For implementation: work through the phases in order. Keep each phase measurable and reversible before enabling it by default.

**Goal:** Improve retrieval accuracy for named-scheme, comparison, and beneficiary-group questions while reducing unrelated passages and preserving citation boundaries.

**Architecture:** Resolve the question scope first. Retrieve dense and lexical candidates only from eligible schemes, fuse their rankings, then rerank the fused candidates before building the answer context. Keep global retrieval for genuinely broad or unresolved questions, and preserve a dense-only fallback.

**Tech stack:** Python; Sentence Transformers with BGE-M3; FAISS; SQLite FTS5 for BM25-style lexical search; a multilingual cross-encoder reranker; existing Ollama/Groq generation providers.

**Project context:** `accuracy-improvement-plan.md`, `retrieve.py`, `answer.py`, `resolve.py`, `config.yaml`, `evaluate.py`.

## Current State and Key Constraint

- The index contains 30,928 chunks with normalized BGE-M3 embeddings and FAISS `IndexFlatIP`.
- `answer.py` resolves named schemes and groups before calling retrieval.
- `retrieve.py` currently searches a global candidate list (up to 32 chunks with the current settings), then removes chunks outside the requested slug set. This can omit the requested scheme before filtering.
- Retrieval is dense-only. There is no BM25 search or cross-encoder reranking.
- `accuracy-improvement-plan.md` predates the current implementation. Treat its claim that the contamination root cause was confirmed as a hypothesis; the code confirms the global-candidate-then-filter limitation, not that it is the only cause. Its earlier deferral of hybrid retrieval and reranking is superseded by this staged plan, after the baseline and scope-aware retrieval gates.
- Manual local answers take about 42 seconds, CPU has reached 100%, and Ollama has returned an out-of-memory error while Streamlit used about 2 GB. Added retrieval latency and memory must be measured.
- Index building uses `.venv-gpu` / Python 3.12; the app uses `C:\Python313\python.exe` / Python 3.13. Preserve the CPU fallback in `retrieve.py`.

## Success Criteria

Record a baseline before changes. Adopt each new stage only if the fixed evaluation set shows:

1. Better passage-level Recall@5 and MRR or nDCG@10, especially for named-scheme and exact-amount/document questions.
2. No foreign-scheme passages in named-scheme contexts; comparisons contain only the requested schemes.
3. No regression in answer citation validity or correct abstention on unanswerable questions.
4. Retrieval and reranking latency and peak memory are reported separately from LLM generation.
5. Dense-only mode remains available as a rollback path.

Do not report a percentage improvement until the same held-out questions have been run against both baseline and candidate systems.

## Evaluation Set

Create a versioned question set with one record per query:

```json
{
  "id": "q-001",
  "question": "What documents are needed for PM-KISAN?",
  "question_type": "named_scheme",
  "allowed_slugs": ["pm-kisan"],
  "relevant_chunk_ids": ["..."],
  "answerable": true
}
```

Include English and Hindi; named schemes, exact amounts, eligibility, documents, application steps, comparisons, broad groups, ambiguous queries, and unanswerable questions. Manually verify target slugs and relevant chunk IDs. Keep a held-out split for the final comparison. The existing `data/eval_candidates.json` may seed the set, but do not treat its candidate labels as human-verified without review.

Track:

- Passage retrieval: Recall@5, MRR, nDCG@10, and relevant-passage hit rate.
- Scope: foreign-scheme passage rate, allowed-scheme coverage, and requested-scheme candidate recall before filtering.
- Answers: citation validity, supported-fact rate on a manually reviewed sample, and abstention precision/recall.
- Operations: retrieval and reranker p50/p95 latency, peak RAM/VRAM, and end-to-end answer latency.

## Implementation Phases

### Phase 1: Establish a trusted baseline

**Files:** create `data/eval_accuracy.jsonl` (or a versioned equivalent); update `evaluate.py` only as needed.

- [ ] Review and label an initial set of at least 100 queries across the types above, including the known PM-KISAN/Namo Shetkari contamination case, Ayushman Bharat, and Sukanya Samriddhi.
- [ ] Record expected allowed slugs, relevant chunk IDs, and answerability for every query.
- [ ] Run the current dense-only pipeline and save raw retrieved chunk IDs, slugs, scores, citations, abstention, and timings as a baseline artifact.
- [ ] Check the evaluator against hand-calculated examples for Recall@5 and MRR so the score reflects passage relevance, not only whether the right scheme appeared.

**Gate:** Do not tune retrieval against the held-out split.

### Phase 2: Apply scope before ranking

**Files:** modify `retrieve.py`, `answer.py`, and focused retrieval tests; update `config.yaml` only if a strategy setting is needed.

- [ ] Keep the existing resolver output (`slug_filter` / allowed slug set) as the retrieval scope.
- [ ] Remove the current behavior where a global top-32 list is searched and then filtered for named schemes.
- [ ] Prototype scoped dense search strategies using the current flat index and saved shard vectors: an in-scope exact score over eligible row IDs, a supported FAISS selector, or a lazily built scope index. Measure candidate recall, latency, and memory on named, comparison, and broad-group scopes; choose the simplest strategy that returns top results from the full allowed set.
- [ ] Return a clear empty/low-score result when no allowed-scope chunk meets the threshold. Do not silently fall back to foreign schemes for a named query.
- [ ] Preserve global dense retrieval when the resolver marks a query genuinely ambiguous or when no safe scope is available.
- [ ] Add tests for requested-scheme chunks ranking below the global top 32, comparisons with two allowed slugs, empty scopes, and no cross-scheme fallback.

**Gate:** The requested scheme must be searched across its eligible chunks, not merely those that survived a global candidate cutoff. All returned chunks must satisfy the scope.

### Phase 3: Add BM25-style lexical retrieval

**Files:** create `build_lexical_index.py` and a local FTS5 sidecar under `data/index/`; modify `retrieve.py`; add evaluator cases.

- [ ] Build an SQLite FTS5 table from the exact chunk records and stable chunk IDs in `data/index/chunks.json`. Keep scheme slug and section as filterable metadata. Do not modify the source myScheme database.
- [ ] Add a rebuild command that fingerprints the chunks input and fails clearly when the lexical sidecar is stale.
- [ ] Implement lexical top-N retrieval with the same allowed-slug filter as dense retrieval. Validate whether SQLite FTS5 is available in both Python 3.12 and Python 3.13 before relying on it.
- [ ] Test exact scheme aliases, acronyms, amounts, dates, document names, English/Hindi terms, punctuation, and common spelling variants.
- [ ] Keep dense-only mode available while the lexical path is evaluated.

**Gate:** Lexical results must preserve chunk IDs and scope metadata, and rebuilding the sidecar must not require regenerating embeddings.

### Phase 4: Fuse dense and lexical rankings

**Files:** modify `retrieve.py`, `config.yaml`, and `evaluate.py`.

- [ ] Retrieve a bounded candidate list independently from dense search and FTS5, both restricted to the resolved scope when one exists.
- [ ] Combine rankings with Reciprocal Rank Fusion (RRF), deduplicating by stable chunk ID. Start with equal rank weights; add tunable weights only if held-out results justify them.
- [ ] Keep the fused candidate count configurable. Keep `top_k` as the final number of passages sent to answer generation.
- [ ] Compare dense-only, lexical-only, and dense+lexical (RRF) using the same baseline queries. Report metrics by question type, not only one aggregate score.
- [ ] Add regression checks ensuring RRF cannot reintroduce a chunk outside the allowed scope.

**Gate:** Retain hybrid mode only if it improves held-out passage metrics without worsening scheme-scope leakage or answer abstention.

### Phase 5: Add and benchmark a multilingual reranker

**Files:** create `rerank.py`; modify `retrieve.py`, `config.yaml`, and `requirements.txt` only after selecting a model.

- [ ] Compare suitable English/Hindi cross-encoder candidates on the labeled evaluation set. Record model size, license, local cache needs, CPU/VRAM use, and pair-scoring latency before selecting one.
- [ ] Rerank only the scope-filtered, fused candidate list (begin with 20-40 candidates); never use the reranker to widen the allowed scheme set.
- [ ] Keep reranking behind a config flag. Batch query-passage pairs and cap candidate count to control latency and memory.
- [ ] Benchmark CPU and RTX 3050 4 GB execution. Ensure the reranker does not cause Ollama memory or VRAM contention in the intended run mode.
- [ ] Compare hybrid+reranker with dense-only and hybrid-only on the held-out set. Record retrieval metrics and added latency separately.
- [ ] Add tests for candidate order, duplicate passages, empty input, scope preservation, and reranker failure fallback.

**Gate:** Enable reranking by default only if held-out passage relevance improves enough to justify its measured latency and memory cost. Otherwise keep it optional or omit it.

### Phase 6: Answer integration and citation validation

**Files:** modify `answer.py` only if the selected retrieval pipeline changes its result contract; update answer-level evaluation.

- [ ] Preserve stable chunk IDs, slug, section, URL, and retrieved date through fusion and reranking.
- [ ] Build answer context from the final reranked top-k only.
- [ ] Validate every cited passage number against the final context and enforce named-scheme/comparison scope before returning the answer.
- [ ] Re-run the live PM-KISAN, Ayushman Bharat, and Sukanya Samriddhi cases, plus the held-out answer set. Review factual support and abstention manually; retrieval metrics alone do not establish answer correctness.

### Phase 7: Reproducibility and rollout

**Files:** `README.md`, `PROJECT_LOG.md`, `config.yaml`, evaluator output artifacts.

- [ ] Document lexical-index build/rebuild commands, selected reranker model, offline-cache requirements, configuration flags, and rollback to dense-only mode.
- [ ] Save baseline and candidate metrics with the evaluation-set version, code/config revision, model names, device, and runtime environment.
- [ ] Keep all generated sidecars local or distribute them as explicit artifacts; do not commit secrets or raw source dumps.
- [ ] Run the complete regression and evaluation procedure in the Python 3.13 app environment; verify the index remains usable from the existing CPU fallback.
- [ ] Update the project log with measured outcomes, failed experiments, latency, and memory results. Do not state that cross-scheme leakage is eliminated unless the end-to-end evaluation supports that claim.

## Suggested Configuration Shape

Keep exact keys consistent with the final implementation; this is a proposal, not a required immediate config edit:

```yaml
retrieval:
  mode: "hybrid"          # dense | hybrid
  dense_candidates: 40
  lexical_candidates: 40
  fusion: "rrf"
  final_candidates: 30
  reranker:
    enabled: false         # enable after evaluation
    model_name: ""
    device: "cpu"          # choose after CPU/GPU benchmark
    batch_size: 8
```

The resolver's allowed slugs must be applied to dense, lexical, and reranker inputs consistently.

## File Change Summary

| File | Planned responsibility |
|---|---|
| `evaluate.py` | Passage-level labels and retrieval, scope, answer, latency, and memory metrics |
| `retrieve.py` | In-scope dense retrieval, FTS5 retrieval, RRF fusion, optional reranking handoff |
| `build_lexical_index.py` | Build/version the FTS5 sidecar from indexed chunks |
| `rerank.py` | Load and batch-score a selected local cross-encoder |
| `answer.py` | Preserve scope and final passage citations through answer generation |
| `config.yaml` | Feature flags, candidate limits, fusion, reranker settings |
| `requirements.txt` | Add only the chosen reranker dependency, if needed |
| `README.md` / `PROJECT_LOG.md` | Setup, reproducibility, measured results and limitations |

## Risks and Safeguards

- **Noisy labels:** manually verify evaluation slugs and passage IDs; keep a held-out split.
- **Scheme-filter recall loss:** compare in-scope candidate recall before and after the scope-aware search change.
- **Hindi lexical gaps:** test FTS5 tokenization and alias expansion; hybrid search must not replace dense retrieval.
- **Reranker cost:** benchmark with the actual RTX 3050 4 GB and CPU-only app environment; keep reranking optional.
- **Stale sidecar:** fingerprint lexical index input and validate it at load time.
- **False confidence:** report passage retrieval and answer correctness as separate measures; a passing citation check does not prove factual support.
