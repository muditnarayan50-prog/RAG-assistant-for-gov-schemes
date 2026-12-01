# RAG Accuracy Improvement Plan

## Government Schemes Assistant — Scheme Filtering + Tag System

> [!IMPORTANT]
> **Root cause confirmed**: The PM-KISAN/Namo Shetkari contamination is a **retrieval routing failure**, not an embedding quality issue. The `focus_gap: 0.02` check in `answer.py` flags ambiguity too aggressively, causing multi-scheme context to bleed into single-scheme questions. The fix is to resolve named schemes _before_ retrieval and filter _during_ retrieval, not after.

---

## Current Architecture (Problem Points)

```mermaid
flowchart TD
    Q[User Question] --> R["retrieve.py\nFAISS global search top-8"]
    R --> A["answer.py\nfocus_gap check AFTER retrieval"]
    A --> AMB{ambiguous?}
    AMB -->|score gap ≤ 0.02| MULTI["Multi-scheme context\nsent to LLM"]
    AMB -->|score gap > 0.02| FILTER["Filter to focus_slug only"]
    MULTI --> LLM[LLM generates answer]
    FILTER --> LLM
    LLM --> NOTE["Append warning note\nif wrong slug cited"]
```

**Problems:**

- `retrieve()` has no concept of which scheme was named in the question
- `focus_gap: 0.02` is too tight; nearly identical chunk scores from two schemes → both get included
- Warning appended _after_ LLM already incorporated wrong facts
- No pre-retrieval scheme resolution; no tags for broad queries

---

## Proposed Architecture (Fixed)

```mermaid
flowchart TD
    Q[User Question] --> SR["Step 1: Scheme Resolver\nExtract named scheme slug"]
    SR --> RT{Question type?}
    RT -->|Named scheme| FIL["retrieve with slug_filter\nOnly that scheme's chunks"]
    RT -->|Broad/group| TAG["Tag lookup\nCandidate scheme slugs"]
    RT -->|Comparison| MULTI2["retrieve from named schemes"]
    RT -->|Ambiguous| GLOB["Global retrieve\nBroad search"]
    FIL --> LLM2[LLM generates answer]
    TAG --> FIL2["retrieve with slug_set filter"]
    FIL2 --> LLM2
    MULTI2 --> LLM2
    GLOB --> LLM2
    LLM2 --> CV["Citation Validator\nBlock cross-slug citations"]
    CV --> OUT[Output to user]
```

---

## Step-by-Step Implementation Plan

### Step 1 — Baseline Measurement (Do First, No Code Changes)

Build a small test set **before** changing anything. Use `data/eval_candidates.json` as a source.

**Question types to include:**

| Type                   | Example                                           | Expected scope                 |
| ---------------------- | ------------------------------------------------- | ------------------------------ |
| Named scheme (English) | "What are PM-KISAN benefits?"                     | Only PM-KISAN chunks           |
| Named scheme (Hindi)   | "प्रधानमंत्री किसान सम्मान निधि के लाभ क्या हैं?" | Only PM-KISAN chunks           |
| Broad group            | "Schemes for farmers"                             | Multiple schemes, no mixing    |
| Comparison             | "Difference between PM-KISAN and Namo Shetkari?"  | Both schemes clearly separated |
| Unanswerable           | "Price of rice in Mumbai?"                        | Abstain                        |

**Metrics to track per question:**

- Which scheme slugs appear in top-8 retrieved chunks
- Whether correct slug is in results (Recall@5)
- Whether answer cites only the correct slug
- Whether abstention fires when it should

> [!TIP]
> Run `python retrieve.py` with these test questions and manually inspect slug distribution in top-8 results. This takes ~15 minutes and anchors all future comparisons.

---

### Step 2 — Add Tags to the Data Layer

Tags live on **schemes**, not on chunks. Chunks inherit tags via `slug`.

#### 2a. Tag Schema (new file: `data/scheme_tags.json`)

```json
{
  "pm-kisan": {
    "beneficiary": ["farmers", "agricultural-landholders"],
    "policy_area": ["agriculture", "income-support"],
    "coverage": ["central"],
    "eligibility_group": []
  },
  "namo-shetkari": {
    "beneficiary": ["farmers"],
    "policy_area": ["agriculture", "income-support"],
    "coverage": ["state", "maharashtra"],
    "eligibility_group": []
  },
  "post-matric-scholarship-sc": {
    "beneficiary": ["students"],
    "policy_area": ["education", "scholarship"],
    "coverage": ["central"],
    "eligibility_group": ["SC"]
  }
}
```

**Tag taxonomy:**

| Tag type            | Examples                                                               |
| ------------------- | ---------------------------------------------------------------------- |
| `beneficiary`       | farmers, students, women, children, senior-citizens, differently-abled |
| `eligibility_group` | SC, ST, OBC, EWS, BPL                                                  |
| `policy_area`       | agriculture, education, healthcare, housing, employment, scholarship   |
| `coverage`          | central, state + state-name                                            |

**Rules for tagging:**

- Only add a tag if the scheme text explicitly confirms it
- Tags are for _candidate selection_ only — they don't authorize cross-scheme answers
- Mark unreviewed auto-generated tags: `{ "reviewed": false }`

#### 2b. Auto-seed from Existing Data (scratch script)

The current category mapping from `chunks.json` already has:

```
Agriculture,Rural & Environment  →  policy_area: agriculture
Education & Learning             →  policy_area: education
Health & Wellness                →  policy_area: healthcare
Women and Child                  →  beneficiary: women, children
```

`schemes_clean.json` has a `beneficiaries` list per scheme (e.g. `["Farmers", "Students"]`). Use these to auto-seed `data/scheme_tags.json`, then human-review before use.

> [!WARNING]
> Do NOT use auto-generated unreviewed tags in routing. Mark them with `"reviewed": false` and skip them in routing logic until confirmed.

#### 2c. Carry Tags into Chunk Metadata

In `prepare_chunks.py` → `chunks_for()`, add a `tags` field:

```python
def chunks_for(s, faq_in_index=True, scheme_tags=None):
    tags = (scheme_tags or {}).get(s["slug"], {})
    # ... existing chunk building ...
    for n, (sec, t) in enumerate(out):
        yield {
            "id": ..., "slug": ..., "text": ...,
            "tags": tags,  # ← NEW — inherited from scheme
            ...
        }
```

> [!NOTE]
> Since FAISS doesn't support metadata filtering natively, slug/tag filtering is done in Python after retrieval. Retrieve `top_k × 4` candidates from FAISS globally, then filter by slug/tags before passing to the LLM.

---

### Step 3 — Scheme Resolver (New Module: `resolve.py`)

This is the **most important fix**. Before retrieval, determine what the question is asking about.

**Key logic:**

```python
# resolve.py — new file
class SchemeResolver:
    """Maps scheme names, aliases, and acronyms to slugs."""

    def resolve(self, question: str) -> ResolvedQuestion:
        q_lower = question.lower()

        # Comparison: "compare X and Y" / "difference between X and Y"
        if any(w in q_lower for w in ["compare", "difference between", "vs", "versus"]):
            matched_slugs = [slug for alias, slug in self.aliases.items() if alias in q_lower]
            if len(set(matched_slugs)) >= 2:
                return ResolvedQuestion(COMPARISON, candidate_slugs=set(matched_slugs))

        # Named scheme: match longest alias first to avoid partial matches
        for alias, slug in sorted(self.aliases.items(), key=lambda x: -len(x[0])):
            if alias in q_lower:
                return ResolvedQuestion(NAMED_SCHEME, slug=slug, raw_match=alias)

        return ResolvedQuestion(AMBIGUOUS)
```

#### Alias File: `data/scheme_aliases.json`

Generated by a scratch script from `data/schemes_clean.json`. Each scheme contributes:

- Full name (lowercased): `"pradhan mantri kisan samman nidhi" → "pm-kisan"`
- Short title (lowercased): `"pm-kisan" → "pm-kisan"`
- Slug itself: `"pm-kisan" → "pm-kisan"`
- Hindi name (if available)

This file needs to cover **all 4,995 schemes** in the index — the scratch script generates it automatically.

---

### Step 4 — Filtered Retrieval (Modify `retrieve.py`)

Add `slug_filter: Optional[Set[str]]` to `retrieve()`:

```python
def retrieve(
    question: str,
    k: Optional[int] = None,
    config_path: str = "config.yaml",
    slug_filter: Optional[Set[str]] = None,  # ← NEW
) -> Tuple[List[Dict[str, Any]], float]:
    # Retrieve more candidates when filtering (buffer for slug misses)
    search_k = top_k if slug_filter is None else top_k * multiplier
    scores, indices = index.search(query_embedding, min(search_k, len(chunks)))

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1: continue
        chunk = chunks[idx]

        # ← NEW: skip chunks not in the allowed set
        if slug_filter and chunk.get("slug") not in slug_filter:
            continue

        if score >= score_threshold:
            results.append({...})
            if len(results) >= top_k:
                break

    return results, best_score
```

The `multiplier` (default 4) is configurable in `config.yaml` as `retrieval.slug_filter_multiplier`.

---

### Step 5 — Wire Resolver into `answer.py`

Replace `focus_gap` ambiguity logic with explicit routing:

```python
def generate(self, question, language="English", detail="brief"):
    # 1. Resolve BEFORE retrieval
    resolved = self.resolver.resolve(question)
    slug_filter = None

    if resolved.question_type == QuestionType.NAMED_SCHEME:
        slug_filter = {resolved.slug}
    elif resolved.question_type == QuestionType.COMPARISON:
        slug_filter = resolved.candidate_slugs
    # BROAD_GROUP + AMBIGUOUS → no filter (global search)

    # 2. Retrieve with filter
    chunks, best_score = retrieve(question, config_path=self.config_path, slug_filter=slug_filter)

    # 3. Abstain check (unchanged)
    if best_score < self.score_threshold or not chunks:
        return AnswerResult(abstained=True, abstain_reason="low_score", ...)

    # 4. Expand sections only within the allowed slug(s)
    if detail == "detailed" and mode.get("expand_scheme_sections"):
        force_slugs = slug_filter  # expand only the resolved scheme(s)
        chunks = self._expand_scheme_chunks(chunks, mode, force_slugs=force_slugs)

    # ... rest of generation unchanged ...
```

**Remove lines 96–108** (the `focus_gap` / `ambiguous` block) for `NAMED_SCHEME` questions.

---

### Step 6 — Citation Validator (Hard Boundary Before Output)

After citation extraction, enforce slug boundary:

```python
if resolved.question_type == QuestionType.NAMED_SCHEME and not abstained:
    allowed = resolved.slug
    bad_cites = [c for c in citations if c.get("slug") != allowed]

    if bad_cites:
        # Strip the contaminated citations
        citations = [c for c in citations if c.get("slug") == allowed]

        if not citations:
            # No valid citations remain → abstain instead of showing contaminated answer
            abstained = True
            abstain_reason = "cross_scheme_contamination"
```

> [!CAUTION]
> **Current behavior** appends a warning note _after_ the contaminated answer. The user reads the wrong facts first. The validator must block or strip before display, not warn after.

---

### Step 7 — Remove `focus_gap` for Named Schemes

Once the resolver is wired:

- **`NAMED_SCHEME`** → `focus_gap` is irrelevant; slug_filter handles it → delete lines 96–108 from `answer.py` for this path
- **`AMBIGUOUS`** → `focus_gap` can remain as a soft signal
- `expand_top_schemes: 1` in `config.yaml` becomes irrelevant for named-scheme queries (resolver handles it)

---

## File Change Summary

| File                       | Change Type     | What Changes                                                                        |
| -------------------------- | --------------- | ----------------------------------------------------------------------------------- |
| `resolve.py`               | **New**         | SchemeResolver + QuestionType enum                                                  |
| `data/scheme_aliases.json` | **New**         | Generated alias → slug lookup                                                       |
| `data/scheme_tags.json`    | **New**         | Typed, reviewed tags per slug                                                       |
| `scratch/build_aliases.py` | **New scratch** | Generates alias file from `schemes_clean.json`                                      |
| `scratch/seed_tags.py`     | **New scratch** | Auto-seeds tags from categories/beneficiaries                                       |
| `retrieve.py`              | **Modify**      | Add `slug_filter` param + `search_k` buffer                                         |
| `answer.py`                | **Modify**      | Wire resolver, remove focus_gap for named schemes, add citation validator           |
| `prepare_chunks.py`        | **Modify**      | Add `tags` field to chunk output                                                    |
| `config.yaml`              | **Modify**      | Add `resolver.alias_path`, `resolver.tags_path`, `retrieval.slug_filter_multiplier` |
| `evaluate.py`              | **Modify**      | Add retrieval purity metric (% chunks from correct slug)                            |

---

## Implementation Order

```mermaid
flowchart LR
    M["Measure baseline\ntest set"] --> A["build_aliases.py\nscheme_aliases.json"]
    A --> R["resolve.py\nSchemeResolver"]
    R --> RF["retrieve.py\nslug_filter param"]
    RF --> AW["answer.py\nwire resolver"]
    AW --> CV["answer.py\ncitation validator"]
    CV --> T["Re-run test set\ncompare metrics"]
    T --> TG["seed_tags.py\nscheme_tags.json"]
    TG --> PREP["prepare_chunks.py\nadd tags field"]
    PREP --> BROAD["answer.py\ntag-based routing for broad queries"]
```

**Phase 1** (fixes the named-scheme bug, PM-KISAN/Namo Shetkari):
Steps 1 → alias file → `resolve.py` → `retrieve.py` slug_filter → wire into `answer.py` → citation validator → measure

**Phase 2** (improves broad group queries):
Tags seeding → human review → carry into chunks → tag-based routing in resolver

---

## Key Config Additions (`config.yaml`)

```yaml
resolver:
  alias_path: "data/scheme_aliases.json"
  tags_path: "data/scheme_tags.json"

retrieval:
  top_k: 8
  slug_filter_multiplier: 4 # retrieve top_k × N before slug filtering
  score_threshold: 0.35
  max_context_chars: 4000
```

---

## What NOT to Change Yet

| Don't change                | Reason                                               |
| --------------------------- | ---------------------------------------------------- |
| Embedding model (BGE-M3)    | Retrieval quality isn't the problem; routing is      |
| `score_threshold`           | Tune only after building full index and measuring    |
| Hybrid retrieval / reranker | Fixes ordering, not cross-scheme contamination       |
| FAISS index structure       | Slug filtering is in Python, no FAISS rebuild needed |
| `num_predict` / `num_ctx`   | Separate concern from accuracy routing               |

> [!NOTE]
> The 200-chunk dev index has 4,995 slugs sampled. The alias lookup will find scheme names whose chunks may not be in this index. That's expected — the system falls back to global retrieval. The architecture is correct and will work at full scale.
