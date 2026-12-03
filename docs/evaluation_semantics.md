# Evaluation semantics for open and closed questions

**Version:** 1.1  
**Date:** 2026-12-03  
**Applies to:** `evaluate.py` JSONL validation and retrieval metrics

## Why this distinction exists

A closed question has a bounded answer set. For example, a named-scheme
question asks about one scheme, and a comparison question explicitly names the
schemes to compare. For these questions, an exhaustive set of relevant passage
labels can support Recall@k, MRR, and nDCG@k.

An open-discovery question asks for schemes matching a need, such as “Which
schemes support farmers?” A short `allowed_slugs` list is usually a set of
reviewed examples, not proof that every other scheme is irrelevant. Scoring an
open question as though two hand-picked schemes were the only valid answers
understates retrieval quality and incorrectly turns other retrieved schemes
into errors.

Version 1.1 therefore keeps the old aggregate numbers reproducible while
adding explicit closed-scope ranking metrics and open-discovery diagnostics.

## Optional JSONL fields

Existing records remain valid. The following fields may be added to a record;
they are optional in the JSONL file.

| Field | Allowed values | Meaning |
| --- | --- | --- |
| `scope_policy` | `"open"`, `"closed"` | Whether the answer space is open discovery or bounded by the labeled schemes. |
| `expected_answer_mode` | `"direct"`, `"list"`, `"compare"`, `"clarify"`, `"abstain"` | The answer shape the system should produce. This is schema metadata for answer evaluation; it does not change retrieval rankings. |

A field that is present must contain one of the listed strings. `null`, an
empty string, and unknown values are rejected. Missing fields are filled in
the loaded record using the defaults below; the source JSONL file is not
rewritten.

### Defaults for records without the new fields

`scope_policy` is inferred from `question_type`:

| `question_type` | Default `scope_policy` |
| --- | --- |
| `named_scheme` | `closed` |
| `comparison` | `closed` |
| `broad_group` | `open` |
| `ambiguous` | `open` |

`expected_answer_mode` is inferred as follows:

| Condition | Default `expected_answer_mode` |
| --- | --- |
| `answerable` is `false` | `abstain` |
| `named_scheme` and answerable | `direct` |
| `comparison` and answerable | `compare` |
| `broad_group` and answerable | `list` |
| `ambiguous` and answerable | `clarify` |

The unanswerable rule takes precedence over the question-type rule. An
explicit `expected_answer_mode` is preserved, so authors can override a
default when a record genuinely needs a different answer shape.

### Synthetic examples

A closed named-scheme record:

```json
{
  "id": "synthetic-closed-1",
  "question": "What are the benefits of Alpha?",
  "question_type": "named_scheme",
  "allowed_slugs": ["alpha"],
  "relevant_chunk_ids": ["alpha::0"],
  "answerable": true,
  "language": "English",
  "split": "development",
  "scope_policy": "closed",
  "expected_answer_mode": "direct"
}
```

An open-discovery record:

```json
{
  "id": "synthetic-open-1",
  "question": "Which schemes provide income support for farmers?",
  "question_type": "broad_group",
  "allowed_slugs": ["alpha", "beta"],
  "relevant_chunk_ids": ["alpha::0", "beta::0"],
  "answerable": true,
  "language": "English",
  "split": "development",
  "scope_policy": "open",
  "expected_answer_mode": "list"
}
```

In the open example, `alpha` and `beta` are reviewed/allowed examples. A
retrieved `gamma` passage is not automatically wrong merely because `gamma`
is absent from `allowed_slugs`.

## Retrieval metrics

Let `k` be the configured retrieval cutoff.

### Closed-scope ranking metrics

Use these keys for bounded, labeled passage ranking:

| Key | Definition |
| --- | --- |
| `closed_recall@k` | Mean over closed answerable questions with labels of `retrieved relevant passages / all labeled relevant passages`. |
| `closed_mrr` | Mean reciprocal rank of the first labeled relevant passage. |
| `closed_ndcg@k` | Binary-relevance nDCG using the labeled passages as the ideal ranking. |
| `closed_relevant_passage_hit_rate` | Fraction of closed labeled questions with at least one labeled relevant passage in the top k. |
| `closed_foreign_scheme_passage_rate` | Fraction of top-k retrieved passages in closed questions whose scheme is outside `allowed_slugs`. This is a scope-violation diagnostic. |
| `closed_allowed_scheme_coverage` | Mean fraction of each closed question's allowed schemes represented in the top-k retrieved passages. |

Open questions are excluded from the `closed_*` ranking denominators.
Unanswerable questions do not contribute to passage-ranking denominators.

### Open-discovery metrics

Use these keys for open questions:

| Key | Definition |
| --- | --- |
| `open_allowed_scheme_coverage` | For each open question with a non-empty `allowed_slugs`, compute `|allowed ∩ retrieved_slugs| / |allowed_slugs|` using the top-k retrieved slugs, then take the unweighted mean over those questions. |
| `allowed_scheme_coverage` | Short alias for `open_allowed_scheme_coverage`. |
| `open_allowed_scheme_hit_rate` | Fraction of open questions with at least one allowed scheme represented in the top-k retrieved passages. |
| `open_relevant_passage_hit_rate` | Fraction of open answerable questions with labeled relevant passages that retrieve at least one of those passages in the top k. |
| `open_unlisted_scheme_passage_rate` | Fraction of top-k retrieved passages in open questions whose scheme is not in `allowed_slugs`. This is a **neutral diagnostic**, not an error rate. |
| `open_question_count` | Number of rows whose effective scope is open. |
| `open_labeled_question_count` | Number of open rows contributing to the labeled relevant-passage hit rate. |

The same open/closed groups are available under `by_scope` (also exposed as
`scope_metrics`) for report writers. `by_scope.open` intentionally does not
publish Recall, MRR, or nDCG: sparse open labels are not an exhaustive ideal
ranking.

### Legacy keys and reproducibility

The following top-level keys retain their pre-1.1 mixed-scope calculations:

- `recall@k`
- `mrr`
- `ndcg@k`
- `relevant_passage_hit_rate`
- `foreign_scheme_passage_rate`

They still include every answerable row with relevant labels, including rows
whose effective scope is open. This is intentional: previously saved values
must remain comparable, and old records must not silently acquire new metric
values. These legacy keys are labeled “legacy mixed-scope” in console output.

Do not use the legacy aggregate alone to judge open discovery. Use
`closed_recall@k` / `closed_mrr` / `closed_ndcg@k` for bounded questions and
the open metrics above for discovery questions. New reports should name the
semantics version (`1.1`) so the two interpretations are not mixed.

## Interpretation limits

- Open allowed-scheme coverage measures representation of the reviewed
  allowed list; it does not prove that an unlisted scheme is relevant.
- Open relevant-passage hit rate measures hits against the available
  representative labels. A zero can mean “the labeled example was missed,”
  not “every retrieved scheme was wrong.”
- The neutral unlisted-scheme rate is useful for finding candidates that need
  human review. It must not be read as a foreign-scheme or hallucination rate.
- Closed ranking metrics remain only as good as the completeness of their
  passage labels.

## Version history

| Version | Date | Change |
| --- | --- | --- |
| 1.0 | Before 2026-12-03 | Required the original JSONL fields; mixed-scope Recall/MRR/nDCG and scope diagnostics. |
| 1.1 | 2026-12-03 | Added optional `scope_policy` and `expected_answer_mode`, their defaults and validation, open/closed metric groups, and explicit legacy-compatible reporting. |