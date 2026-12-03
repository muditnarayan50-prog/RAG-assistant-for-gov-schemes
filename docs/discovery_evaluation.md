# Draft discovery evaluation

**Evaluation semantics:** 1.2  
**Question-set version:** `discovery-draft-v1`  
**Date:** 2026-12-03

## Purpose and status

`data/eval_discovery.jsonl` is a **draft**, not a human-reviewed benchmark. It
contains 24 open-ended discovery questions:

- 12 English and 12 Hindi;
- 16 development and 8 heldout;
- farmers, students, women, senior citizens, disability, housing, and generic
  ambiguous discovery;
- `broad_group` questions expecting `list` answers, plus `ambiguous` questions
  expecting `clarify` answers where appropriate.

Every record has `scope_policy: "open"`, `review_status: "draft"`, and
`human_verified: false`. `answerable` is true only where representative
passage labels exist. It does **not** mean that all other questions require
`abstain`; `expected_answer_mode` is explicit on every record. The loader
preserves that explicit value, but legacy inference based only on
`answerable` must not be used to report expected discovery answer modes.

The dataset has its own per-record `eval_set_version` and does not modify the
existing accuracy set or its records. Development and heldout questions have
different labeled category/scheme pairs. Some English/Hindi development
questions are deliberately parallel wording, not independent evidence of
performance in both languages.

## Labels and their limits

`allowed_slugs` contains **plausible reviewed-tag examples**, not an exhaustive
answer key. `label_semantics` is `non_exhaustive_reviewed_examples` on every
record. The ten example slugs come from
`data/scheme_tags_reviewed_snapshot.json`; each `relevant_chunk_ids` entry is a
representative indexed passage belonging to its example scheme.

Fifteen questions have non-empty example lists (one example each). Housing and
ambiguous records have empty example and passage lists. In particular, draft
housing candidates in `data/tag_review_housing_disability.md` were not promoted
into labels. Empty labels mean **not yet labeled**, not that no valid scheme
exists or that the question is impossible for a user to answer.

Unlisted schemes in open discovery results are not automatically wrong. They
need human relevance review; they must not be counted as foreign-scheme,
hallucination, or operational errors. The example lists are too sparse for
open-discovery Recall, MRR, nDCG, precision, or exhaustive coverage claims.
Retrieval results also require checking state, eligibility, and other scope
constraints before presenting schemes as applicable to a person.

## Computing metrics

The main API is:

```python
from evaluate import compute_discovery_metrics

metrics = compute_discovery_metrics(result_rows, n=10)
```

Each row should retain its question metadata and can contain discovery results
in one of these forms:

- `returned_slugs`: a ranked list of slugs (the preferred explicit field);
- `retrieved_slugs`: a ranked slug list from existing retrieval results;
- `passages` or `retrieved_passages`: mappings with `slug` and `id` (or
`chunk_id`);
- `schemes`: scheme mappings with `slug` and nested `passages`.

Repeated slugs are deduplicated while preserving first-seen rank. At most `n`
distinct schemes are evaluated. With passage objects, only passages belonging
to those schemes contribute passage-hit evaluation. With flat slug/chunk
lists, the caller must provide aligned lists: passage IDs are evaluated at
`n`, and the adapter cannot independently reconstruct a scheme-to-passage
mapping. `k` is accepted as an alias for `n` for compatibility with callers
that use the existing evaluator's cutoff name.

Citations are optional mappings in `citations`. A citation needs `slug` and
either boolean `valid` or boolean `citation_valid`; the evaluator otherwise
uses the row's boolean `citations_valid` for each citation with a slug.
Citations lacking both slug and validity are not scored. Answer-mode scoring
uses `answer_mode` compared with explicit `expected_answer_mode`. Rows with
no expectation are unscored; a labeled row with a missing prediction is
incorrect. Operational-error rows are excluded from answer-mode scoring.

For offline scoring of a saved JSON list of result rows:

```powershell
C:\Python313\python.exe evaluate.py --discovery-results path\to\results.json --discovery-n 10 --run-dir path\to\new-run
```

`--run-dir` is optional and must name an empty or new directory. This path does
not load `config.yaml`, retrieval, production discovery, or answer generation.
It scores supplied results; it does not itself run discovery or infer answer
mode from free text. `compute_metrics` also dispatches rows with explicit
discovery fields to this path. Existing retrieval/answer result shapes keep
their previous dispatcher behavior.

## Metric definitions

| Key | Definition |
| --- | --- |
| `distinct_schemes_returned` | Mean number of distinct returned schemes per question, after the `n` cutoff. `distinct_schemes_returned_total` is the sum, not a corpus-wide unique count. |
| `allowed_scheme_coverage_at_n` | Mean over questions with non-empty examples of `len(set(allowed_slugs) & set(returned_slugs[:n])) / len(set(allowed_slugs))`. The numeric alias `allowed_scheme_coverage_at_10` records the actual cutoff when `n=10`. Empty-label questions are excluded. |
| `relevant_passage_hit_rate` | Reuses `_passage_ranking_metrics`: fraction of answerable rows with non-empty passage labels that retrieve at least one labeled passage. Unlabeled rows are excluded. It is a sparse representative-passage hit rate, not evidence that an unlisted returned scheme is irrelevant. |
| `citation_validity_by_scheme` | For each cited scheme with validity data, `{valid, total, rate}` across its scored citations. `citation_validity_scored_count` is the citation denominator. This reports supplied validity; it does not independently verify sources. |
| `answer_mode_accuracy` | Matches between supplied `answer_mode` and `expected_answer_mode`, divided by scored rows. `answer_mode_scored_count` and `answer_mode_labeled_count` expose missing predictions and labels. No expectation/prediction yields a zero rate with a zero denominator. |

Additional diagnostics include `open_unlisted_scheme_rate`, based on distinct
returned schemes in open rows, and `operational_error_count`. The discovery
path reports `foreign_scheme_passage_rate: 0.0` to make clear that open-set
unlisted returns are not treated as scope violations; it should not be read as
proof that all returned schemes are relevant.

## Review and interpretation requirements

- Human reviewers must validate the questions, answer modes, eligible scheme
  examples, representative passages, and Hindi wording before using the set
  for model selection or publication.
- Review `list` versus `clarify` expectations individually. Broad questions
  can still need clarification about location, age, income, category, or the
  applicant's specific need.
- Report denominators alongside rates, especially for sparse citations,
  passage labels, and answer-mode predictions.
- Do not tune on the eight heldout records. The tiny, partly parallel draft is
  vulnerable to category, language, and reviewed-example overfitting.
- Passage relevance and citation validity do not establish complete answer
  correctness, current eligibility, or scheme applicability.
- Existing `compute_retrieval_metrics`, its open/closed metrics, legacy keys,
  and `compute_answer_metrics` remain separate and backward compatible.
