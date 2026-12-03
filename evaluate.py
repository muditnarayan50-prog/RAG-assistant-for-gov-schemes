"""Passage-level retrieval and answer evaluation with safe CLI modes."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import Counter
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence

import yaml


QUESTION_TYPES = {"named_scheme", "comparison", "broad_group", "ambiguous"}
LANGUAGES = {"English", "Hindi"}
SPLITS = {"development", "heldout"}
SCOPE_POLICIES = {"open", "closed"}
EXPECTED_ANSWER_MODES = {"direct", "list", "compare", "clarify", "abstain"}
EVALUATION_SEMANTICS_VERSION = "1.2"
DEFAULT_SCOPE_POLICIES = {
    "named_scheme": "closed",
    "comparison": "closed",
    "broad_group": "open",
    "ambiguous": "open",
}
DEFAULT_EXPECTED_ANSWER_MODES = {
    "named_scheme": "direct",
    "comparison": "compare",
    "broad_group": "list",
    "ambiguous": "clarify",
}
REQUIRED_EVAL_FIELDS = (
    "id",
    "question",
    "question_type",
    "allowed_slugs",
    "relevant_chunk_ids",
    "answerable",
    "language",
    "split",
)


@dataclass
class EvalResult:
    """Legacy result shape retained for callers that import it."""

    question: str
    scheme: str
    slug: str
    retrieved: bool
    rank: int
    score: float
    latency_ms: float
    abstained: bool
    answer: str


def load_eval_candidates(path: str) -> List[Dict[str, Any]]:
    """Load legacy JSON evaluation candidates."""
    with open(path, "r", encoding="utf-8") as stream:
        return json.load(stream)


def _string_list(record: Mapping[str, Any], field: str, line_number: int) -> list[str]:
    value = record.get(field)
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise ValueError(
            f"line {line_number}: {field} must be a list of non-empty strings"
        )
    return value


def default_scope_policy(question_type: Any) -> str:
    """Return the scope policy implied by a legacy question type."""
    return DEFAULT_SCOPE_POLICIES.get(question_type, "closed")


def default_expected_answer_mode(
    question_type: Any, answerable: bool = True
) -> str:
    """Return the answer-mode default, with unanswerable rows abstaining."""
    if not answerable:
        return "abstain"
    return DEFAULT_EXPECTED_ANSWER_MODES.get(question_type, "direct")


def resolve_scope_policy(record: Mapping[str, Any]) -> str:
    """Read an explicit scope policy or apply the backward-compatible default."""
    value = record.get("scope_policy")
    if value in SCOPE_POLICIES:
        return value
    return default_scope_policy(record.get("question_type"))


def resolve_expected_answer_mode(record: Mapping[str, Any]) -> str:
    """Read an explicit answer mode or apply the backward-compatible default."""
    value = record.get("expected_answer_mode")
    if value in EXPECTED_ANSWER_MODES:
        return value
    return default_expected_answer_mode(
        record.get("question_type"), record.get("answerable", True)
    )


def load_accuracy_eval(
    path: str | Path,
    chunk_slugs: Optional[Mapping[str, str]] = None,
) -> list[dict[str, Any]]:
    """Load and validate versioned JSONL passage-level evaluation records."""
    eval_path = Path(path)
    if not eval_path.exists():
        raise FileNotFoundError(f"Evaluation set not found: {eval_path}")

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    known_slugs = set(chunk_slugs.values()) if chunk_slugs is not None else set()

    with eval_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"line {line_number}: invalid JSON: {error.msg}"
                ) from error
            if not isinstance(record, dict):
                raise ValueError(f"line {line_number}: record must be a JSON object")

            missing = [field for field in REQUIRED_EVAL_FIELDS if field not in record]
            if missing:
                raise ValueError(
                    f"line {line_number}: missing required fields: {', '.join(missing)}"
                )

            question_id = record["id"]
            if not isinstance(question_id, str) or not question_id.strip():
                raise ValueError(f"line {line_number}: id must be a non-empty string")
            if question_id in seen_ids:
                raise ValueError(f"line {line_number}: duplicate question id {question_id!r}")
            seen_ids.add(question_id)

            question = record["question"]
            if not isinstance(question, str) or not question.strip():
                raise ValueError(
                    f"line {line_number}: question must be a non-empty string"
                )
            if record["question_type"] not in QUESTION_TYPES:
                raise ValueError(
                    f"line {line_number}: invalid question_type "
                    f"{record['question_type']!r}"
                )
            if record["language"] not in LANGUAGES:
                raise ValueError(
                    f"line {line_number}: invalid language {record['language']!r}"
                )
            if record["split"] not in SPLITS:
                raise ValueError(
                    f"line {line_number}: invalid split {record['split']!r}"
                )
            if not isinstance(record["answerable"], bool):
                raise ValueError(f"line {line_number}: answerable must be boolean")

            if "scope_policy" in record:
                scope_policy = record["scope_policy"]
                if (
                    not isinstance(scope_policy, str)
                    or scope_policy not in SCOPE_POLICIES
                ):
                    raise ValueError(
                        f"line {line_number}: invalid scope_policy "
                        f"{scope_policy!r}; expected one of "
                        f"{', '.join(sorted(SCOPE_POLICIES))}"
                    )
            else:
                record["scope_policy"] = default_scope_policy(
                    record["question_type"]
                )

            if "expected_answer_mode" in record:
                answer_mode = record["expected_answer_mode"]
                if (
                    not isinstance(answer_mode, str)
                    or answer_mode not in EXPECTED_ANSWER_MODES
                ):
                    raise ValueError(
                        f"line {line_number}: invalid expected_answer_mode "
                        f"{answer_mode!r}; expected one of "
                        f"{', '.join(sorted(EXPECTED_ANSWER_MODES))}"
                    )
            else:
                record["expected_answer_mode"] = default_expected_answer_mode(
                    record["question_type"], record["answerable"]
                )

            allowed_slugs = _string_list(record, "allowed_slugs", line_number)
            relevant_ids = _string_list(record, "relevant_chunk_ids", line_number)
            if record["answerable"] and not relevant_ids:
                raise ValueError(
                    f"line {line_number}: answerable records require non-empty "
                    "relevant_chunk_ids"
                )

            if chunk_slugs is not None:
                for slug in allowed_slugs:
                    if slug not in known_slugs:
                        raise ValueError(
                            f"line {line_number}: allowed_slugs contains unknown "
                            f"slug {slug!r}"
                        )
                for chunk_id in relevant_ids:
                    if chunk_id not in chunk_slugs:
                        raise ValueError(
                            f"line {line_number}: unknown chunk id {chunk_id!r}"
                        )
                    if chunk_slugs[chunk_id] not in allowed_slugs:
                        raise ValueError(
                            f"line {line_number}: relevant chunk {chunk_id!r} is "
                            "outside allowed_slugs"
                        )

            records.append(record)

    if not records:
        raise ValueError(f"Evaluation set is empty: {eval_path}")
    return records


def load_chunk_slugs(path: str | Path) -> dict[str, str]:
    """Load stable chunk ID to slug mappings from indexed chunk metadata."""
    chunks_path = Path(path)
    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunk metadata not found: {chunks_path}")
    with chunks_path.open("r", encoding="utf-8") as stream:
        chunks = json.load(stream)
    if not isinstance(chunks, list):
        raise ValueError(f"Chunk metadata must be a list: {chunks_path}")

    chunk_slugs: dict[str, str] = {}
    for index, chunk in enumerate(chunks):
        chunk_id = chunk.get("id")
        slug = chunk.get("slug")
        if not isinstance(chunk_id, str) or not chunk_id:
            raise ValueError(f"Chunk {index} has no valid id in {chunks_path}")
        if not isinstance(slug, str) or not slug:
            raise ValueError(f"Chunk {chunk_id!r} has no valid slug in {chunks_path}")
        if chunk_id in chunk_slugs:
            raise ValueError(f"Duplicate chunk id {chunk_id!r} in {chunks_path}")
        chunk_slugs[chunk_id] = slug
    return chunk_slugs


def _latency_stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    latencies = [
        float(row["latency_ms"])
        for row in rows
        if isinstance(row.get("latency_ms"), (int, float))
    ]
    if not latencies:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
    ordered = sorted(latencies)
    p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return {
        "mean": statistics.mean(ordered),
        "median": statistics.median(ordered),
        "p95": ordered[p95_index],
        "min": min(ordered),
        "max": max(ordered),
    }


def _passage_ranking_metrics(
    rows: Sequence[Mapping[str, Any]], k: int
) -> dict[str, Any]:
    """Compute labeled-passage ranking metrics for one scope group."""
    scored_rows = [
        row
        for row in rows
        if row.get("answerable", True) and row.get("relevant_chunk_ids")
    ]
    recalls: list[float] = []
    reciprocal_ranks: list[float] = []
    ndcgs: list[float] = []
    hits = 0

    for row in scored_rows:
        relevant = set(row.get("relevant_chunk_ids") or [])
        retrieved = list(
            dict.fromkeys(row.get("retrieved_chunk_ids") or [])
        )[:k]
        found = relevant.intersection(retrieved)
        recalls.append(len(found) / len(relevant))
        hits += int(bool(found))

        first_rank = next(
            (
                rank
                for rank, chunk_id in enumerate(retrieved, start=1)
                if chunk_id in relevant
            ),
            0,
        )
        reciprocal_ranks.append(1.0 / first_rank if first_rank else 0.0)

        dcg = sum(
            1.0 / math.log2(rank + 1)
            for rank, chunk_id in enumerate(retrieved, start=1)
            if chunk_id in relevant
        )
        ideal_count = min(len(relevant), k)
        ideal_dcg = sum(
            1.0 / math.log2(rank + 1)
            for rank in range(1, ideal_count + 1)
        )
        ndcgs.append(dcg / ideal_dcg if ideal_dcg else 0.0)

    denominator = len(scored_rows)
    return {
        "question_count": len(rows),
        "labeled_question_count": denominator,
        f"recall@{k}": sum(recalls) / denominator if denominator else 0.0,
        "mrr": sum(reciprocal_ranks) / denominator if denominator else 0.0,
        f"ndcg@{k}": sum(ndcgs) / denominator if denominator else 0.0,
        "relevant_passage_hit_rate": hits / denominator if denominator else 0.0,
    }


def _scope_coverage_metrics(
    rows: Sequence[Mapping[str, Any]], k: int
) -> dict[str, Any]:
    """Measure top-k allowed-scheme coverage without calling others wrong."""
    coverages: list[float] = []
    allowed_hits: list[bool] = []
    covered_pairs = 0
    allowed_pairs = 0
    unlisted_passages = 0
    scoped_passages = 0

    for row in rows:
        allowed = set(row.get("allowed_slugs") or [])
        if not allowed:
            continue
        retrieved = list(row.get("retrieved_slugs") or [])[:k]
        retrieved_set = set(retrieved)
        covered = allowed.intersection(retrieved_set)
        coverages.append(len(covered) / len(allowed))
        allowed_hits.append(bool(covered))
        covered_pairs += len(covered)
        allowed_pairs += len(allowed)
        scoped_passages += len(retrieved)
        unlisted_passages += sum(
            slug not in allowed for slug in retrieved
        )

    denominator = len(coverages)
    return {
        "allowed_scheme_coverage": (
            sum(coverages) / denominator if denominator else 0.0
        ),
        "allowed_scheme_coverage_micro": (
            covered_pairs / allowed_pairs if allowed_pairs else 0.0
        ),
        "allowed_scheme_hit_rate": (
            sum(allowed_hits) / denominator if denominator else 0.0
        ),
        "unlisted_scheme_passage_rate": (
            unlisted_passages / scoped_passages if scoped_passages else 0.0
        ),
    }


def compute_retrieval_metrics(
    rows: Sequence[Mapping[str, Any]], k: int = 5
) -> Dict[str, Any]:
    """Compute legacy passage metrics plus scope-aware open/closed metrics.

    The original top-level Recall/MRR/nDCG keys deliberately retain their
    mixed-scope calculations for reproducibility. New ``closed_*`` keys are
    the ranking metrics for closed-scope labeled passages; open-discovery
    rows use coverage and hit-rate diagnostics instead.
    """
    rows = list(rows)
    if not rows:
        return {}

    answerable_rows = [row for row in rows if row.get("answerable", True)]
    scored_rows = [
        row for row in answerable_rows if row.get("relevant_chunk_ids")
    ]
    recalls: list[float] = []
    reciprocal_ranks: list[float] = []
    ndcgs: list[float] = []
    hits = 0

    for row in scored_rows:
        relevant = set(row.get("relevant_chunk_ids") or [])
        retrieved = list(
            dict.fromkeys(row.get("retrieved_chunk_ids") or [])
        )[:k]
        found = relevant.intersection(retrieved)
        recalls.append(len(found) / len(relevant))
        hits += int(bool(found))

        first_rank = next(
            (rank for rank, chunk_id in enumerate(retrieved, start=1)
             if chunk_id in relevant),
            0,
        )
        reciprocal_ranks.append(1.0 / first_rank if first_rank else 0.0)

        dcg = sum(
            1.0 / math.log2(rank + 1)
            for rank, chunk_id in enumerate(retrieved, start=1)
            if chunk_id in relevant
        )
        ideal_count = min(len(relevant), k)
        ideal_dcg = sum(
            1.0 / math.log2(rank + 1)
            for rank in range(1, ideal_count + 1)
        )
        ndcgs.append(dcg / ideal_dcg if ideal_dcg else 0.0)

    foreign = 0
    scoped_retrieved = 0
    for row in rows:
        allowed = set(row.get("allowed_slugs") or [])
        if not allowed:
            continue
        for slug in row.get("retrieved_slugs") or []:
            scoped_retrieved += 1
            foreign += int(slug not in allowed)

    closed_rows = [
        row for row in rows if resolve_scope_policy(row) == "closed"
    ]
    open_rows = [row for row in rows if resolve_scope_policy(row) == "open"]
    closed_ranking = _passage_ranking_metrics(closed_rows, k)
    open_ranking = _passage_ranking_metrics(open_rows, k)
    closed_coverage = _scope_coverage_metrics(closed_rows, k)
    open_coverage = _scope_coverage_metrics(open_rows, k)

    closed_scope = {
        **closed_ranking,
        "allowed_scheme_coverage": closed_coverage[
            "allowed_scheme_coverage"
        ],
        "allowed_scheme_hit_rate": closed_coverage[
            "allowed_scheme_hit_rate"
        ],
        "foreign_scheme_passage_rate": closed_coverage[
            "unlisted_scheme_passage_rate"
        ],
    }
    open_scope = {
        "question_count": len(open_rows),
        "labeled_question_count": open_ranking["labeled_question_count"],
        "allowed_scheme_coverage": open_coverage[
            "allowed_scheme_coverage"
        ],
        "allowed_scheme_hit_rate": open_coverage[
            "allowed_scheme_hit_rate"
        ],
        "relevant_passage_hit_rate": open_ranking[
            "relevant_passage_hit_rate"
        ],
        "unlisted_scheme_passage_rate": open_coverage[
            "unlisted_scheme_passage_rate"
        ],
    }
    by_scope = {"closed": closed_scope, "open": open_scope}

    denominator = len(scored_rows)
    return {
        "total_questions": len(rows),
        "total_answerable": len(answerable_rows),
        "total_unanswerable": len(rows) - len(answerable_rows),
        # Legacy mixed-scope values are intentionally unchanged so old runs
        # remain comparable. Use the explicit scope-aware keys below for
        # open-discovery evaluation.
        f"recall@{k}": sum(recalls) / denominator if denominator else 0.0,
        "mrr": sum(reciprocal_ranks) / denominator if denominator else 0.0,
        f"ndcg@{k}": sum(ndcgs) / denominator if denominator else 0.0,
        "relevant_passage_hit_rate": hits / denominator if denominator else 0.0,
        "foreign_scheme_passage_rate": (
            foreign / scoped_retrieved if scoped_retrieved else 0.0
        ),
        "closed_question_count": len(closed_rows),
        "open_question_count": len(open_rows),
        "closed_labeled_question_count": closed_ranking[
            "labeled_question_count"
        ],
        "open_labeled_question_count": open_ranking[
            "labeled_question_count"
        ],
        f"closed_recall@{k}": closed_ranking[f"recall@{k}"],
        "closed_mrr": closed_ranking["mrr"],
        f"closed_ndcg@{k}": closed_ranking[f"ndcg@{k}"],
        "closed_relevant_passage_hit_rate": closed_ranking[
            "relevant_passage_hit_rate"
        ],
        "closed_allowed_scheme_coverage": closed_coverage[
            "allowed_scheme_coverage"
        ],
        "closed_foreign_scheme_passage_rate": closed_coverage[
            "unlisted_scheme_passage_rate"
        ],
        "open_allowed_scheme_coverage": open_coverage[
            "allowed_scheme_coverage"
        ],
        # Canonical short name for the open-discovery coverage metric.
        "allowed_scheme_coverage": open_coverage[
            "allowed_scheme_coverage"
        ],
        "open_allowed_scheme_hit_rate": open_coverage[
            "allowed_scheme_hit_rate"
        ],
        "open_relevant_passage_hit_rate": open_ranking[
            "relevant_passage_hit_rate"
        ],
        "open_unlisted_scheme_passage_rate": open_coverage[
            "unlisted_scheme_passage_rate"
        ],
        "by_scope": by_scope,
        "scope_metrics": by_scope,
        "latency_ms": _latency_stats(rows),
    }


def _discovery_scheme_results(
    row: Mapping[str, Any], n: int
) -> tuple[list[str], list[str]]:
    """Return top-n scheme slugs and their available passage IDs."""
    passages = row.get("passages")
    if passages is None:
        passages = row.get("retrieved_passages")
    if passages is None and isinstance(row.get("schemes"), Sequence):
        passages = [
            passage
            for scheme in row["schemes"]
            if isinstance(scheme, Mapping)
            for passage in (scheme.get("passages") or [])
            if isinstance(passage, Mapping)
        ]

    passage_list = (
        [passage for passage in passages if isinstance(passage, Mapping)]
        if isinstance(passages, Sequence) and not isinstance(passages, (str, bytes))
        else []
    )
    raw_slugs = row.get("returned_slugs")
    if raw_slugs is None:
        raw_slugs = row.get("retrieved_slugs")
    if raw_slugs is None and passage_list:
        raw_slugs = [passage.get("slug") for passage in passage_list]

    slugs = [slug for slug in (raw_slugs or []) if isinstance(slug, str) and slug]
    distinct_slugs = list(dict.fromkeys(slugs))[:n]
    if passage_list:
        passage_ids = [
            passage.get("id", passage.get("chunk_id"))
            for passage in passage_list
            if passage.get("slug") in distinct_slugs
        ]
    else:
        passage_ids = list(row.get("retrieved_chunk_ids") or [])
    return distinct_slugs, passage_ids


def _citation_validity_by_scheme(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, dict[str, Any]], int]:
    counts: dict[str, list[int]] = {}
    for row in rows:
        citations = row.get("citations") or []
        if not isinstance(citations, Sequence):
            continue
        for citation in citations:
            if not isinstance(citation, Mapping) or not citation.get("slug"):
                continue
            validity = citation.get("valid", citation.get("citation_valid"))
            if validity is None:
                validity = row.get("citations_valid")
            if not isinstance(validity, bool):
                continue
            scheme_counts = counts.setdefault(citation["slug"], [0, 0])
            scheme_counts[0] += int(validity)
            scheme_counts[1] += 1
    return {
        slug: {"valid": values[0], "total": values[1], "rate": values[0] / values[1]}
        for slug, values in sorted(counts.items())
    }, sum(values[1] for values in counts.values())


def compute_discovery_metrics(
    rows: Sequence[Mapping[str, Any]], n: int = 10, k: Optional[int] = None
) -> Dict[str, Any]:
    """Measure open discovery without treating unlisted schemes as errors.

    Rows may provide ``returned_slugs``/``retrieved_slugs`` or passage mappings
    under ``passages``/``retrieved_passages``. ``n`` is the scheme cutoff;
    labeled passage hits use the same cutoff unless ``k`` is explicitly given.
    """
    rows = list(rows)
    if not rows:
        return {}
    if k is not None:
        n = k
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("Discovery cutoff n must be a positive integer")

    normalized = []
    for row in rows:
        normalized_row = dict(row)
        slugs, passage_ids = _discovery_scheme_results(row, n)
        normalized_row["returned_slugs"] = slugs
        normalized_row["retrieved_slugs"] = slugs
        normalized_row["retrieved_chunk_ids"] = passage_ids[:n]
        normalized.append(normalized_row)

    distinct_counts = [len(row["returned_slugs"]) for row in normalized]
    passage_metrics = _passage_ranking_metrics(normalized, n)
    coverage = _scope_coverage_metrics(normalized, n)
    open_rows = [row for row in normalized if resolve_scope_policy(row) == "open"]
    unlisted = sum(
        slug not in set(row.get("allowed_slugs") or [])
        for row in open_rows
        for slug in row["returned_slugs"]
    )
    open_returned = sum(len(row["returned_slugs"]) for row in open_rows)

    mode_rows = [row for row in normalized if row.get("expected_answer_mode")]
    scored_mode_rows = [
        row for row in mode_rows
        if not row.get("operational_error") and row.get("answer_mode") is not None
    ]
    citation_metrics, citation_count = _citation_validity_by_scheme(normalized)
    return {
        "total_questions": len(normalized),
        "discovery_n": n,
        "open_question_count": len(open_rows),
        "distinct_schemes_returned": statistics.mean(distinct_counts),
        "distinct_schemes_returned_total": sum(distinct_counts),
        "allowed_scheme_coverage_at_n": coverage["allowed_scheme_coverage"],
        f"allowed_scheme_coverage_at_{n}": coverage["allowed_scheme_coverage"],
        "allowed_scheme_hit_rate": coverage["allowed_scheme_hit_rate"],
        "relevant_passage_hit_rate": passage_metrics["relevant_passage_hit_rate"],
        "citation_validity_by_scheme": citation_metrics,
        "citation_validity_scored_count": citation_count,
        "citation_validity_rate": (
            sum(values["valid"] for values in citation_metrics.values())
            / citation_count
            if citation_count else None
        ),
        "answer_mode_accuracy": (
            sum(
                row["answer_mode"] == row["expected_answer_mode"]
                for row in scored_mode_rows
            ) / len(scored_mode_rows)
            if scored_mode_rows else 0.0
        ),
        "answer_mode_scored_count": len(scored_mode_rows),
        "answer_mode_labeled_count": len(mode_rows),
        "open_unlisted_scheme_rate": unlisted / open_returned if open_returned else 0.0,
        # Discovery has no exhaustive scope, hence no foreign-scheme errors.
        "foreign_scheme_passage_rate": 0.0,
        "operational_error_count": sum(
            bool(row.get("operational_error")) for row in normalized
        ),
        "latency_ms": _latency_stats(normalized),
    }


def compute_answer_metrics(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Compute answer-level abstention/citation metrics, not retrieval recall."""
    rows = list(rows)
    if not rows:
        return {}

    operational_errors = sum(bool(row.get("operational_error")) for row in rows)
    valid_rows = [row for row in rows if not row.get("operational_error")]
    answerable = [row for row in valid_rows if row.get("answerable", True)]
    unanswerable = [row for row in valid_rows if not row.get("answerable", True)]
    citation_values = [
        bool(row["citations_valid"])
        for row in valid_rows
        if row.get("citations_valid") is not None
    ]

    def rate(items: Sequence[Mapping[str, Any]]) -> float:
        return (
            sum(bool(row.get("abstained")) for row in items) / len(items)
            if items else 0.0
        )

    return {
        "total_questions": len(rows),
        "operational_error_count": operational_errors,
        "abstention_rate": rate(valid_rows),
        "answerable_abstention_rate": rate(answerable),
        "unanswerable_abstention_rate": rate(unanswerable),
        "citation_validity_rate": (
            sum(citation_values) / len(citation_values)
            if citation_values else 0.0
        ),
        "latency_ms": _latency_stats(valid_rows),
    }


def compute_metrics(results: Sequence[Any], k: int = 5) -> Dict[str, Any]:
    """Compatibility dispatcher for retrieval rows versus answer rows."""
    rows = [
        asdict(result) if is_dataclass(result) else dict(result)
        for result in results
    ]
    if any(
        "returned_slugs" in row
        or "retrieved_passages" in row
        or "answer_mode" in row
        for row in rows
    ):
        return compute_discovery_metrics(rows, n=k)
    if any(
        "relevant_chunk_ids" in row or "retrieved_chunk_ids" in row
        for row in rows
    ):
        return compute_retrieval_metrics(rows, k=k)
    return compute_answer_metrics(rows)


def evaluate_retrieval(
    eval_candidates: Sequence[Mapping[str, Any]],
    k: int = 5,
    config_path: str = "config.yaml",
    split: Optional[str] = None,
    resolver: Any = None,
    mode: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Run retrieval with the same resolver scope as production."""
    from retrieve import retrieve
    from answer import resolve_question_scope

    if resolver is None:
        from resolve import SchemeResolver

        resolver = SchemeResolver()

    results: list[dict[str, Any]] = []
    for candidate in eval_candidates:
        if split is not None and candidate.get("split") != split:
            continue
        resolved, scope = resolve_question_scope(resolver, candidate["question"])
        question_type = getattr(
            getattr(resolved, "question_type", None), "value", None
        )
        rerank = question_type == "named_scheme"
        is_broad_group = question_type == "broad_group"
        started = time.perf_counter()
        chunks, best_score = retrieve(
            candidate["question"],
            k=k,
            config_path=config_path,
            slug_filter=scope,
            mode=mode,
            rerank=rerank,
            diversify=is_broad_group,
            section_aware=is_broad_group,
        )
        latency_ms = (time.perf_counter() - started) * 1000

        retrieved_ids = [chunk["id"] for chunk in chunks]
        retrieved_slugs = [chunk["slug"] for chunk in chunks]
        relevant_ids = set(candidate.get("relevant_chunk_ids") or [])
        first_rank = next(
            (
                rank for rank, chunk_id in enumerate(retrieved_ids, start=1)
                if chunk_id in relevant_ids
            ),
            0,
        )
        row = dict(candidate)
        row.update(
            {
                "resolved_question_type": getattr(
                    getattr(resolved, "question_type", None), "value", None
                ),
                "resolved_scope": sorted(scope) if scope is not None else [],
                "retrieved_chunk_ids": retrieved_ids,
                "retrieved_slugs": retrieved_slugs,
                "rank": first_rank,
                "retrieved": first_rank > 0,
                "best_score": best_score,
                "latency_ms": latency_ms,
                "mode": mode or "config",
            }
        )
        results.append(row)
    return results


def evaluate_answer_generation(
    generator: Any,
    eval_candidates: Sequence[Mapping[str, Any]],
    language: str = "English",
) -> list[dict[str, Any]]:
    """Run full generation while keeping operational errors out of metrics."""
    results: list[dict[str, Any]] = []
    for candidate in eval_candidates:
        row = dict(candidate)
        started = time.perf_counter()
        try:
            result = generator.generate(
                candidate["question"],
                candidate.get("language", language),
            )
        except Exception as error:
            row.update(
                {
                    "latency_ms": (time.perf_counter() - started) * 1000,
                    "operational_error": f"{type(error).__name__}: {error}",
                    "abstained": None,
                    "citations_valid": None,
                    "answer": "",
                }
            )
            results.append(row)
            continue

        citations = list(getattr(result, "citations", []) or [])
        allowed_slugs = set(candidate.get("allowed_slugs") or [])
        citations_valid = all(
            citation.get("slug") in allowed_slugs for citation in citations
        ) if allowed_slugs else True
        row.update(
            {
                "latency_ms": (time.perf_counter() - started) * 1000,
                "abstained": bool(result.abstained),
                "abstain_reason": result.abstain_reason,
                "citations": citations,
                "citations_valid": citations_valid,
                "best_score": result.best_score,
                "provider": result.provider,
                "answer": result.answer,
            }
        )
        results.append(row)
    return results


def _live_discovery_passages(result: Any) -> list[dict[str, Any]]:
    """Extract ordered passage metadata from discovery or legacy results."""
    passages = getattr(result, "retrieved_passages", None)
    if not passages:
        passages = []
        for scheme in getattr(result, "discovered_schemes", None) or []:
            scheme_passages = (
                scheme.get("passages") if isinstance(scheme, Mapping)
                else getattr(scheme, "passages", None)
            )
            for passage in scheme_passages or []:
                passages.append(
                    dict(passage) if isinstance(passage, Mapping)
                    else {
                        "id": getattr(passage, "id", None),
                        "slug": getattr(passage, "slug", None),
                    }
                )
    return [dict(passage) for passage in passages if isinstance(passage, Mapping)]


def _live_discovery_result_row(
    result: Any,
    candidate: Mapping[str, Any],
    latency_ms: float,
    retrieval_row: Optional[Mapping[str, Any]] = None,
    operational_error: Optional[str] = None,
) -> dict[str, Any]:
    """Build a discovery-metric row without inferring quality from answer text."""
    row = dict(candidate)
    passages = _live_discovery_passages(result)
    if not passages and retrieval_row:
        passages = list(retrieval_row.get("retrieved_passages") or [])
    if passages:
        returned_slugs = list(dict.fromkeys(
            passage.get("slug") for passage in passages if passage.get("slug")
        ))
        retrieved_slugs = [passage.get("slug") for passage in passages]
        retrieved_ids = [
            passage.get("id", passage.get("chunk_id")) for passage in passages
        ]
    elif retrieval_row:
        retrieved_slugs = list(retrieval_row.get("retrieved_slugs") or [])
        returned_slugs = list(dict.fromkeys(retrieved_slugs))
        retrieved_ids = list(retrieval_row.get("retrieved_chunk_ids") or [])
    else:
        returned_slugs = []
        retrieved_slugs = []
        retrieved_ids = []

    returned = set(returned_slugs)
    citations = []
    for citation in getattr(result, "citations", []) or []:
        item = dict(citation)
        item["valid"] = item.get("slug") in returned
        citations.append(item)
    abstained = (
        None if operational_error else bool(getattr(result, "abstained", False))
    )
    row.update({
        "returned_slugs": returned_slugs,
        "retrieved_slugs": retrieved_slugs,
        "retrieved_chunk_ids": retrieved_ids,
        "retrieved_passages": passages,
        "citations": citations,
        "citations_valid": (
            None if operational_error else all(item["valid"] for item in citations)
        ),
        "answer_mode": None if operational_error else getattr(result, "answer_mode", None),
        "expected_answer_mode": resolve_expected_answer_mode(candidate),
        "abstained": abstained,
        "abstain_reason": getattr(result, "abstain_reason", None),
        "answer": getattr(result, "answer", ""),
        "provider": getattr(result, "provider", None),
        "best_score": getattr(result, "best_score", None),
        "latency_ms": latency_ms,
    })
    if operational_error:
        row["operational_error"] = operational_error
    return row


def evaluate_live_discovery(
    generator: Any,
    eval_candidates: Sequence[Mapping[str, Any]],
    language: Optional[str] = None,
    retrieval_rows: Optional[Sequence[Mapping[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """Run AnswerGenerator and retain discovery evidence and answer metadata.

    Discovery catches some provider exceptions internally. A temporary recording
    wrapper reports those failures as operational while leaving its fallback
    answer visible in the raw row for diagnosis, never as an abstention.
    """
    rows: list[dict[str, Any]] = []
    llm = getattr(generator, "llm", None)
    generate_with_citations = getattr(llm, "generate_with_citations", None)
    original_generate = getattr(generator, "generate")

    for index, candidate in enumerate(eval_candidates):
        provider_errors: list[str] = []
        started = time.perf_counter()
        try:
            if callable(generate_with_citations):
                def recorded_generate(*args: Any, **kwargs: Any) -> Any:
                    try:
                        return generate_with_citations(*args, **kwargs)
                    except Exception as error:
                        provider_errors.append(f"{type(error).__name__}: {error}")
                        raise
                generator.llm.generate_with_citations = recorded_generate
            selected_language = language or candidate.get("language", "English")
            result = original_generate(candidate["question"], selected_language)
        except Exception as error:
            provider_errors.append(f"{type(error).__name__}: {error}")
            result = SimpleNamespace(
                answer="", citations=[], discovered_schemes=None,
                abstained=False, answer_mode=None,
            )
        finally:
            if callable(generate_with_citations):
                generator.llm.generate_with_citations = generate_with_citations
        retrieval_row = None
        if retrieval_rows is not None:
            if index >= len(retrieval_rows):
                raise ValueError("Live discovery requires aligned retrieval rows")
            if retrieval_rows[index].get("id") != candidate.get("id"):
                raise ValueError("Live discovery retrieval rows must match question IDs")
            retrieval_row = retrieval_rows[index]
        rows.append(_live_discovery_result_row(
            result,
            candidate,
            (time.perf_counter() - started) * 1000,
            retrieval_row=retrieval_row,
            operational_error="; ".join(provider_errors) or None,
        ))
    return rows


def print_metrics(metrics: Mapping[str, Any], prefix: str = "") -> None:
    """Print whichever metric families are present."""
    print(f"\n{prefix}Evaluation Metrics:")
    print(f"  Total Questions: {metrics.get('total_questions', 0)}")
    recall_key = next(
        (key for key in metrics if key.startswith("recall@")), None
    )
    if recall_key:
        print(
            f"  {recall_key} (legacy mixed-scope): "
            f"{metrics[recall_key]:.3f}"
        )
    if "mrr" in metrics:
        print(f"  MRR (legacy mixed-scope): {metrics['mrr']:.3f}")
    ndcg_key = next((key for key in metrics if key.startswith("ndcg@")), None)
    if ndcg_key:
        print(
            f"  {ndcg_key} (legacy mixed-scope): {metrics[ndcg_key]:.3f}"
        )
    if "relevant_passage_hit_rate" in metrics:
        print(
            "  Relevant Passage Hit Rate (legacy mixed-scope): "
            f"{metrics['relevant_passage_hit_rate']:.3f}"
        )
    if "foreign_scheme_passage_rate" in metrics and "distinct_schemes_returned" not in metrics:
        print(
            "  Foreign-Scheme Passage Rate (legacy mixed-scope): "
            f"{metrics['foreign_scheme_passage_rate']:.3f}"
        )
    if "distinct_schemes_returned" in metrics:
        print(
            "  Mean Distinct Schemes Returned: "
            f"{metrics['distinct_schemes_returned']:.3f}"
        )
        print(
            "  Allowed-Scheme Coverage@n: "
            f"{metrics['allowed_scheme_coverage_at_n']:.3f}"
        )
        print(
            "  Answer-Mode Accuracy: "
            f"{metrics['answer_mode_accuracy']:.3f} "
            f"(n={metrics['answer_mode_scored_count']})"
        )
        print(
            "  Open Unlisted-Scheme Rate (diagnostic, not an error): "
            f"{metrics['open_unlisted_scheme_rate']:.3f}"
        )

    closed_recall_key = next(
        (key for key in metrics if key.startswith("closed_recall@")), None
    )
    if closed_recall_key:
        print(
            f"  Closed-scope questions: "
            f"{metrics.get('closed_question_count', 0)}"
        )
        print(f"  {closed_recall_key}: {metrics[closed_recall_key]:.3f}")
    if "closed_mrr" in metrics:
        print(f"  closed_mrr: {metrics['closed_mrr']:.3f}")
    closed_ndcg_key = next(
        (key for key in metrics if key.startswith("closed_ndcg@")), None
    )
    if closed_ndcg_key:
        print(f"  {closed_ndcg_key}: {metrics[closed_ndcg_key]:.3f}")
    if "closed_relevant_passage_hit_rate" in metrics:
        print(
            "  Closed Relevant Passage Hit Rate: "
            f"{metrics['closed_relevant_passage_hit_rate']:.3f}"
        )
    if "closed_foreign_scheme_passage_rate" in metrics:
        print(
            "  Closed Foreign-Scheme Passage Rate: "
            f"{metrics['closed_foreign_scheme_passage_rate']:.3f}"
        )

    if "open_allowed_scheme_coverage" in metrics:
        print(
            f"  Open-discovery questions: "
            f"{metrics.get('open_question_count', 0)}"
        )
        print(
            "  Open Allowed-Scheme Coverage: "
            f"{metrics['open_allowed_scheme_coverage']:.3f}"
        )
    if "open_allowed_scheme_hit_rate" in metrics:
        print(
            "  Open Allowed-Scheme Hit Rate: "
            f"{metrics['open_allowed_scheme_hit_rate']:.3f}"
        )
    if "open_relevant_passage_hit_rate" in metrics:
        print(
            "  Open Relevant Passage Hit Rate: "
            f"{metrics['open_relevant_passage_hit_rate']:.3f}"
        )
    if "open_unlisted_scheme_passage_rate" in metrics:
        print(
            "  Open Unlisted-Scheme Passage Rate (diagnostic, not an error): "
            f"{metrics['open_unlisted_scheme_passage_rate']:.3f}"
        )
    if "abstention_rate" in metrics:
        print(f"  Abstention Rate: {metrics['abstention_rate']:.3f}")
    if metrics.get("citation_validity_rate") is not None:
        print(f"  Citation Validity Rate: {metrics['citation_validity_rate']:.3f}")
    if "operational_error_count" in metrics:
        print(f"  Operational Errors: {metrics['operational_error_count']}")
    latency = metrics.get("latency_ms", {})
    if latency:
        print(
            f"  Latency (ms): mean={latency['mean']:.1f}, "
            f"median={latency['median']:.1f}, p95={latency['p95']:.1f}"
        )


def save_results(results: Sequence[Any], output_path: str | Path) -> None:
    """Save dataclass or mapping rows as JSON."""
    data = [
        asdict(result) if is_dataclass(result) else dict(result)
        for result in results
    ]
    with Path(output_path).open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=1)


def _prepare_run_dir(path: Path) -> Path:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Evaluation output directory is not empty: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _default_run_dir(mode: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path("data/eval_results") / f"{timestamp}-{mode}"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate passage retrieval and answer behavior"
    )
    parser.add_argument("--config", help="Override the config.yaml path")
    parser.add_argument("--eval-set", help="Versioned JSONL evaluation set")
    parser.add_argument(
        "--split",
        choices=sorted(SPLITS),
        default="development",
        help="Split to evaluate; development is the safe default",
    )
    parser.add_argument("--full", action="store_true", help="Evaluate all splits")
    parser.add_argument("--run-dir", help="New output directory for raw results")
    parser.add_argument(
        "--retrieval-only", action="store_true", help="Skip LLM answer generation"
    )
    parser.add_argument(
        "--mode",
        choices=("dense", "lexical", "hybrid"),
        help="Override the configured retrieval mode for this run",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the evaluation set without loading retrieval or LLM modules",
    )
    parser.add_argument(
        "--live-discovery",
        action="store_true",
        help="Run AnswerGenerator on discovery records and score discovery metadata",
    )
    parser.add_argument(
        "--discovery-results",
        help="Compute discovery metrics from a JSON results file without retrieval",
    )
    parser.add_argument(
        "--discovery-n",
        type=int,
        default=10,
        help="Maximum distinct schemes evaluated per discovery question",
    )
    return parser


def main(
    config_path: str = "config.yaml",
    argv: Optional[Sequence[str]] = None,
) -> int:
    """Run validation, retrieval evaluation, and optional answer evaluation."""
    args = build_arg_parser().parse_args(argv)
    if args.discovery_results:
        with open(args.discovery_results, "r", encoding="utf-8") as stream:
            discovery_rows = json.load(stream)
        if not isinstance(discovery_rows, list):
            raise ValueError("Discovery results must be a JSON list")
        metrics = compute_discovery_metrics(discovery_rows, n=args.discovery_n)
        print_metrics(metrics, "Discovery ")
        if args.run_dir:
            run_dir = _prepare_run_dir(Path(args.run_dir))
            with (run_dir / "metrics_summary.json").open(
                "w", encoding="utf-8"
            ) as stream:
                json.dump(
                    {
                        "discovery": metrics,
                        "evaluation_semantics_version": EVALUATION_SEMANTICS_VERSION,
                        "discovery_n": args.discovery_n,
                    },
                    stream,
                    ensure_ascii=False,
                    indent=2,
                )
            print(f"\nResults saved to {run_dir}/")
        return 0
    if args.config:
        config_path = args.config

    with open(config_path, "r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    eval_path = args.eval_set or config.get("evaluation", {}).get(
        "accuracy_eval_path", "data/eval_accuracy.jsonl"
    )
    chunk_slugs = load_chunk_slugs(config["index"]["chunks_path"])
    records = load_accuracy_eval(eval_path, chunk_slugs=chunk_slugs)
    selected_split = None if args.full else args.split
    if selected_split is not None:
        records = [
            record for record in records if record["split"] == selected_split
        ]
    if not records:
        raise ValueError(f"No evaluation records for split {selected_split!r}")

    if args.dry_run:
        print(f"Evaluation set valid: {eval_path}")
        print(f"Records: {len(records)}")
        for field in (
            "split",
            "language",
            "question_type",
            "scope_policy",
            "expected_answer_mode",
        ):
            counts = Counter(record[field] for record in records)
            print(f"{field}: {dict(sorted(counts.items()))}")
        print(
            "answerable: "
            f"{sum(record['answerable'] for record in records)} / {len(records)}"
        )
        return 0

    mode = (
        "live-discovery" if args.live_discovery
        else "retrieval" if args.retrieval_only else "answer"
    )
    run_dir = _prepare_run_dir(
        Path(args.run_dir) if args.run_dir else _default_run_dir(mode)
    )
    recall_k = int(config.get("evaluation", {}).get("recall_k", 5))

    if args.live_discovery:
        from answer import AnswerGenerator

        print("\nEvaluating live discovery...")
        generator = AnswerGenerator(config_path)
        discovery_results = evaluate_live_discovery(generator, records)
        discovery_metrics = compute_discovery_metrics(
            discovery_results, n=args.discovery_n
        )
        print_metrics(discovery_metrics, "Live Discovery ")
        save_results(discovery_results, run_dir / "discovery_results.json")
        summary = {
            "evaluation_set": str(eval_path),
            "evaluation_semantics_version": EVALUATION_SEMANTICS_VERSION,
            "split": selected_split or "all",
            "discovery": discovery_metrics,
            "discovery_n": args.discovery_n,
        }
        with (run_dir / "metrics_summary.json").open("w", encoding="utf-8") as stream:
            json.dump(summary, stream, ensure_ascii=False, indent=2)
        print(f"\nResults saved to {run_dir}/")
        return 0

    print("\nEvaluating retrieval...")
    retrieval_results = evaluate_retrieval(
        records,
        k=recall_k,
        config_path=config_path,
        mode=args.mode,
    )
    retrieval_metrics = compute_retrieval_metrics(retrieval_results, k=recall_k)
    print_metrics(retrieval_metrics, "Retrieval ")
    save_results(retrieval_results, run_dir / "retrieval_results.json")

    summary: dict[str, Any] = {
        "evaluation_set": str(eval_path),
        "evaluation_semantics_version": EVALUATION_SEMANTICS_VERSION,
        "split": selected_split or "all",
        "retrieval": retrieval_metrics,
        "config": {
            "top_k": config["retrieval"]["top_k"],
            "score_threshold": config["retrieval"]["score_threshold"],
            "recall_k": recall_k,
            "mode": args.mode or config["retrieval"].get("mode", "dense"),
        },
    }

    if not args.retrieval_only:
        from answer import AnswerGenerator

        print("\nInitializing answer generator...\n")
        generator = AnswerGenerator(config_path)
        answer_results = evaluate_answer_generation(generator, records)
        answer_metrics = compute_answer_metrics(answer_results)
        print_metrics(answer_metrics, "Answer Generation ")
        save_results(answer_results, run_dir / "answer_results.json")
        summary["answer_generation"] = answer_metrics

    with (run_dir / "metrics_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)

    print(f"\nResults saved to {run_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())