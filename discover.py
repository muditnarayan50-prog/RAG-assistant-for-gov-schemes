"""Discover distinct schemes from dense passage retrieval."""
from typing import Any, Dict, List, Optional, Set, Tuple

from discovery import (
    DEFAULT_DISCOVERY_CONFIG,
    DiscoveredScheme,
    DiscoveryResult,
    validate_discovery_config,
)
from retrieve import embed_query, rank_scoped_dense


def discover_schemes(
    question: str,
    *,
    allowed_slugs: Optional[Set[str]],
    index: Any,
    chunks: List[Dict[str, Any]],
    model: Any,
    config: Dict[str, Any],
    scope_source: Optional[str] = None,
    seed_slugs: Optional[Set[str]] = None,
) -> DiscoveryResult:
    """Retrieve passages and group the best evidence by eligible scheme."""
    retrieval_config = config.get("retrieval", {})
    discovery_config = dict(DEFAULT_DISCOVERY_CONFIG)
    discovery_config.update(retrieval_config.get("discovery", {}))
    validate_discovery_config(discovery_config)

    seed = set(seed_slugs) if seed_slugs and allowed_slugs is None else set()
    source = scope_source
    if source is None:
        if allowed_slugs is not None:
            source = "reviewed_tags"
        elif seed:
            source = "reviewed_tags+global"
        else:
            source = "global"

    def empty_result() -> DiscoveryResult:
        return DiscoveryResult(
            query=question,
            schemes=[],
            eligible_scheme_count=0,
            scope_source=source,
            truncated=False,
        )

    if allowed_slugs is not None and not allowed_slugs:
        return empty_result()

    query_embedding = embed_query(
        question,
        model,
        config.get("embedding", {}).get("normalize_embeddings", True),
    )
    candidate_limit = discovery_config["candidate_passages"]
    if allowed_slugs is not None:
        ranked = rank_scoped_dense(
            query_embedding,
            index,
            chunks,
            allowed_slugs,
            candidate_limit,
            retrieval_config.get("scoped_dense_strategy", "faiss_selector"),
        )
    elif chunks:
        scores, indices = index.search(
            query_embedding, min(len(chunks), candidate_limit)
        )
        ranked = [
            (int(row), float(score))
            for score, row in zip(scores[0], indices[0])
            if row != -1
        ]
        if seed:
            seed_ranked = rank_scoped_dense(
                query_embedding,
                index,
                chunks,
                seed,
                candidate_limit,
                retrieval_config.get("scoped_dense_strategy", "faiss_selector"),
            )
            merged = dict(ranked)
            for row, score in seed_ranked:
                if row not in merged or score > merged[row]:
                    merged[row] = score
            ranked = sorted(merged.items(), key=lambda item: (-item[1], item[0]))
    else:
        ranked = []

    grouped: Dict[str, List[Tuple[int, float]]] = {}
    for row, score in sorted(ranked, key=lambda item: (-item[1], item[0])):
        slug = chunks[row].get("slug")
        if slug is not None:
            grouped.setdefault(slug, []).append((row, float(score)))

    schemes = []
    omitted_passages = False
    for slug, candidates in grouped.items():
        passages_per_scheme = discovery_config["passages_per_scheme"]
        omitted_passages = omitted_passages or len(candidates) > passages_per_scheme
        best_passages = candidates[:passages_per_scheme]
        passages = []
        sections = []
        for row, score in best_passages:
            chunk = chunks[row]
            passages.append({
                "id": chunk["id"],
                "text": chunk["text"],
                "section": chunk["section"],
                "score": score,
                "url": chunk["url"],
                "retrieved": chunk["retrieved"],
                "slug": slug,
                "scheme": chunk["scheme"],
                "state": chunk.get("state"),
                "level": chunk.get("level"),
            })
            if chunk["section"] not in sections:
                sections.append(chunk["section"])

        best_row, best_score = best_passages[0]
        best_chunk = chunks[best_row]
        schemes.append(DiscoveredScheme(
            slug=slug,
            scheme=best_chunk["scheme"],
            state=best_chunk.get("state"),
            level=best_chunk.get("level"),
            score=best_score,
            passages=passages,
            sections=sections,
            url=best_chunk["url"],
            retrieved=best_chunk["retrieved"],
        ))

    eligible_scheme_count = len(schemes)
    if seed:
        schemes.sort(
            key=lambda scheme: (
                scheme.slug not in seed,
                -scheme.score,
                scheme.slug,
            )
        )
    else:
        schemes.sort(key=lambda scheme: (-scheme.score, scheme.slug))
    schemes = schemes[:discovery_config["max_schemes"]]
    return DiscoveryResult(
        query=question,
        schemes=schemes,
        eligible_scheme_count=eligible_scheme_count,
        scope_source=source,
        truncated=(
            eligible_scheme_count > len(schemes) or omitted_passages
        ),
    )
