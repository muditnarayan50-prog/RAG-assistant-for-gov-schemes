"""
Retrieve top-k chunks for a query using FAISS index.
"""
import re
import sqlite3
import sys
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional, Set

import faiss
import numpy as np
import yaml
from sentence_transformers import SentenceTransformer

from build_lexical_index import check_lexical_index
from rerank import Reranker, CrossEncoderReranker, rerank_with_fallback
from retrieval_artifacts import load_validated_index
from retrieval_ranking import (
    detect_section_intent,
    diversify_by_scheme,
    prioritize_by_section,
)


# Caches are keyed by configuration and artifact paths. A single module-level
# index/model would silently reuse the wrong project when config_path changes.
_config_cache: Dict[str, Dict[str, Any]] = {}
_index_cache: Dict[Tuple[str, str, str, str], Tuple[faiss.Index, List[Dict[str, Any]], Dict[str, Any]]] = {}
_model_cache: Dict[Tuple[str, str, str, Optional[int]], SentenceTransformer] = {}
_lexical_cache: set[Tuple[str, str, str]] = set()
_reranker_cache: Dict[Tuple[str, str, str], Reranker] = {}


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def clear_caches() -> None:
    """Clear cached configuration, indexes, models, and lexical checks."""
    _config_cache.clear()
    _index_cache.clear()
    _model_cache.clear()
    _lexical_cache.clear()
    _reranker_cache.clear()


def _config_key(config_path: str) -> str:
    return str(Path(config_path).resolve())


def _get_config(config_path: str) -> Dict[str, Any]:
    """Get configuration for one resolved config path."""
    key = _config_key(config_path)
    if key not in _config_cache:
        _config_cache[key] = load_config(config_path)
    return _config_cache[key]


def _get_model(
    config: Dict[str, Any],
    config_path: str,
    max_seq_length: Optional[int],
) -> SentenceTransformer:
    """Get or create an embedding model with its build-time token limit."""
    model_config = config["embedding"]
    key = (
        _config_key(config_path),
        str(model_config["model_name"]),
        str(model_config["device"]),
        int(max_seq_length) if max_seq_length is not None else None,
    )
    if key not in _model_cache:
        model = SentenceTransformer(
            model_config["model_name"],
            device=model_config["device"],
        )
        if max_seq_length is not None:
            model.max_seq_length = int(max_seq_length)
        _model_cache[key] = model
    return _model_cache[key]


def _get_cached_index_chunks(
    config: Dict[str, Any],
    config_path: str,
) -> Tuple[faiss.Index, List[Dict[str, Any]], Dict[str, Any]]:
    """Get validated index artifacts for one configuration."""
    index_path = Path(config["index"]["index_path"])
    chunks_path = Path(config["index"]["chunks_path"])
    build_info_path = Path(
        config["index"].get("build_info_path", index_path.with_name("build_info.json"))
    )
    key = (
        _config_key(config_path),
        str(index_path.resolve()),
        str(chunks_path.resolve()),
        str(build_info_path.resolve()),
    )
    if key not in _index_cache:
        _index_cache[key] = load_validated_index(config)
    return _index_cache[key]


def embed_query(query: str, model: SentenceTransformer, normalize: bool = True) -> np.ndarray:
    """Embed a single query."""
    embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=normalize,
    )
    return embedding.astype(np.float32)


def rank_scoped_dense(
    query_embedding: np.ndarray,
    index: faiss.Index,
    chunks: List[Dict[str, Any]],
    allowed_slugs: Optional[Set[str]],
    candidate_limit: int,
    strategy: str,
) -> List[Tuple[int, float]]:
    """Rank eligible FAISS rows without first applying a global cutoff."""
    if index.ntotal != len(chunks):
        raise ValueError(
            f"FAISS row count {index.ntotal} does not match chunk count {len(chunks)}"
        )
    if candidate_limit < 1:
        return []
    if allowed_slugs is not None and not allowed_slugs:
        return []

    eligible_rows = [
        row for row, chunk in enumerate(chunks)
        if allowed_slugs is None or chunk.get("slug") in allowed_slugs
    ]
    if not eligible_rows:
        return []

    limit = min(candidate_limit, len(eligible_rows))
    if strategy == "exact":
        eligible_vectors = index.reconstruct_batch(
            np.asarray(eligible_rows, dtype=np.int64)
        )
        scores = np.asarray(eligible_vectors, dtype=np.float32) @ query_embedding[0]
        order = sorted(
            range(len(eligible_rows)),
            key=lambda position: (-float(scores[position]), eligible_rows[position]),
        )[:limit]
        return [
            (eligible_rows[position], float(scores[position]))
            for position in order
        ]

    if strategy == "faiss_selector":
        selector = faiss.IDSelectorBatch(
            np.asarray(eligible_rows, dtype=np.int64)
        )
        params = faiss.SearchParameters()
        params.sel = selector
        scores, indices = index.search(query_embedding, limit, params=params)
        return [
            (int(row), float(score))
            for score, row in zip(scores[0], indices[0])
            if row != -1
        ]

    if strategy == "lazy_scope_index":
        eligible_vectors = index.reconstruct_batch(
            np.asarray(eligible_rows, dtype=np.int64)
        )
        scope_index = faiss.IndexFlatIP(index.d)
        scope_index.add(np.asarray(eligible_vectors, dtype=np.float32))
        scores, indices = scope_index.search(query_embedding, limit)
        return [
            (eligible_rows[int(row)], float(score))
            for score, row in zip(scores[0], indices[0])
            if row != -1
        ]

    raise ValueError(f"Unknown scoped dense retrieval strategy: {strategy!r}")


def _dense_ranked(
    query_embedding: np.ndarray,
    index: faiss.Index,
    chunks: List[Dict[str, Any]],
    slug_filter: Optional[Set[str]],
    candidate_limit: int,
    strategy: str,
) -> List[Tuple[int, float]]:
    """Return dense candidates from the requested scope."""
    if candidate_limit < 1:
        return []
    if slug_filter is not None:
        return rank_scoped_dense(
            query_embedding,
            index,
            chunks,
            slug_filter,
            candidate_limit,
            strategy,
        )

    search_k = min(len(chunks), candidate_limit)
    scores, indices = index.search(query_embedding, search_k)
    return [
        (int(row), float(score))
        for score, row in zip(scores[0], indices[0])
        if row != -1
    ]


def _lexical_match_query(question: str) -> str:
    """Turn arbitrary user text into a safe FTS5 OR query."""
    terms = re.findall(r"\w+", question, flags=re.UNICODE)
    return " OR ".join(f'"{term}"' for term in terms)


def search_lexical(
    question: str,
    db_path: str | Path,
    allowed_slugs: Optional[Set[str]],
    candidate_limit: int,
) -> List[Dict[str, Any]]:
    """Return scope-filtered BM25 lexical candidates from the FTS5 sidecar."""
    if candidate_limit < 1:
        return []
    if allowed_slugs is not None and not allowed_slugs:
        return []
    match_query = _lexical_match_query(question)
    if not match_query:
        return []

    database = Path(db_path)
    if not database.exists():
        raise FileNotFoundError(f"Lexical sidecar not found: {database}")

    base_sql = """
        SELECT rowid, chunk_id, slug, section, bm25(chunks_fts) AS lexical_score
        FROM chunks_fts
        WHERE chunks_fts MATCH ?
    """
    connection = sqlite3.connect(
        f"{database.resolve().as_uri()}?mode=ro", uri=True
    )
    try:
        if allowed_slugs is None:
            sql = base_sql + " ORDER BY lexical_score ASC, rowid ASC LIMIT ?"
            parameters: Tuple[Any, ...] = (match_query, candidate_limit)
        elif len(allowed_slugs) <= 500:
            placeholders = ",".join("?" for _ in allowed_slugs)
            sql = (
                base_sql
                + f" AND slug IN ({placeholders})"
                + " ORDER BY lexical_score ASC, rowid ASC LIMIT ?"
            )
            parameters = (match_query, *sorted(allowed_slugs), candidate_limit)
        else:
            connection.execute(
                "CREATE TEMP TABLE IF NOT EXISTS allowed_scope ("
                "slug TEXT PRIMARY KEY)"
            )
            connection.execute("DELETE FROM allowed_scope")
            connection.executemany(
                "INSERT OR IGNORE INTO allowed_scope(slug) VALUES (?)",
                ((slug,) for slug in sorted(allowed_slugs)),
            )
            sql = (
                base_sql
                + " AND slug IN (SELECT slug FROM allowed_scope)"
                + " ORDER BY lexical_score ASC, rowid ASC LIMIT ?"
            )
            parameters = (match_query, candidate_limit)

        rows = connection.execute(sql, parameters).fetchall()
    finally:
        connection.close()

    return [
        {
            "id": chunk_id,
            "row_id": int(row_id),
            "slug": slug,
            "section": section,
            "lexical_score": float(lexical_score),
        }
        for row_id, chunk_id, slug, section, lexical_score in rows
    ]


def fuse_rrf(
    dense_hits: List[Dict[str, Any]],
    lexical_hits: List[Dict[str, Any]],
    rrf_constant: int,
    limit: int,
) -> List[Dict[str, Any]]:
    """Fuse dense and lexical rankings with equal-weight RRF."""
    if rrf_constant < 0:
        raise ValueError("rrf_constant must be non-negative")
    if limit < 1:
        return []

    combined: Dict[str, Dict[str, Any]] = {}

    def add_source(hits: List[Dict[str, Any]], source: str) -> None:
        seen: set[str] = set()
        for rank, hit in enumerate(hits, start=1):
            chunk_id = hit["id"]
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            entry = combined.setdefault(chunk_id, {"id": chunk_id})
            for key, value in hit.items():
                entry.setdefault(key, value)
            entry[f"{source}_rank"] = rank
            entry["rrf_score"] = entry.get("rrf_score", 0.0) + 1.0 / (
                rrf_constant + rank
            )

    add_source(dense_hits, "dense")
    add_source(lexical_hits, "lexical")
    ordered = sorted(
        combined.values(),
        key=lambda item: (-float(item["rrf_score"]), item["id"]),
    )
    return ordered[:limit]


def _get_reranker(
    config_path: str,
    model_name: str,
    device: str,
) -> Reranker:
    """Get a lazily loaded reranker for one model/device configuration."""
    key = (_config_key(config_path), model_name, device)
    if key not in _reranker_cache:
        _reranker_cache[key] = CrossEncoderReranker(model_name, device)
    return _reranker_cache[key]


def _ensure_lexical_index(config: Dict[str, Any], config_path: str) -> Path:
    """Validate the lexical sidecar once per configuration/artifact version."""
    chunks_path = Path(config["index"]["chunks_path"])
    db_path = Path(
        config["retrieval"].get(
            "lexical_index_path", "data/index/lexical.sqlite3"
        )
    )
    key = (
        _config_key(config_path),
        str(chunks_path.resolve()),
        str(db_path.resolve()),
        chunks_path.stat().st_mtime_ns if chunks_path.exists() else None,
        db_path.stat().st_mtime_ns if db_path.exists() else None,
    )
    if key not in _lexical_cache:
        check_lexical_index(chunks_path, db_path)
        _lexical_cache.add(key)
    return db_path


def _prioritize_broad_sections(
    question: str,
    candidates: List[Dict[str, Any]],
    retrieval_config: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Apply optional intent ordering before broad-query diversification."""
    section_config = retrieval_config.get("section_priority", {})
    if not section_config.get("enabled", False):
        return candidates
    intent = detect_section_intent(question)
    if intent is None:
        return candidates
    return prioritize_by_section(
        candidates, section_config.get(intent, [])
    )


def retrieve(
    question: str,
    k: Optional[int] = None,
    config_path: str = "config.yaml",
    slug_filter: Optional[Set[str]] = None,
    mode: Optional[str] = None,
    rerank: Optional[bool] = None,
    diversify: Optional[bool] = None,
    section_aware: Optional[bool] = None,
) -> Tuple[List[Dict[str, Any]], float]:
    """
    Retrieve top-k chunks for a question.
    
    Args:
        question: User question
        k: Number of chunks to retrieve (default from config)
        config_path: Path to config.yaml
        slug_filter: Optional set of scheme slugs to restrict retrieval to
        mode: Optional evaluation override: dense, lexical, or hybrid
        rerank: Optional per-query reranker override; None uses config default
        diversify: Optional per-query diversification request. The retrieval
                   diversify config must also allow it (default true).
        section_aware: Optional request for configured section priority. False
                       disables it; omitted preserves legacy diversified calls.
    
    Returns:
        Tuple of (results, best_score) where each result dict contains:
        text, scheme, slug, section, url, retrieved, score, level, state
    """
    config = _get_config(config_path)
    top_k = k if k is not None else config["retrieval"]["top_k"]
    if top_k < 1:
        return [], 0.0
    retrieval_config = config["retrieval"]
    score_threshold = retrieval_config["score_threshold"]
    normalize = config["embedding"]["normalize_embeddings"]
    selected_mode = mode or retrieval_config.get("mode", "dense")

    index, chunks, build_info = _get_cached_index_chunks(config, config_path)

    if selected_mode == "lexical":
        lexical_path = _ensure_lexical_index(config, config_path)
        lexical_hits = search_lexical(
            question, lexical_path, slug_filter, top_k
        )
        lexical_results = []
        for hit in lexical_hits:
            chunk = chunks[int(hit["row_id"])]
            lexical_results.append({
                "id": chunk["id"],
                "text": chunk["text"],
                "scheme": chunk["scheme"],
                "slug": chunk["slug"],
                "section": chunk["section"],
                "level": chunk.get("level"),
                "state": chunk.get("state"),
                "url": chunk["url"],
                "retrieved": chunk["retrieved"],
                "score": float(hit["lexical_score"]),
                "lexical_score": float(hit["lexical_score"]),
            })
        # BM25 scores are not cosine scores; do not use them for answer gating.
        return lexical_results, 0.0

    model = _get_model(config, config_path, build_info.get("max_seq_length"))

    # Embed query
    query_embedding = embed_query(question, model, normalize)

    strategy = retrieval_config.get("scoped_dense_strategy", "faiss_selector")

    if selected_mode == "dense":
        reranker_config = retrieval_config.get("reranker", {})
        rerank_requested = True if rerank is None else rerank
        use_reranker = bool(
            reranker_config.get("enabled", False) and rerank_requested
        )
        # Broad ranking features are requested by the caller and independently
        # gated by configuration; both default to disabled at the call site.
        diversify_requested = bool(
            diversify and retrieval_config.get("diversify", True)
        )
        section_aware_requested = bool(
            diversify if section_aware is None else section_aware
        )
        if diversify_requested or section_aware_requested:
            # Ranking features need a pool beyond top-k to surface eligible
            # schemes or matching sections otherwise absent from that cutoff.
            candidate_limit = max(
                top_k, int(retrieval_config.get("dense_candidates", 40))
            )
        elif use_reranker:
            candidate_limit = max(
                top_k, int(retrieval_config.get("final_candidates", 30))
            )
        else:
            candidate_limit = top_k

        ranked = _dense_ranked(
            query_embedding, index, chunks, slug_filter, candidate_limit, strategy
        )
        candidates = []
        for idx, score in ranked:
            chunk = chunks[idx]
            candidates.append({
                "id": chunk["id"],
                "row_id": idx,
                "text": chunk["text"],
                "slug": chunk["slug"],
                "section": chunk["section"],
                "dense_score": float(score),
            })

        reranker_status = None
        if use_reranker:
            reranker = _get_reranker(
                config_path,
                str(reranker_config["model_name"]),
                str(reranker_config.get("device", "cpu")),
            )
            candidates, reranker_status = rerank_with_fallback(
                question,
                candidates,
                reranker,
                int(reranker_config.get("batch_size", 8)),
            )

        # Section ordering and scheme diversification are independent switches.
        if section_aware_requested:
            candidates = _prioritize_broad_sections(
                question, candidates, retrieval_config
            )
        if diversify_requested:
            candidates = diversify_by_scheme(candidates)

        results = []
        best_score: Optional[float] = None
        for item in candidates:
            score = float(item["dense_score"])
            if score < score_threshold:
                continue
            chunk = chunks[int(item["row_id"])]
            result = {
                "id": chunk["id"],
                "text": chunk["text"],
                "scheme": chunk["scheme"],
                "slug": chunk["slug"],
                "section": chunk["section"],
                "level": chunk.get("level"),
                "state": chunk.get("state"),
                "url": chunk["url"],
                "retrieved": chunk["retrieved"],
                "score": score,
            }
            if "rerank_score" in item:
                result["rerank_score"] = float(item["rerank_score"])
            if reranker_status is not None:
                result["reranker_status"] = reranker_status["reranker_status"]
            results.append(result)
            best_score = score if best_score is None else max(best_score, score)
            if len(results) >= top_k:
                break
        return results, best_score if best_score is not None else 0.0

    if selected_mode != "hybrid":
        raise ValueError(f"Unknown retrieval mode: {selected_mode!r}")
    if retrieval_config.get("fusion", "rrf") != "rrf":
        raise ValueError("Only reciprocal rank fusion (rrf) is supported")

    dense_candidates = int(retrieval_config.get("dense_candidates", 40))
    lexical_candidates = int(retrieval_config.get("lexical_candidates", 40))
    final_candidates = int(retrieval_config.get("final_candidates", 30))
    rrf_constant = int(retrieval_config.get("rrf_constant", 60))

    dense_ranked = _dense_ranked(
        query_embedding,
        index,
        chunks,
        slug_filter,
        dense_candidates,
        strategy,
    )
    dense_hits = [
        {
            "id": chunks[row]["id"],
            "row_id": row,
            "slug": chunks[row]["slug"],
            "section": chunks[row]["section"],
            "dense_score": score,
        }
        for row, score in dense_ranked
    ]
    lexical_path = _ensure_lexical_index(config, config_path)
    lexical_hits = search_lexical(
        question, lexical_path, slug_filter, lexical_candidates
    )
    fused = fuse_rrf(
        dense_hits, lexical_hits, rrf_constant, final_candidates
    )

    # Lexical-only candidates still need a dense cosine score so the D05
    # threshold remains a dense evidence gate.
    missing_dense = [item for item in fused if "dense_score" not in item]
    if missing_dense:
        vectors = index.reconstruct_batch(
            np.asarray(
                [int(item["row_id"]) for item in missing_dense],
                dtype=np.int64,
            )
        )
        for item, vector in zip(missing_dense, vectors):
            item["dense_score"] = float(
                np.asarray(vector, dtype=np.float32) @ query_embedding[0]
            )

    # Rerankers need passage text; fused hits otherwise carry only IDs/scores.
    for item in fused:
        chunk = chunks[int(item["row_id"])]
        item.setdefault("text", chunk["text"])

    reranker_status = None
    reranker_config = retrieval_config.get("reranker", {})
    rerank_requested = True if rerank is None else rerank
    if reranker_config.get("enabled", False) and rerank_requested:
        reranker = _get_reranker(
            config_path,
            str(reranker_config["model_name"]),
            str(reranker_config.get("device", "cpu")),
        )
        fused, reranker_status = rerank_with_fallback(
            question,
            fused,
            reranker,
            int(reranker_config.get("batch_size", 8)),
        )

    # Section ordering and scheme diversification are independent switches.
    diversify_requested = bool(
        diversify and retrieval_config.get("diversify", True)
    )
    section_aware_requested = bool(
        diversify if section_aware is None else section_aware
    )
    if section_aware_requested:
        fused = _prioritize_broad_sections(
            question, fused, retrieval_config
        )
    if diversify_requested:
        fused = diversify_by_scheme(fused)

    results = []
    best_score: Optional[float] = None
    for item in fused:
        score = float(item["dense_score"])
        if score < score_threshold:
            continue
        chunk = chunks[int(item["row_id"])]
        result = {
            "id": chunk["id"],
            "text": chunk["text"],
            "scheme": chunk["scheme"],
            "slug": chunk["slug"],
            "section": chunk["section"],
            "level": chunk.get("level"),
            "state": chunk.get("state"),
            "url": chunk["url"],
            "retrieved": chunk["retrieved"],
            "score": score,
            "rrf_score": float(item["rrf_score"]),
        }
        for optional_key in (
            "dense_rank", "lexical_rank", "lexical_score",
            "rerank_score", "reranker_status",
        ):
            if optional_key in item:
                result[optional_key] = item[optional_key]
        if reranker_status is not None and "reranker_status" not in result:
            result["reranker_status"] = reranker_status["reranker_status"]
        results.append(result)
        best_score = score if best_score is None else max(best_score, score)
        if len(results) >= top_k:
            break

    return results, best_score if best_score is not None else 0.0


if __name__ == "__main__":
    # Enable UTF-8 output on Windows
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="strict")
    
    test_questions = [
        "What is the eligibility for the post matric scholarship?",
        "छात्रवृत्ति के लिए कौन आवेदन कर सकता है?",
        "What is the price of a cricket bat in Mumbai?",
    ]
    
    for q in test_questions:
        print(f"\n{'='*60}")
        print(f"Question: {q}")
        print(f"{'='*60}")
        
        results, best_score = retrieve(q)
        print(f"Best score: {best_score:.4f}")
        print(f"Retrieved {len(results)} chunks")
        
        if results:
            print("\nTop 3 results:")
            for i, r in enumerate(results[:3], 1):
                print(f"  {i}. {r['scheme']} | {r['section']} | score={r['score']:.4f}")
        else:
            print("  (no results above threshold)")
