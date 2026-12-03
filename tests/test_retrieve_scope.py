"""Correctness tests for scope-before-ranking dense strategies."""
import numpy as np
import pytest

from conftest import write_artifact_set


def _normalized(vector):
    vector = np.asarray(vector, dtype=np.float32)
    return vector / np.linalg.norm(vector)


def test_all_strategies_find_relevant_chunk_below_global_top_32():
    import faiss
    from retrieve import rank_scoped_dense

    chunks = []
    vectors = []
    for row in range(39):
        chunks.append({"id": f"other::{row}", "slug": "other"})
        vectors.append(_normalized([0.9 - row * 0.001, 0.1]))
    chunks.append({"id": "target::0", "slug": "target"})
    vectors.append(_normalized([0.5, 0.8]))

    index = faiss.IndexFlatIP(2)
    index.add(np.asarray(vectors, dtype=np.float32))
    query = np.asarray([_normalized([1.0, 0.0])], dtype=np.float32)

    expected_score = float(vectors[-1] @ query[0])
    for strategy in ("exact", "faiss_selector", "lazy_scope_index"):
        ranked = rank_scoped_dense(
            query,
            index,
            chunks,
            allowed_slugs={"target"},
            candidate_limit=8,
            strategy=strategy,
        )
        assert ranked == [(39, pytest.approx(expected_score))], strategy


def test_strategies_match_bruteforce_eligible_ranking():
    import faiss
    from retrieve import rank_scoped_dense

    rng = np.random.default_rng(42)
    vectors = rng.normal(size=(20, 4)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    chunks = [
        {"id": f"{slug}::{row}", "slug": slug}
        for row, slug in enumerate(["a", "b"] * 10)
    ]
    index = faiss.IndexFlatIP(4)
    index.add(vectors)
    query = _normalized([1.0, 0.5, -0.25, 0.75]).reshape(1, -1)
    eligible = {
        row for row, chunk in enumerate(chunks) if chunk["slug"] == "a"
    }
    expected_scores = vectors @ query[0]
    expected = sorted(
        ((row, float(expected_scores[row])) for row in eligible),
        key=lambda item: (-item[1], item[0]),
    )[:6]

    for strategy in ("exact", "faiss_selector", "lazy_scope_index"):
        ranked = rank_scoped_dense(
            query,
            index,
            chunks,
            allowed_slugs={"a"},
            candidate_limit=6,
            strategy=strategy,
        )
        assert [row for row, _ in ranked] == [row for row, _ in expected]
        assert [score for _, score in ranked] == pytest.approx(
            [score for _, score in expected]
        )


def test_empty_scope_is_not_global_and_unknown_strategy_fails():
    import faiss
    from retrieve import rank_scoped_dense

    index = faiss.IndexFlatIP(2)
    index.add(np.array([[1.0, 0.0]], dtype=np.float32))
    chunks = [{"id": "alpha::0", "slug": "alpha"}]
    query = np.array([[1.0, 0.0]], dtype=np.float32)

    assert rank_scoped_dense(query, index, chunks, set(), 5, "exact") == []
    with pytest.raises(ValueError, match="strategy"):
        rank_scoped_dense(query, index, chunks, None, 5, "unknown")


def test_retrieve_uses_scope_before_global_cutoff(monkeypatch):
    import faiss
    import retrieve

    chunks = []
    vectors = []
    for row in range(39):
        chunks.append({
            "id": f"other::{row}", "text": "other", "scheme": "Other",
            "slug": "other", "section": "Benefits",
            "url": "https://example.test/other", "retrieved": "2026-12-03",
        })
        vectors.append(_normalized([0.9 - row * 0.001, 0.1]))
    chunks.append({
        "id": "target::0", "text": "target", "scheme": "Target",
        "slug": "target", "section": "Benefits",
        "url": "https://example.test/target", "retrieved": "2026-12-03",
    })
    vectors.append(_normalized([0.5, 0.8]))
    index = faiss.IndexFlatIP(2)
    index.add(np.asarray(vectors, dtype=np.float32))

    class FakeModel:
        def encode(self, texts, convert_to_numpy=True, normalize_embeddings=True):
            return np.asarray([_normalized([1.0, 0.0])], dtype=np.float32)

    monkeypatch.setattr(
        retrieve,
        "_get_config",
        lambda path: {
            "embedding": {"normalize_embeddings": True},
            "retrieval": {"top_k": 8, "score_threshold": 0.0},
        },
    )
    monkeypatch.setattr(
        retrieve,
        "_get_cached_index_chunks",
        lambda config, config_path: (index, chunks, {"max_seq_length": 512}),
    )
    monkeypatch.setattr(
        retrieve, "_get_model", lambda config, config_path, max_seq_length: FakeModel()
    )

    results, best_score = retrieve.retrieve(
        "question", config_path="unused.yaml", slug_filter={"target"}
    )
    empty_results, empty_score = retrieve.retrieve(
        "question", config_path="unused.yaml", slug_filter=set()
    )

    assert [result["id"] for result in results] == ["target::0"]
    assert best_score > 0.0
    assert empty_results == []
    assert empty_score == 0.0