"""Unit tests for reranker batching, ordering, and failure fallback."""
import pytest

from rerank import rerank_candidates, rerank_with_fallback


class FakeReranker:
    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def score_pairs(self, pairs):
        self.calls.append(list(pairs))
        return [self.scores[text] for _, text in pairs]


class FailingReranker:
    def score_pairs(self, pairs):
        raise RuntimeError("model unavailable")


def _candidates():
    return [
        {"id": "a", "text": "A", "slug": "alpha", "score": 0.5},
        {"id": "b", "text": "B", "slug": "alpha", "score": 0.4},
        {"id": "c", "text": "C", "slug": "beta", "score": 0.3},
    ]


def test_rerank_orders_scores_and_preserves_metadata():
    candidates = _candidates()
    original = [dict(candidate) for candidate in candidates]
    reranker = FakeReranker({"A": 0.1, "B": 0.9, "C": 0.5})

    results = rerank_candidates("question", candidates, reranker, batch_size=2)

    assert [result["id"] for result in results] == ["b", "c", "a"]
    assert [result["rerank_score"] for result in results] == [0.9, 0.5, 0.1]
    assert results[0]["slug"] == "alpha"
    assert results[0]["score"] == 0.4
    assert [len(call) for call in reranker.calls] == [2, 1]
    assert candidates == original


def test_rerank_deduplicates_ids_before_scoring():
    candidates = [
        {"id": "a", "text": "A", "slug": "alpha"},
        {"id": "a", "text": "A duplicate", "slug": "alpha"},
        {"id": "b", "text": "B", "slug": "alpha"},
    ]
    reranker = FakeReranker({"A": 0.1, "B": 0.9})

    results = rerank_candidates("question", candidates, reranker, batch_size=8)

    assert [result["id"] for result in results] == ["b", "a"]
    assert len(reranker.calls[0]) == 2


def test_rerank_empty_input_does_not_call_model():
    reranker = FakeReranker({})

    assert rerank_candidates("question", [], reranker, batch_size=8) == []
    assert reranker.calls == []


def test_rerank_rejects_invalid_batch_size():
    with pytest.raises(ValueError, match="batch_size"):
        rerank_candidates("question", _candidates(), FakeReranker({}), 0)


def test_rerank_failure_fallback_preserves_pre_reranker_order():
    candidates = _candidates()

    results, status = rerank_with_fallback(
        "question", candidates, FailingReranker(), batch_size=8
    )

    assert [result["id"] for result in results] == ["a", "b", "c"]
    assert status["reranker_status"] == "failed"
    assert "model unavailable" in status["reranker_error"]
    assert all(result["reranker_status"] == "failed" for result in results)
    assert all("rerank_score" not in result for result in results)