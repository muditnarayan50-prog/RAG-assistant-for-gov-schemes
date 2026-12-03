"""Optional multilingual cross-encoder reranking for scoped candidates."""
from __future__ import annotations

from typing import Any, Protocol, Sequence


class Reranker(Protocol):
    """Minimal reranker interface used by retrieval and tests."""

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> Sequence[float]:
        """Return one relevance score per query/passage pair."""


class CrossEncoderReranker:
    """Lazy Sentence Transformers cross-encoder wrapper."""

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, device=self.device)
        return self._model

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        model = self._load()
        scores = model.predict(list(pairs), show_progress_bar=False)
        return [float(score) for score in scores]


def rerank_candidates(
    question: str,
    candidates: Sequence[dict[str, Any]],
    reranker: Reranker,
    batch_size: int,
) -> list[dict[str, Any]]:
    """Rerank deduplicated candidates while preserving their metadata."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    unique_candidates: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for candidate in candidates:
        chunk_id = str(candidate.get("id", ""))
        if chunk_id in seen_ids:
            continue
        seen_ids.add(chunk_id)
        unique_candidates.append(dict(candidate))
    if not unique_candidates:
        return []

    scored: list[dict[str, Any]] = []
    for start in range(0, len(unique_candidates), batch_size):
        batch = unique_candidates[start:start + batch_size]
        pairs = [
            (question, str(candidate.get("text", ""))) for candidate in batch
        ]
        scores = list(reranker.score_pairs(pairs))
        if len(scores) != len(batch):
            raise ValueError(
                f"Reranker returned {len(scores)} scores for {len(batch)} pairs"
            )
        for candidate, score in zip(batch, scores):
            item = dict(candidate)
            item["rerank_score"] = float(score)
            scored.append(item)

    return sorted(
        scored,
        key=lambda item: (-float(item["rerank_score"]), str(item.get("id", ""))),
    )


def rerank_with_fallback(
    question: str,
    candidates: Sequence[dict[str, Any]],
    reranker: Reranker,
    batch_size: int,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Rerank or return the original order with an explicit failure status."""
    try:
        results = rerank_candidates(question, candidates, reranker, batch_size)
        status = {"reranker_status": "ok"}
    except Exception as error:
        results = [dict(candidate) for candidate in candidates]
        status = {
            "reranker_status": "failed",
            "reranker_error": f"{type(error).__name__}: {error}",
        }

    for result in results:
        result.update(status)
    return results, status