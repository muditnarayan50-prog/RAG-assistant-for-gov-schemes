"""Tests for dense scheme discovery over synthetic FAISS artifacts."""
import faiss
import numpy as np
import pytest

from discover import discover_schemes


class FakeModel:
    """Avoid loading an external embedding model while exercising embed_query."""

    def encode(self, texts, convert_to_numpy=True, normalize_embeddings=True):
        assert texts == ["student assistance"]
        vector = np.asarray([1.0, 0.0], dtype=np.float32)
        if normalize_embeddings:
            vector = vector / np.linalg.norm(vector)
        return vector.reshape(1, -1)


def _chunk(slug, row, section="Benefits", **overrides):
    chunk = {
        "id": f"{slug}::{row}",
        "text": f"{slug} {section} passage {row}",
        "scheme": slug.replace("-", " ").title(),
        "slug": slug,
        "section": section,
        "url": f"https://example.test/{slug}",
        "retrieved": "2026-12-03",
        "level": "Central",
        "state": None,
    }
    chunk.update(overrides)
    return chunk


def _config(**overrides):
    discovery = {
        "candidate_passages": 20,
        "max_schemes": 10,
        "passages_per_scheme": 2,
        "min_schemes": 0,
    }
    discovery.update(overrides)
    return {
        "embedding": {"normalize_embeddings": True},
        "retrieval": {
            "scoped_dense_strategy": "exact",
            "discovery": discovery,
        },
    }


def _discover(chunks, vectors, *, allowed_slugs=None, config=None, **kwargs):
    index = faiss.IndexFlatIP(2)
    index.add(np.asarray(vectors, dtype=np.float32))
    return discover_schemes(
        "student assistance",
        allowed_slugs=allowed_slugs,
        index=index,
        chunks=chunks,
        model=FakeModel(),
        config=config or _config(),
        **kwargs,
    )


def test_high_scoring_scheme_cannot_crowd_out_other_schemes():
    chunks = [
        _chunk("dominant", 0), _chunk("dominant", 1),
        _chunk("dominant", 2), _chunk("second", 0), _chunk("third", 0),
    ]
    result = _discover(
        chunks, [[0.99, 0], [0.98, 0], [0.97, 0], [0.80, 0], [0.70, 0]]
    )

    assert [scheme.slug for scheme in result.schemes] == [
        "dominant", "second", "third"
    ]
    assert [len(scheme.passages) for scheme in result.schemes] == [2, 1, 1]
    assert result.eligible_scheme_count == 3
    assert result.truncated is True


def test_scheme_and_passage_limits_and_best_scores_are_enforced():
    chunks = [
        _chunk("alpha", 0), _chunk("alpha", 1), _chunk("beta", 0),
        _chunk("gamma", 0),
    ]
    result = _discover(
        chunks,
        [[0.75, 0], [0.95, 0], [0.85, 0], [0.65, 0]],
        config=_config(max_schemes=2, passages_per_scheme=1),
    )

    assert [scheme.slug for scheme in result.schemes] == ["alpha", "beta"]
    assert result.schemes[0].score == pytest.approx(0.95)
    assert [p["id"] for p in result.schemes[0].passages] == ["alpha::1"]
    assert result.schemes[1].score == pytest.approx(0.85)
    assert result.eligible_scheme_count == 3
    assert result.truncated is True


def test_scope_is_applied_before_candidate_limit_and_empty_scope_is_empty():
    chunks = [
        _chunk("outside", 0), _chunk("outside", 1), _chunk("inside", 0),
    ]
    result = _discover(
        chunks,
        [[0.99, 0], [0.98, 0], [0.60, 0]],
        allowed_slugs={"inside"},
        config=_config(candidate_passages=1),
    )
    empty = _discover(chunks, [[0.99, 0], [0.98, 0], [0.60, 0]], allowed_slugs=set())

    assert [scheme.slug for scheme in result.schemes] == ["inside"]
    assert result.scope_source == "reviewed_tags"
    assert empty.schemes == []
    assert empty.eligible_scheme_count == 0
    assert empty.scope_source == "reviewed_tags"
    assert empty.truncated is False


def test_equal_scheme_scores_are_ordered_by_slug():
    result = _discover(
        [_chunk("zulu", 0), _chunk("alpha", 0)],
        [[0.8, 0], [0.8, 0]],
        allowed_slugs={"zulu", "alpha"},
        scope_source="explicit",
    )

    assert [scheme.slug for scheme in result.schemes] == ["alpha", "zulu"]
    assert result.scope_source == "explicit"


def test_metadata_and_unique_sections_follow_best_passage_order():
    chunks = [
        _chunk("alpha", 0, "Eligibility", level="State", state="Bihar"),
        _chunk("alpha", 1, "Benefits", level="State", state="Bihar"),
        _chunk("alpha", 2, "Eligibility", level="State", state="Bihar"),
    ]
    result = _discover(chunks, [[0.90, 0], [0.80, 0], [0.70, 0]])
    scheme = result.schemes[0]

    assert scheme.slug == "alpha"
    assert scheme.scheme == "Alpha"
    assert scheme.state == "Bihar"
    assert scheme.level == "State"
    assert scheme.url == "https://example.test/alpha"
    assert scheme.retrieved == "2026-12-03"
    assert scheme.sections == ["Eligibility", "Benefits"]
    assert scheme.passages[0] == {
        "id": "alpha::0",
        "text": "alpha Eligibility passage 0",
        "section": "Eligibility",
        "score": pytest.approx(0.90),
        "url": "https://example.test/alpha",
        "retrieved": "2026-12-03",
        "slug": "alpha",
        "scheme": "Alpha",
        "state": "Bihar",
        "level": "State",
    }


def test_global_discovery_returns_multiple_schemes_without_truncating_when_all_fit():
    result = _discover(
        [_chunk("alpha", 0), _chunk("beta", 0)], [[0.9, 0], [0.8, 0]]
    )

    assert [scheme.slug for scheme in result.schemes] == ["alpha", "beta"]
    assert result.eligible_scheme_count == 2
    assert result.scope_source == "global"
    assert result.truncated is False


def test_seed_slugs_are_included_before_global_fill():
    chunks = [
        _chunk("global-a", 0),
        _chunk("global-b", 0),
        _chunk("seed", 0),
    ]
    result = _discover(
        chunks,
        [[0.99, 0], [0.98, 0], [0.10, 0]],
        config=_config(candidate_passages=2, max_schemes=2),
        seed_slugs={"seed"},
    )

    assert [scheme.slug for scheme in result.schemes] == ["seed", "global-a"]
    assert result.scope_source == "reviewed_tags+global"
    assert result.eligible_scheme_count == 3
    assert result.truncated is True
