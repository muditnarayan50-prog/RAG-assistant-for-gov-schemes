"""Tests for retrieval ranking helpers including diversify_by_scheme."""
import pytest


def test_diversify_by_scheme_empty_input():
    """Empty input returns empty list."""
    from retrieval_ranking import diversify_by_scheme
    
    result = diversify_by_scheme([])
    assert result == []


def test_diversify_by_scheme_single_scheme_preserves_order():
    """Single scheme candidates maintain original relative order."""
    from retrieval_ranking import diversify_by_scheme
    
    candidates = [
        {"id": "a::1", "slug": "scheme-a", "score": 0.9},
        {"id": "a::2", "slug": "scheme-a", "score": 0.85},
        {"id": "a::3", "slug": "scheme-a", "score": 0.80},
    ]
    
    result = diversify_by_scheme(candidates)
    
    assert [c["id"] for c in result] == ["a::1", "a::2", "a::3"]


def test_diversify_by_scheme_two_schemes():
    """Best from each scheme first, then remaining in original order."""
    from retrieval_ranking import diversify_by_scheme
    
    # A1, A2, A3, B1, B2 -> A1, B1, A2, A3, B2
    candidates = [
        {"id": "A1", "slug": "scheme-a", "score": 0.95},
        {"id": "A2", "slug": "scheme-a", "score": 0.90},
        {"id": "A3", "slug": "scheme-a", "score": 0.85},
        {"id": "B1", "slug": "scheme-b", "score": 0.80},
        {"id": "B2", "slug": "scheme-b", "score": 0.75},
    ]
    
    result = diversify_by_scheme(candidates)
    
    assert [c["id"] for c in result] == ["A1", "B1", "A2", "A3", "B2"]


def test_diversify_by_scheme_multiple_schemes():
    """Schemes appear in order of first appearance, one from each, then repeat."""
    from retrieval_ranking import diversify_by_scheme
    
    # A1, B1, C1, A2, B2, C2, A3 -> A1, B1, C1, A2, B2, C2, A3
    candidates = [
        {"id": "A1", "slug": "a", "score": 0.95},
        {"id": "B1", "slug": "b", "score": 0.90},
        {"id": "C1", "slug": "c", "score": 0.85},
        {"id": "A2", "slug": "a", "score": 0.80},
        {"id": "B2", "slug": "b", "score": 0.75},
        {"id": "C2", "slug": "c", "score": 0.70},
        {"id": "A3", "slug": "a", "score": 0.65},
    ]
    
    result = diversify_by_scheme(candidates)
    
    assert [c["id"] for c in result] == ["A1", "B1", "C1", "A2", "B2", "C2", "A3"]


def test_diversify_by_scheme_preserves_all_metadata():
    """All dict fields are preserved in output."""
    from retrieval_ranking import diversify_by_scheme
    
    candidates = [
        {"id": "a::1", "slug": "a", "score": 0.9, "text": "text", "section": "Benefits"},
        {"id": "b::1", "slug": "b", "score": 0.8, "text": "other", "section": "Eligibility"},
    ]
    
    result = diversify_by_scheme(candidates)
    
    assert result[0] == candidates[0]
    assert result[1] == candidates[1]


def test_diversify_by_scheme_handles_missing_slug():
    """Each missing slug is treated as a unique scheme."""
    from retrieval_ranking import diversify_by_scheme

    candidates = [
        {"id": "unknown1", "slug": None, "score": 0.9},
        {"id": "a1", "slug": "a", "score": 0.8},
        {"id": "unknown2", "slug": None, "score": 0.7},
        {"id": "b1", "slug": "b", "score": 0.6},
    ]

    result = diversify_by_scheme(candidates)

    assert [candidate["id"] for candidate in result] == [
        "unknown1", "a1", "unknown2", "b1"
    ]


def test_diversify_by_scheme_handles_duplicate_ids():
    """Duplicate IDs are deduplicated, keeping first occurrence."""
    from retrieval_ranking import diversify_by_scheme
    
    candidates = [
        {"id": "a1", "slug": "a", "score": 0.9},
        {"id": "b1", "slug": "b", "score": 0.8},
        {"id": "a1", "slug": "a", "score": 0.85},  # duplicate ID
    ]
    
    result = diversify_by_scheme(candidates)
    
    # Should deduplicate by ID
    assert [c["id"] for c in result] == ["a1", "b1"]
    # Should preserve first occurrence's score
    assert result[0]["score"] == 0.9


def test_diversify_by_scheme_is_deterministic():
    """Same input always produces same output."""
    from retrieval_ranking import diversify_by_scheme
    
    candidates = [
        {"id": "A1", "slug": "a", "score": 0.9},
        {"id": "B1", "slug": "b", "score": 0.8},
        {"id": "A2", "slug": "a", "score": 0.7},
    ]
    
    result1 = diversify_by_scheme(candidates)
    result2 = diversify_by_scheme(candidates)
    
    assert result1 == result2


def test_diversify_preserves_original_order_when_false():
    """diversify=False should preserve original order unchanged."""
    import numpy as np
    import faiss
    import retrieve
    
    chunks = [
        {"id": "a1", "slug": "a", "text": "a1", "scheme": "A", "section": "Benefits",
         "url": "https://example.test", "retrieved": "2026-12-03"},
        {"id": "b1", "slug": "b", "text": "b1", "scheme": "B", "section": "Benefits",
         "url": "https://example.test", "retrieved": "2026-12-03"},
        {"id": "a2", "slug": "a", "text": "a2", "scheme": "A", "section": "Eligibility",
         "url": "https://example.test", "retrieved": "2026-12-03"},
    ]
    vectors = np.array([[1.0, 0.0], [0.9, 0.1], [0.8, 0.2]], dtype=np.float32)
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    
    index = faiss.IndexFlatIP(2)
    index.add(vectors)
    
    class FakeModel:
        def encode(self, *args, **kwargs):
            return np.array([[1.0, 0.0]], dtype=np.float32)
    
    # Monkeypatch retrieve internals
    original_get_config = retrieve._get_config
    original_get_cached = retrieve._get_cached_index_chunks
    original_get_model = retrieve._get_model
    
    try:
        retrieve._get_config = lambda path: {
            "embedding": {"normalize_embeddings": True},
            "retrieval": {"top_k": 3, "score_threshold": 0.0, "mode": "dense", "dense_candidates": 40},
        }
        retrieve._get_cached_index_chunks = lambda c, p: (index, chunks, {"max_seq_length": 512})
        retrieve._get_model = lambda c, p, m: FakeModel()
        
        for kwargs in ({"diversify": False}, {}):
            results, _ = retrieve.retrieve(
                "query", config_path="unused.yaml", **kwargs
            )

            # False and omitted/None both preserve score-based order.
            assert [r["id"] for r in results] == ["a1", "b1", "a2"]
    finally:
        retrieve._get_config = original_get_config
        retrieve._get_cached_index_chunks = original_get_cached
        retrieve._get_model = original_get_model


def test_diversify_true_reorders_for_multiple_schemes():
    """diversify=True should reorder to show best from each scheme first."""
    import numpy as np
    import faiss
    import retrieve
    
    # Set up: scheme A has higher scores, scheme B has lower
    # Without diversify: A1, A2, A3, B1, B2
    # With diversify: A1, B1, A2, A3, B2
    chunks = [
        {"id": "a1", "slug": "a", "text": "a1", "scheme": "A", "section": "Benefits",
         "url": "https://example.test", "retrieved": "2026-12-03"},
        {"id": "a2", "slug": "a", "text": "a2", "scheme": "A", "section": "Eligibility",
         "url": "https://example.test", "retrieved": "2026-12-03"},
        {"id": "a3", "slug": "a", "text": "a3", "scheme": "A", "section": "Overview",
         "url": "https://example.test", "retrieved": "2026-12-03"},
        {"id": "b1", "slug": "b", "text": "b1", "scheme": "B", "section": "Benefits",
         "url": "https://example.test", "retrieved": "2026-12-03"},
        {"id": "b2", "slug": "b", "text": "b2", "scheme": "B", "section": "Eligibility",
         "url": "https://example.test", "retrieved": "2026-12-03"},
    ]
    # Vectors: first 3 for scheme a (highest scores), last 2 for scheme b
    base = np.array([
        [1.0, 0.0],   # a1 - highest
        [0.9, 0.1],   # a2
        [0.85, 0.15], # a3
        [0.7, 0.3],   # b1 - lower
        [0.6, 0.4],   # b2 - lowest
    ], dtype=np.float32)
    vectors = base / np.linalg.norm(base, axis=1, keepdims=True)
    
    index = faiss.IndexFlatIP(2)
    index.add(vectors)
    
    class FakeModel:
        def encode(self, *args, **kwargs):
            return np.array([[1.0, 0.0]], dtype=np.float32)
    
    original_get_config = retrieve._get_config
    original_get_cached = retrieve._get_cached_index_chunks
    original_get_model = retrieve._get_model
    
    try:
        retrieve._get_config = lambda path: {
            "embedding": {"normalize_embeddings": True},
            "retrieval": {
                "top_k": 5,
                "score_threshold": 0.0,
                "mode": "dense",
                "dense_candidates": 40,
            },
        }
        retrieve._get_cached_index_chunks = lambda c, p: (index, chunks, {"max_seq_length": 512})
        retrieve._get_model = lambda c, p, m: FakeModel()
        
        results, _ = retrieve.retrieve("query", config_path="unused.yaml", diversify=True)
        
        # First two should be from different schemes
        assert results[0]["id"] == "a1"
        assert results[1]["id"] == "b1"
        # Then remaining in original relative order
        assert results[2]["id"] == "a2"
        assert results[3]["id"] == "a3"
        assert results[4]["id"] == "b2"
    finally:
        retrieve._get_config = original_get_config
        retrieve._get_cached_index_chunks = original_get_cached
        retrieve._get_model = original_get_model


def test_broad_group_retrieval_includes_multiple_schemes_with_diversify():
    """Broad-group question should use diversify=True in retrieve call."""
    from unittest.mock import MagicMock, patch
    from answer import AnswerGenerator
    from resolve import QuestionType, ResolvedQuestion
    
    generator = AnswerGenerator()
    generator.discovery_enabled = False
    generator.llm = MagicMock()
    generator.llm.generate_with_citations.return_value = "Benefit [1]."
    generator.resolver = MagicMock()
    generator.resolver.resolve.return_value = ResolvedQuestion(
        question_type=QuestionType.BROAD_GROUP,
        matched_tags={"beneficiary": ["farmers"]},
    )
    generator.resolver.slugs_for_tags.return_value = {"pm-kisan", "namo-shetkari"}
    
    chunk = {
        "id": "pm-kisan::0",
        "text": "scheme text",
        "scheme": "PM-KISAN",
        "slug": "pm-kisan",
        "section": "Benefits",
        "level": "Central",
        "state": None,
        "url": "https://example.test",
        "retrieved": "2026-12-03",
        "score": 0.9,
    }
    
    with patch("answer.retrieve", return_value=([chunk], 0.9)) as retrieve_mock, \
         patch.object(generator, "_format_context", return_value=("[1] PM-KISAN", [chunk])):
        generator.generate("What schemes are available for farmers?")
    
    # Should pass diversify=True for broad-group questions
    assert retrieve_mock.call_args.kwargs.get("diversify") is True


def test_named_scheme_retrieval_does_not_diversify():
    """Named-scheme question should use diversify=False."""
    from unittest.mock import MagicMock, patch
    from answer import AnswerGenerator
    from resolve import QuestionType, ResolvedQuestion
    
    generator = AnswerGenerator()
    generator.llm = MagicMock()
    generator.llm.generate_with_citations.return_value = "Benefit [1]."
    generator.resolver = MagicMock()
    generator.resolver.resolve.return_value = ResolvedQuestion(
        question_type=QuestionType.NAMED_SCHEME,
        slug="pm-kisan",
    )
    
    chunk = {
        "id": "pm-kisan::0",
        "text": "scheme text",
        "scheme": "PM-KISAN",
        "slug": "pm-kisan",
        "section": "Benefits",
        "level": "Central",
        "state": None,
        "url": "https://example.test",
        "retrieved": "2026-12-03",
        "score": 0.9,
    }
    
    with patch("answer.retrieve", return_value=([chunk], 0.9)) as retrieve_mock, \
         patch.object(generator, "_format_context", return_value=("[1] PM-KISAN", [chunk])):
        generator.generate("What are the benefits of PM-KISAN?")
    
    # Should pass diversify=False for named-scheme questions
    assert retrieve_mock.call_args.kwargs.get("diversify") is False


def test_broad_retrieve_includes_multiple_schemes_with_diversify():
    """A broad synthetic retrieve with one scheme occupying top scores still returns
    another eligible scheme in top results when diversify=True."""
    import numpy as np
    import faiss
    import retrieve
    
    # Setup: Scheme A has the top 10 highest-scoring chunks, Scheme B has lower scores
    # Without diversify: top 8 would be all from scheme A
    # With diversify: first pass takes best from each scheme, so B appears early
    chunks = []
    vectors = []
    
    # 10 chunks from scheme A with highest scores
    for i in range(10):
        chunks.append({
            "id": f"a{i}", "slug": "a", "text": f"a{i}", "scheme": "A",
            "section": f"Section{i}", "url": "https://example.test", "retrieved": "2026-12-03",
        })
        angle = 1.0 - i * 0.01  # decreasing similarity
        vectors.append([angle, 0.1])
    
    # 5 chunks from scheme B with lower scores (would be excluded from top-8 without diversify)
    for i in range(5):
        chunks.append({
            "id": f"b{i}", "slug": "b", "text": f"b{i}", "scheme": "B",
            "section": f"Section{i}", "url": "https://example.test", "retrieved": "2026-12-03",
        })
        angle = 0.5 - i * 0.01  # much lower similarity
        vectors.append([angle, 0.5])
    
    vectors = np.array(vectors, dtype=np.float32)
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    
    index = faiss.IndexFlatIP(2)
    index.add(vectors)
    
    class FakeModel:
        def encode(self, *args, **kwargs):
            return np.array([[1.0, 0.0]], dtype=np.float32)
    
    original_get_config = retrieve._get_config
    original_get_cached = retrieve._get_cached_index_chunks
    original_get_model = retrieve._get_model
    
    try:
        retrieve._get_config = lambda path: {
            "embedding": {"normalize_embeddings": True},
            "retrieval": {
                "top_k": 8,
                "score_threshold": 0.0,
                "mode": "dense",
                "dense_candidates": 40,
            },
        }
        retrieve._get_cached_index_chunks = lambda c, p: (index, chunks, {"max_seq_length": 512})
        retrieve._get_model = lambda c, p, m: FakeModel()
        
        # Without diversify: should have all scheme A in results
        results_no_diversify, _ = retrieve.retrieve(
            "query", config_path="unused.yaml", diversify=False
        )
        slugs_no_diversify = [r["slug"] for r in results_no_diversify]
        assert all(s == "a" for s in slugs_no_diversify), "Without diversify, all should be scheme A"
        
        # With diversify: should include scheme B in results
        results_with_diversify, _ = retrieve.retrieve(
            "query", config_path="unused.yaml", diversify=True
        )
        slugs_with_diversify = [r["slug"] for r in results_with_diversify]
        assert "b" in slugs_with_diversify, "With diversify, scheme B should appear"
        # First two should be different schemes
        assert slugs_with_diversify[0] == "a"
        assert slugs_with_diversify[1] == "b"
    finally:
        retrieve._get_config = original_get_config
        retrieve._get_cached_index_chunks = original_get_cached
        retrieve._get_model = original_get_model
