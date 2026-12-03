"""Section-intent ordering for broad, diversified retrieval."""
import pytest


@pytest.mark.parametrize(
    ("question", "expected_intent"),
    [
        ("What benefits are available?", "benefits"),
        ("What support is available?", "benefits"),
        ("What pension is available?", "benefits"),
        ("What income support is available?", "benefits"),
        ("Who is eligible?", "eligibility"),
        ("What is the eligibility?", "eligibility"),
        ("मुझे पात्रता क्या है?", "eligibility"),
        ("Which documents are needed?", "documents"),
        ("कौन से दस्तावेज चाहिए?", "documents"),
        ("How can I apply?", "application"),
        ("Where is the application form?", "application"),
        ("आवेदन कैसे करें?", "application"),
        ("Give an overview", "overview"),
        ("Tell me about these schemes", "overview"),
        ("यह योजना क्या है?", "overview"),
        ("Which schemes help farmers?", None),
    ],
)
def test_detect_section_intent_exact_english_and_hindi_cases(
    question, expected_intent
):
    from retrieval_ranking import detect_section_intent

    assert detect_section_intent(question) == expected_intent


def test_prioritize_by_section_is_stable_within_both_groups():
    from retrieval_ranking import prioritize_by_section

    candidates = [
        {"id": "a-overview", "section": "Overview", "score": 0.95},
        {"id": "b-benefits", "section": "Benefits", "score": 0.90},
        {"id": "a-benefits-high", "section": "Benefits", "score": 0.85},
        {"id": "b-overview", "section": "Overview", "score": 0.80},
        {"id": "a-benefits-low", "section": "Benefits", "score": 0.70},
    ]

    prioritized = prioritize_by_section(candidates, ["Benefits"])

    assert [candidate["id"] for candidate in prioritized] == [
        "b-benefits",
        "a-benefits-high",
        "a-benefits-low",
        "a-overview",
        "b-overview",
    ]
    assert [candidate["score"] for candidate in prioritized[:3]] == [
        0.90,
        0.85,
        0.70,
    ]


def test_prioritize_by_section_without_desired_sections_is_a_no_op():
    from retrieval_ranking import prioritize_by_section

    candidates = [
        {"id": "overview", "section": "Overview", "score": 0.95},
        {"id": "benefits", "section": "Benefits", "score": 0.80},
    ]

    assert prioritize_by_section(candidates, []) == candidates


def _synthetic_broad_retrieval(
    monkeypatch,
    retrieve,
    *,
    section_priority,
    mode="dense",
    question="What benefits or income support are available?",
    diversify=True,
    section_aware=True,
    diversify_config=None,
):
    """Put both schemes' Overview ahead of their Benefits in score order."""
    import faiss
    import numpy as np

    chunks = [
        {
            "id": f"{slug}-{section.lower().replace(' ', '-')}",
            "slug": slug,
            "text": f"{slug} {section}",
            "scheme": slug.upper(),
            "section": section,
            "level": "Central",
            "state": None,
            "url": f"https://example.test/{slug}",
            "retrieved": "2026-12-03",
        }
        for slug, section in [
            ("a", "Overview"),
            ("a", "Benefits"),
            ("a", "Eligibility"),
            ("b", "Overview"),
            ("b", "Benefits"),
            ("b", "Eligibility"),
        ]
    ]
    base = np.asarray(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.8, 0.2],
            [0.7, 0.3],
            [0.6, 0.4],
            [0.5, 0.5],
        ],
        dtype=np.float32,
    )
    vectors = base / np.linalg.norm(base, axis=1, keepdims=True)
    index = faiss.IndexFlatIP(2)
    index.add(vectors)

    class FakeModel:
        def encode(self, *args, **kwargs):
            return np.asarray([[1.0, 0.0]], dtype=np.float32)

    retrieval_config = {
        "top_k": 4,
        "score_threshold": 0.0,
        "mode": mode,
        "dense_candidates": 40,
        "lexical_candidates": 40,
        "final_candidates": 30,
        "fusion": "rrf",
        "rrf_constant": 60,
        "reranker": {"enabled": False},
    }
    if diversify_config is not None:
        retrieval_config["diversify"] = diversify_config
    if section_priority is not None:
        retrieval_config["section_priority"] = section_priority
    monkeypatch.setattr(
        retrieve,
        "_get_config",
        lambda path: {
            "embedding": {"normalize_embeddings": True},
            "retrieval": retrieval_config,
        },
    )
    monkeypatch.setattr(
        retrieve,
        "_get_cached_index_chunks",
        lambda config, config_path: (index, chunks, {"max_seq_length": 512}),
    )
    monkeypatch.setattr(
        retrieve,
        "_get_model",
        lambda config, config_path, max_seq_length: FakeModel(),
    )
    if mode == "hybrid":
        monkeypatch.setattr(
            retrieve, "_ensure_lexical_index", lambda *args: "unused.sqlite3"
        )
        monkeypatch.setattr(retrieve, "search_lexical", lambda *args: [])

    return retrieve.retrieve(
        question,
        config_path="unused.yaml",
        diversify=diversify,
        section_aware=section_aware,
    )


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_broad_diversified_retrieve_surfaces_benefits_from_each_scheme_first(
    monkeypatch, mode
):
    import retrieve

    results, _ = _synthetic_broad_retrieval(
        monkeypatch,
        retrieve,
        mode=mode,
        section_priority={
            "enabled": True,
            "benefits": ["Benefits"],
        },
    )

    assert [result["id"] for result in results[:2]] == [
        "a-benefits",
        "b-benefits",
    ]
    assert all(result["section"] == "Benefits" for result in results[:2])
    assert {result["slug"] for result in results[:2]} == {"a", "b"}
    assert results[0]["score"] > results[1]["score"]


@pytest.mark.parametrize(
    "section_priority",
    [
        None,
        {"enabled": False, "benefits": ["Benefits"]},
    ],
)
def test_disabled_or_absent_section_priority_preserves_diversified_order(
    monkeypatch, section_priority
):
    import retrieve

    results, _ = _synthetic_broad_retrieval(
        monkeypatch,
        retrieve,
        section_priority=section_priority,
    )

    assert [result["id"] for result in results] == [
        "a-overview",
        "b-overview",
        "a-benefits",
        "a-eligibility",
    ]


def test_section_priority_does_not_change_non_diversified_named_path(monkeypatch):
    import retrieve

    results, _ = _synthetic_broad_retrieval(
        monkeypatch,
        retrieve,
        section_priority={"enabled": True, "benefits": ["Benefits"]},
        diversify=False,
        section_aware=False,
    )

    assert [result["id"] for result in results] == [
        "a-overview",
        "a-benefits",
        "a-eligibility",
        "b-overview",
    ]


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_section_priority_works_without_diversification(monkeypatch, mode):
    """The section-only variant draws matching passages from a larger pool."""
    import retrieve

    captured = {}
    original_dense_ranked = retrieve._dense_ranked

    def recording_dense_ranked(*args):
        captured["candidate_limit"] = args[4]
        return original_dense_ranked(*args)

    monkeypatch.setattr(retrieve, "_dense_ranked", recording_dense_ranked)
    results, _ = _synthetic_broad_retrieval(
        monkeypatch,
        retrieve,
        mode=mode,
        section_priority={"enabled": True, "benefits": ["Benefits"]},
        diversify=False,
        section_aware=True,
    )

    assert captured["candidate_limit"] == 40
    assert [result["id"] for result in results] == [
        "a-benefits",
        "b-benefits",
        "a-overview",
        "a-eligibility",
    ]


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_diversify_does_not_enable_section_priority(monkeypatch, mode):
    """Diversity alone must keep section ordering in its dense score order."""
    import retrieve

    results, _ = _synthetic_broad_retrieval(
        monkeypatch,
        retrieve,
        mode=mode,
        section_priority={"enabled": True, "benefits": ["Benefits"]},
        diversify=True,
        section_aware=False,
    )

    assert [result["id"] for result in results] == [
        "a-overview",
        "b-overview",
        "a-benefits",
        "a-eligibility",
    ]


def test_explicit_false_disables_configured_section_priority(monkeypatch):
    import retrieve

    results, _ = _synthetic_broad_retrieval(
        monkeypatch,
        retrieve,
        section_priority={"enabled": True, "benefits": ["Benefits"]},
        section_aware=False,
    )

    assert [result["id"] for result in results] == [
        "a-overview",
        "b-overview",
        "a-benefits",
        "a-eligibility",
    ]


def test_omitted_section_aware_preserves_legacy_diversified_behavior(monkeypatch):
    import retrieve

    results, _ = _synthetic_broad_retrieval(
        monkeypatch,
        retrieve,
        section_priority={"enabled": True, "benefits": ["Benefits"]},
        section_aware=None,
    )

    assert [result["id"] for result in results[:2]] == [
        "a-benefits",
        "b-benefits",
    ]


def test_diversity_can_be_disabled_by_config_for_broad_questions(monkeypatch):
    """The no-diversity experiment override leaves broad dense ranking intact."""
    import retrieve

    results, _ = _synthetic_broad_retrieval(
        monkeypatch,
        retrieve,
        section_priority={"enabled": False},
        diversify=True,
        section_aware=False,
        diversify_config=False,
    )

    assert [result["id"] for result in results] == [
        "a-overview",
        "a-benefits",
        "a-eligibility",
        "b-overview",
    ]


def test_unclear_intent_preserves_broad_diversified_order(monkeypatch):
    import retrieve

    results, _ = _synthetic_broad_retrieval(
        monkeypatch,
        retrieve,
        section_priority={"enabled": True, "benefits": ["Benefits"]},
        question="Which schemes help farmers?",
    )

    assert [result["id"] for result in results] == [
        "a-overview",
        "b-overview",
        "a-benefits",
        "a-eligibility",
    ]
