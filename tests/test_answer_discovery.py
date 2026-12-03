"""Offline tests for broad-scheme discovery answer generation."""
from unittest.mock import MagicMock, patch

from answer import AnswerGenerator
from discovery import DiscoveredScheme, DiscoveryResult
from resolve import QuestionType, ResolvedQuestion


def _passage(slug, scheme, row=0, text=None):
    return {
        "id": f"{slug}::{row}",
        "text": text or f"{scheme} official passage {row}",
        "section": "Benefits" if row == 0 else "Eligibility",
        "score": 0.9 - row * 0.05,
        "url": f"https://example.test/{slug}",
        "retrieved": "2026-12-03",
        "slug": slug,
        "scheme": scheme,
        "state": None,
        "level": "Central",
    }


def _scheme(slug, scheme, score, passages):
    return DiscoveredScheme(
        slug=slug,
        scheme=scheme,
        state=None,
        level="Central",
        score=score,
        passages=passages,
        sections=[passage["section"] for passage in passages],
        url=f"https://example.test/{slug}",
        retrieved="2026-12-03",
    )


def _discovery_result():
    schemes = [
        _scheme(
            "alpha",
            "Alpha Scheme",
            0.95,
            [_passage("alpha", "Alpha Scheme", 0), _passage("alpha", "Alpha Scheme", 1)],
        ),
        _scheme("beta", "Beta Scheme", 0.8, [_passage("beta", "Beta Scheme")]),
    ]
    return DiscoveryResult(
        query="schemes for farmers",
        schemes=schemes,
        eligible_scheme_count=2,
        scope_source="reviewed_tags",
        truncated=False,
    )


def _discovery_config(**overrides):
    config = {
        "enabled": True,
        "candidate_passages": 200,
        "max_schemes": 10,
        "passages_per_scheme": 2,
        "min_schemes": 5,
        "max_context_chars": 8000,
    }
    config.update(overrides)
    return config


def _generator(llm_answer=None, *, discovery_config=None):
    llm = MagicMock()
    if isinstance(llm_answer, Exception):
        llm.generate_with_citations.side_effect = llm_answer
    else:
        llm.generate_with_citations.return_value = llm_answer
    with patch("answer.get_default_provider", return_value=llm), patch(
        "answer.SchemeResolver"
    ) as resolver_class, patch(
        "answer.get_discovery_config",
        return_value=discovery_config or _discovery_config(),
    ):
        generator = AnswerGenerator()
    generator.resolver = resolver_class.return_value
    generator._indexed_chunks = []
    generator.answer_config.setdefault("discovery", {})["use_llm"] = True
    return generator


def _set_broad_scope(generator, *, reviewed=True):
    matched_tags = {"beneficiary": ["farmers"]} if reviewed else {}
    generator.resolver.resolve.return_value = ResolvedQuestion(
        question_type=QuestionType.BROAD_GROUP,
        matched_tags=matched_tags,
    )
    generator.resolver.slugs_for_tags.return_value = (
        {"alpha", "beta"} if reviewed else set()
    )


def _generate_discovery(generator, discovery_result=None):
    discovered = discovery_result if discovery_result is not None else _discovery_result()
    artifacts = (MagicMock(name="index"), [], MagicMock(name="model"))
    with patch(
        "answer.discover_schemes",
        return_value=discovered,
    ) as discover_mock, patch(
        "answer.retrieve",
        side_effect=AssertionError("discovery must not use normal retrieval"),
    ), patch.object(generator, "_get_discovery_artifacts", return_value=artifacts):
        result = generator.generate("What schemes are available for farmers?")
    assert result.discovered_schemes == discovered.schemes
    return result, discover_mock


def test_discovery_answer_lists_distinct_schemes_with_valid_citations():
    generator = _generator("- Alpha Scheme [1]\n- Beta Scheme [2]")
    _set_broad_scope(generator)
    discovered = _discovery_result()

    result, discover_mock = _generate_discovery(generator, discovered)

    assert result.answer == "- Alpha Scheme [1]\n- Beta Scheme [2]"
    assert result.answer_mode == "list"
    assert result.abstained is False
    assert [scheme.slug for scheme in result.discovered_schemes] == ["alpha", "beta"]
    assert [citation["index"] for citation in result.citations] == [1, 2]
    assert [citation["slug"] for citation in result.citations] == ["alpha", "beta"]
    assert result.best_score == 0.95
    assert result.retrieved_chunks == 3
    assert discover_mock.call_args.kwargs["allowed_slugs"] is None
    assert discover_mock.call_args.kwargs["seed_slugs"] == {"alpha", "beta"}
    assert discover_mock.call_args.kwargs["scope_source"] == "reviewed_tags+global"
    llm_call = generator.llm.generate_with_citations.call_args
    assert "[1] Alpha Scheme" in llm_call.args[1]
    assert "[2] Beta Scheme" in llm_call.args[1]
    assert "one bullet per scheme" in llm_call.kwargs["response_instructions"]
    assert "every scheme" in llm_call.kwargs["response_instructions"]
    assert llm_call.kwargs["num_predict"] == 500
    assert "250 words" in llm_call.kwargs["response_instructions"]


def test_cross_scheme_bullet_citation_uses_deterministic_fallback():
    generator = _generator("- Alpha Scheme [3]\n- Beta Scheme [1]")
    _set_broad_scope(generator)

    result, _ = _generate_discovery(generator)

    assert result.answer == (
        "- Alpha Scheme (Central) — Benefits [1] [3]\n"
        "- Beta Scheme (Central) — Benefits [2]"
    )
    assert result.answer_mode == "list"
    assert result.abstained is False
    assert [citation["index"] for citation in result.citations] == [1, 2, 3]
    assert [citation["slug"] for citation in result.citations] == [
        "alpha", "beta", "alpha",
    ]


def test_cross_scheme_hindi_bullet_citation_uses_deterministic_fallback():
    hindi_answer = "- अल्फा योजना [3]\n- बीटा योजना [1]"
    generator = _generator(hindi_answer)
    _set_broad_scope(generator)

    result, _ = _generate_discovery(generator)

    assert result.answer == (
        "- Alpha Scheme (Central) — Benefits [1] [3]\n"
        "- Beta Scheme (Central) — Benefits [2]"
    )
    assert result.answer != hindi_answer
    assert result.abstained is False
    assert [citation["slug"] for citation in result.citations] == [
        "alpha", "beta", "alpha",
    ]


def test_citation_outside_discovery_bullets_uses_deterministic_fallback():
    generator = _generator("- Alpha Scheme [1]\n- Beta Scheme [3]\n\nSee [2].")
    _set_broad_scope(generator)

    result, _ = _generate_discovery(generator)

    assert result.answer == (
        "- Alpha Scheme (Central) — Benefits [1] [3]\n"
        "- Beta Scheme (Central) — Benefits [2]"
    )
    assert result.abstained is False


def test_discovery_llm_failure_uses_deterministic_fallback():
    generator = _generator(RuntimeError("model unavailable"))
    _set_broad_scope(generator)

    result, _ = _generate_discovery(generator)

    assert result.answer == (
        "- Alpha Scheme (Central) — Benefits [1] [3]\n"
        "- Beta Scheme (Central) — Benefits [2]"
    )
    assert result.answer_mode == "list"
    assert result.abstained is False
    assert [citation["index"] for citation in result.citations] == [1, 2, 3]


def test_discovery_disabled_uses_normal_retrieval_and_direct_mode():
    generator = _generator(
        "Alpha Scheme provides a benefit [1].",
        discovery_config=_discovery_config(enabled=False),
    )
    _set_broad_scope(generator)
    chunk = _passage("alpha", "Alpha Scheme")

    with patch("answer.retrieve", return_value=([chunk], 0.9)) as retrieve_mock, patch(
        "answer.discover_schemes"
    ) as discover_mock:
        result = generator.generate("What schemes are available for farmers?")

    assert result.answer_mode == "direct"
    assert result.discovered_schemes is None
    assert result.answer == "Alpha Scheme provides a benefit [1]."
    assert result.abstained is False
    discover_mock.assert_not_called()
    assert retrieve_mock.call_args.kwargs["diversify"] is True
    assert retrieve_mock.call_args.kwargs["section_aware"] is True


def test_named_question_does_not_call_discovery():
    generator = _generator("Alpha Scheme provides a benefit [1].")
    generator.resolver.resolve.return_value = ResolvedQuestion(
        question_type=QuestionType.NAMED_SCHEME,
        slug="alpha",
    )
    chunk = _passage("alpha", "Alpha Scheme")

    with patch("answer.retrieve", return_value=([chunk], 0.9)) as retrieve_mock, patch(
        "answer.discover_schemes"
    ) as discover_mock:
        result = generator.generate("What are Alpha Scheme benefits?")

    assert result.answer_mode == "direct"
    assert result.discovered_schemes is None
    assert result.abstained is False
    discover_mock.assert_not_called()
    assert retrieve_mock.call_args.kwargs["slug_filter"] == {"alpha"}
    assert retrieve_mock.call_args.kwargs["rerank"] is True


def test_discovery_without_allowed_slugs_uses_global_scope():
    generator = _generator("- Alpha Scheme [1]\n- Beta Scheme [2]")
    _set_broad_scope(generator, reviewed=False)

    result, discover_mock = _generate_discovery(generator)

    assert result.answer_mode == "list"
    assert discover_mock.call_args.kwargs["allowed_slugs"] is None
    assert discover_mock.call_args.kwargs["seed_slugs"] is None
    assert discover_mock.call_args.kwargs["scope_source"] == "global"
    generator.resolver.slugs_for_tags.assert_not_called()


def test_discovery_can_skip_llm_and_list_all_schemes():
    generator = _generator(RuntimeError("LLM must not be called"))
    generator.answer_config["discovery"]["use_llm"] = False
    _set_broad_scope(generator)

    result, _ = _generate_discovery(generator)

    generator.llm.generate_with_citations.assert_not_called()
    assert result.answer_mode == "list"
    assert "Alpha Scheme" in result.answer
    assert "Beta Scheme" in result.answer
    assert [citation["index"] for citation in result.citations] == [1, 2, 3]


def test_deterministic_discovery_lists_all_schemes_without_context_budget():
    generator = _generator()
    generator.answer_config["discovery"]["use_llm"] = False
    _set_broad_scope(generator)
    schemes = []
    for index in range(10):
        slug = f"scheme-{index:02d}"
        scheme = f"Scheme {index:02d}"
        schemes.append(
            _scheme(
                slug,
                scheme,
                0.99 - index * 0.01,
                [
                    _passage(slug, scheme, row=0, text="x" * 500),
                    _passage(slug, scheme, row=1, text="y" * 500),
                ],
            )
        )
    discovered = DiscoveryResult(
        query="schemes",
        schemes=schemes,
        eligible_scheme_count=10,
        scope_source="global",
        truncated=False,
    )

    result, _ = _generate_discovery(generator, discovered)

    assert result.answer.count("\n- ") + result.answer.startswith("- ") == 10
    assert len(result.citations) == 20
    for scheme in schemes:
        assert scheme.scheme in result.answer


def test_discovery_context_budget_preserves_order_and_sequential_citations():
    generator = _generator()
    oversized = _passage("alpha", "Alpha Scheme", text="x" * 500)
    small = _passage("beta", "Beta Scheme", text="tiny")

    context, included = generator._format_discovery_context(
        [oversized, small], max_chars=160
    )

    assert [chunk["slug"] for chunk in included] == ["beta"]
    assert context.startswith("[1] Beta Scheme")
    assert "tiny" in context
    assert len(context) <= 160


def test_discovery_packer_skips_oversized_passages_across_ten_schemes():
    generator = _generator()
    schemes = []
    for index in range(10):
        slug = f"scheme-{index:02d}"
        scheme = f"Scheme {index:02d}"
        schemes.append(
            _scheme(
                slug,
                scheme,
                0.99 - index * 0.01,
                [
                    _passage(slug, scheme, row=0, text="x" * 500),
                    _passage(slug, scheme, row=1, text=f"usable passage {index}"),
                ],
            )
        )

    context, included = generator._pack_discovery_context(
        schemes,
        passages_per_scheme=2,
        max_context_chars=400,
    )

    assert len(included) >= 2
    assert all(chunk["id"].endswith("::1") for chunk in included)
    assert [chunk["slug"] for chunk in included] == sorted(
        chunk["slug"] for chunk in included
    )
    assert context.startswith("[1] Scheme 00")
    assert "[2] Scheme 01" in context
    assert "xxx" not in context
    assert len(context) <= 400


def test_discovery_packer_gives_every_scheme_one_passage_before_seconds():
    generator = _generator()
    schemes = []
    for index in range(10):
        slug = f"scheme-{index:02d}"
        scheme = f"Scheme {index:02d}"
        schemes.append(
            _scheme(
                slug,
                scheme,
                0.99 - index * 0.01,
                [
                    _passage(slug, scheme, row=0, text="first"),
                    _passage(slug, scheme, row=1, text="second"),
                ],
            )
        )

    _, included = generator._pack_discovery_context(
        schemes,
        passages_per_scheme=2,
        max_context_chars=1200,
    )

    assert len({chunk["slug"] for chunk in included}) == 10
    assert [chunk["id"] for chunk in included[:10]] == [
        f"scheme-{index:02d}::0" for index in range(10)
    ]
