"""Answer scope and citation-policy regression tests."""
from unittest.mock import MagicMock, patch

from answer import AnswerGenerator, resolve_question_scope
from resolve import QuestionType, ResolvedQuestion


def _chunk(slug="pm-kisan", scheme="PM-KISAN"):
    return {
        "id": f"{slug}::0",
        "text": "Official scheme text",
        "scheme": scheme,
        "slug": slug,
        "section": "Benefits",
        "level": "Central",
        "state": None,
        "url": "https://example.test/scheme",
        "retrieved": "2026-12-03",
        "score": 0.9,
    }


def _generator(answer_text):
    generator = AnswerGenerator()
    generator.llm = MagicMock()
    generator.llm.generate_with_citations.return_value = answer_text
    return generator


def test_resolve_question_scope_named_scheme():
    resolver = MagicMock()
    resolved = ResolvedQuestion(
        question_type=QuestionType.NAMED_SCHEME, slug="pm-kisan"
    )
    resolver.resolve.return_value = resolved

    actual, slug_filter = resolve_question_scope(resolver, "question")

    assert actual is resolved
    assert slug_filter == {"pm-kisan"}


def test_resolve_question_scope_comparison():
    resolver = MagicMock()
    resolved = ResolvedQuestion(
        question_type=QuestionType.COMPARISON,
        candidate_slugs={"pm-kisan", "namo"},
    )
    resolver.resolve.return_value = resolved

    _, slug_filter = resolve_question_scope(resolver, "question")

    assert slug_filter == {"pm-kisan", "namo"}


def test_resolve_question_scope_broad_group_uses_reviewed_tags():
    resolver = MagicMock()
    resolved = ResolvedQuestion(
        question_type=QuestionType.BROAD_GROUP,
        matched_tags={"beneficiary": ["farmers"]},
    )
    resolver.resolve.return_value = resolved
    resolver.slugs_for_tags.return_value = {"pm-kisan", "namo"}

    _, slug_filter = resolve_question_scope(resolver, "question")

    assert slug_filter == {"pm-kisan", "namo"}
    resolver.slugs_for_tags.assert_called_once_with({"beneficiary": ["farmers"]})


def test_answer_requests_rerank_only_for_named_scheme():
    generator = _generator("Benefit [1].")
    chunk = _chunk()

    with patch("answer.retrieve", return_value=([chunk], 0.9)) as retrieve_mock, \
         patch.object(generator, "_format_context", return_value=("[1] PM-KISAN", [chunk])):
        generator.generate("What are the benefits of PM-KISAN?")

    assert retrieve_mock.call_args.kwargs["rerank"] is True
    assert retrieve_mock.call_args.kwargs["diversify"] is False
    assert retrieve_mock.call_args.kwargs["section_aware"] is False


def test_answer_does_not_request_rerank_for_broad_group():
    generator = _generator("Benefit [1].")
    generator.discovery_enabled = False
    chunk = _chunk()

    with patch("answer.retrieve", return_value=([chunk], 0.9)) as retrieve_mock, \
         patch.object(generator, "_format_context", return_value=("[1] PM-KISAN", [chunk])):
        generator.generate("What schemes are available for farmers?")

    assert retrieve_mock.call_args.kwargs["rerank"] is False
    assert retrieve_mock.call_args.kwargs["diversify"] is True
    assert retrieve_mock.call_args.kwargs["section_aware"] is True


def test_uncited_substantive_answer_is_rejected():
    generator = _generator("PM-KISAN provides an unconditional benefit.")
    chunk = _chunk()

    with patch("answer.retrieve", return_value=([chunk], 0.9)), \
         patch.object(generator, "_format_context", return_value=("[1] PM-KISAN", [chunk])):
        result = generator.generate("What are PM-KISAN benefits?")

    assert result.abstained is True
    assert result.abstain_reason == "missing_citation"
    assert result.answer == "not found"
    assert result.citations == []


def test_invalid_hindi_citation_uses_correct_devanagari_fallback():
    generator = _generator("दावा [2]")
    chunk = _chunk()

    with patch("answer.retrieve", return_value=([chunk], 0.9)), \
         patch.object(generator, "_format_context", return_value=("[1] PM-KISAN", [chunk])):
        result = generator.generate("PM-KISAN के लाभ क्या हैं?", language="Hindi")

    assert result.abstained is True
    assert result.abstain_reason == "invalid_citation"
    assert result.answer == "नहीं मिला"


def test_format_context_skips_oversized_chunk_and_keeps_later_evidence():
    generator = AnswerGenerator.__new__(AnswerGenerator)
    generator._indexed_chunks = []
    oversized = {
        "id": "big::0",
        "scheme": "Alpha",
        "slug": "alpha",
        "section": "Benefits",
        "level": "Central",
        "state": None,
        "url": "https://example.test/a",
        "retrieved": "2026-12-03",
        "text": "x" * 500,
    }
    small = {
        "id": "small::0",
        "scheme": "Beta",
        "slug": "beta",
        "section": "Benefits",
        "level": "Central",
        "state": None,
        "url": "https://example.test/b",
        "retrieved": "2026-12-03",
        "text": "tiny",
    }

    context, included = generator._format_context(
        [oversized, small], max_chars=120
    )

    assert [chunk["id"] for chunk in included] == ["small::0"]
    assert "tiny" in context


def test_detailed_expansion_uses_deterministic_slug_order():
    generator = AnswerGenerator.__new__(AnswerGenerator)
    generator._indexed_chunks = [
        {
            "id": "b::0",
            "slug": "b",
            "scheme": "B",
            "section": "Benefits",
            "text": "B benefits",
        },
        {
            "id": "a::0",
            "slug": "a",
            "scheme": "A",
            "section": "Benefits",
            "text": "A benefits",
        },
    ]

    first = generator._expand_scheme_chunks(
        [], {"expand_top_schemes": 1}, force_slugs=["b", "a"]
    )
    second = generator._expand_scheme_chunks(
        [], {"expand_top_schemes": 1}, force_slugs=["a", "b"]
    )

    assert [chunk["slug"] for chunk in first] == ["a"]
    assert [chunk["slug"] for chunk in second] == ["a"]