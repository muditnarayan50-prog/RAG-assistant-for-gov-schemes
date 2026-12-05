"""Tests for exact citation passage enrichment."""
import pytest
from unittest.mock import MagicMock, patch

from answer import AnswerGenerator, AnswerResult
from discovery import DiscoveredScheme, DiscoveryResult
from resolve import QuestionType, ResolvedQuestion


def _passage(slug, scheme, row=0, text=None):
    """Create a test passage."""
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


def _chunk(slug="pm-kisan", scheme="PM-KISAN", text=None):
    """Create a test chunk."""
    return {
        "id": f"{slug}::0",
        "text": text or "Official scheme text",
        "scheme": scheme,
        "slug": slug,
        "section": "Benefits",
        "level": "Central",
        "state": None,
        "url": "https://example.test/scheme",
        "retrieved": "2026-12-03",
        "score": 0.9,
    }


def _discovery_config(**overrides):
    """Create a discovery config."""
    config = {
        "enabled": False,
        "candidate_passages": 200,
        "max_schemes": 10,
        "passages_per_scheme": 2,
        "min_schemes": 5,
        "max_context_chars": 8000,
    }
    config.update(overrides)
    return config


def _generator(llm_answer=None, *, discovery_config=None):
    """Create a mock generator similar to test_answer_discovery."""
    llm = MagicMock()
    if isinstance(llm_answer, Exception):
        llm.generate_with_citations.side_effect = llm_answer
    else:
        llm.generate_with_citations.return_value = llm_answer
    with patch("answer.get_default_provider", return_value=llm), \
         patch("answer.SchemeResolver") as resolver_class, \
         patch("answer.get_discovery_config", return_value=discovery_config or _discovery_config()):
        generator = AnswerGenerator()
    generator.resolver = resolver_class.return_value
    generator._indexed_chunks = []
    generator.answer_config.setdefault("discovery", {})["use_llm"] = True
    return generator


class TestDirectCitationEnrichment:
    """Tests for citation text enrichment in direct answers."""

    def test_direct_citation_includes_exact_text_from_context(self):
        """Citations must include the exact passage text used in the context."""
        chunk = _chunk(text="PM-KISAN provides Rs 6000 per year to eligible farmers.")
        generator = _generator("PM-KISAN provides Rs 6000 per year [1].")
        generator.resolver.resolve.return_value = ResolvedQuestion(
            question_type=QuestionType.NAMED_SCHEME,
            slug="pm-kisan",
        )

        with patch("answer.retrieve", return_value=([chunk], 0.9)), \
             patch.object(generator, "_format_context", return_value=("[1] PM-KISAN", [chunk])):
            result = generator.generate("What are PM-KISAN benefits?")

        assert len(result.citations) == 1
        citation = result.citations[0]
        assert citation["index"] == 1
        assert citation["slug"] == "pm-kisan"
        assert "chunk_id" in citation
        assert "citation_key" in citation
        assert "text" in citation
        assert citation["text"] == "PM-KISAN provides Rs 6000 per year to eligible farmers."
        assert citation["chunk_id"] == "pm-kisan::0"
        assert citation["citation_key"] == "pm-kisan::0"

    def test_direct_citation_preserves_all_existing_fields(self):
        """Enrichment must preserve all existing citation fields."""
        chunk = _chunk(text="Scheme benefits text.")
        generator = _generator("Benefit [1].")
        generator.resolver.resolve.return_value = ResolvedQuestion(
            question_type=QuestionType.NAMED_SCHEME,
            slug="pm-kisan",
        )

        with patch("answer.retrieve", return_value=([chunk], 0.9)), \
             patch.object(generator, "_format_context", return_value=("[1] PM-KISAN", [chunk])):
            result = generator.generate("What are PM-KISAN benefits?")

        citation = result.citations[0]
        # All original fields must be present
        assert citation["index"] == 1
        assert citation["slug"] == "pm-kisan"
        assert citation["scheme"] == "PM-KISAN"
        assert citation["section"] == "Benefits"
        assert citation["level"] == "Central"
        assert citation["state"] is None
        assert citation["url"] == "https://example.test/scheme"
        assert citation["retrieved"] == "2026-12-03"
        assert citation["score"] == 0.9
        # New fields added
        assert "chunk_id" in citation
        assert "citation_key" in citation
        assert "text" in citation

    def test_direct_citation_multiple_citations_have_distinct_text(self):
        """Each citation must have its own distinct passage text."""
        chunk1 = _chunk(slug="alpha", scheme="Alpha", text="Alpha benefits.")
        chunk2 = _chunk(slug="beta", scheme="Beta", text="Beta benefits.")
        generator = _generator("Alpha [1]. Beta [2].", discovery_config=_discovery_config(enabled=False))
        generator.resolver.resolve.return_value = ResolvedQuestion(
            question_type=QuestionType.COMPARISON,
            candidate_slugs={"alpha", "beta"},
        )

        with patch("answer.retrieve", return_value=([chunk1, chunk2], 0.95)), \
             patch.object(generator, "_format_context", return_value=("[1] Alpha\n\n---\n\n[2] Beta", [chunk1, chunk2])):
            result = generator.generate("Compare Alpha and Beta?")

        assert len(result.citations) == 2
        assert result.citations[0]["text"] == "Alpha benefits."
        assert result.citations[1]["text"] == "Beta benefits."
        assert result.citations[0]["chunk_id"] != result.citations[1]["chunk_id"]

    def test_direct_citation_oversized_excluded_passage_not_exposed(self):
        """Passages excluded from context due to size must not appear as citations."""
        chunk = _chunk(text="x" * 10000)  # Very large
        generator = _generator("Benefit [1].")
        generator.resolver.resolve.return_value = ResolvedQuestion(
            question_type=QuestionType.NAMED_SCHEME,
            slug="pm-kisan",
        )

        with patch("answer.retrieve", return_value=([chunk], 0.9)), \
             patch.object(generator, "_format_context", return_value=("", [])):  # Empty context
            result = generator.generate("What are PM-KISAN benefits?")

        # Should abstain since no context was provided
        assert result.abstained is True
        assert result.citations == []


class TestDiscoveryCitationEnrichment:
    """Tests for citation text enrichment in discovery answers."""

    def _set_broad_scope(self, generator, *, reviewed=True):
        matched_tags = {"beneficiary": ["farmers"]} if reviewed else {}
        generator.resolver.resolve.return_value = ResolvedQuestion(
            question_type=QuestionType.BROAD_GROUP,
            matched_tags=matched_tags,
        )
        generator.resolver.slugs_for_tags.return_value = (
            {"alpha", "beta"} if reviewed else set()
        )

    def _generate_discovery(self, generator, discovery_result=None):
        """Generate a discovery answer."""
        discovered = discovery_result if discovery_result is not None else self._default_discovery()
        artifacts = (MagicMock(name="index"), [], MagicMock(name="model"))
        with patch(
            "answer.discover_schemes",
            return_value=discovered,
        ) as discover_mock, patch(
            "answer.retrieve",
            side_effect=AssertionError("discovery must not use normal retrieval"),
        ), patch.object(generator, "_get_discovery_artifacts", return_value=artifacts):
            result = generator.generate("What schemes are available?")
        assert result.discovered_schemes == discovered.schemes
        return result, discover_mock

    def _default_scheme(self, slug="alpha", scheme="Alpha Scheme", score=0.95, text="Alpha text"):
        passage = _passage(slug, scheme, 0, text)
        return DiscoveredScheme(
            slug=slug,
            scheme=scheme,
            state=None,
            level="Central",
            score=score,
            passages=[passage],
            sections=["Benefits"],
            url=f"https://example.test/{slug}",
            retrieved="2026-12-03",
        )

    def _default_discovery(self, schemes=None):
        if schemes is None:
            schemes = [self._default_scheme()]
        return DiscoveryResult(
            query="schemes",
            schemes=schemes,
            eligible_scheme_count=len(schemes),
            scope_source="global",
            truncated=False,
        )

    def test_discovery_citation_includes_exact_passage_text(self):
        """Discovery citations must include the exact passage text from the context."""
        passage1 = _passage("alpha", "Alpha Scheme", 0, "Alpha provides Rs 5000.")
        passage2 = _passage("beta", "Beta Scheme", 0, "Beta provides Rs 3000.")
        schemes = [
            DiscoveredScheme(
                slug="alpha",
                scheme="Alpha Scheme",
                state=None,
                level="Central",
                score=0.95,
                passages=[passage1],
                sections=["Benefits"],
                url="https://example.test/alpha",
                retrieved="2026-12-03",
            ),
            DiscoveredScheme(
                slug="beta",
                scheme="Beta Scheme",
                state=None,
                level="Central",
                score=0.85,
                passages=[passage2],
                sections=["Benefits"],
                url="https://example.test/beta",
                retrieved="2026-12-03",
            ),
        ]

        generator = _generator("- Alpha Scheme [1]\n- Beta Scheme [2]", discovery_config=_discovery_config(enabled=True))
        self._set_broad_scope(generator)

        discovery = DiscoveryResult(
            query="schemes",
            schemes=schemes,
            eligible_scheme_count=5,
            scope_source="reviewed_tags+global",
            truncated=False,
        )

        result, _ = self._generate_discovery(generator, discovery)

        assert len(result.citations) == 2
        assert result.citations[0]["text"] == "Alpha provides Rs 5000."
        assert result.citations[1]["text"] == "Beta provides Rs 3000."
        assert result.citations[0]["chunk_id"] == "alpha::0"
        assert result.citations[1]["chunk_id"] == "beta::0"

    def test_discovery_citation_multiple_passages_same_scheme_keeps_distinct_texts(self):
        """A scheme with multiple passages must preserve both distinct texts."""
        passage1 = _passage("alpha", "Alpha Scheme", 0, "Alpha benefits are Rs 5000.")
        passage2 = _passage("alpha", "Alpha Scheme", 1, "Alpha eligibility requires age 60.")
        schemes = [
            DiscoveredScheme(
                slug="alpha",
                scheme="Alpha Scheme",
                state=None,
                level="Central",
                score=0.95,
                passages=[passage1, passage2],
                sections=["Benefits", "Eligibility"],
                url="https://example.test/alpha",
                retrieved="2026-12-03",
            ),
        ]

        generator = _generator("- Alpha Scheme [1] [2]", discovery_config=_discovery_config(enabled=True))
        self._set_broad_scope(generator)

        discovery = DiscoveryResult(
            query="schemes",
            schemes=schemes,
            eligible_scheme_count=1,
            scope_source="reviewed_tags",
            truncated=False,
        )

        result, _ = self._generate_discovery(generator, discovery)

        # Should have two citations for the same scheme
        assert len(result.citations) == 2
        assert result.citations[0]["slug"] == "alpha"
        assert result.citations[1]["slug"] == "alpha"
        # Both should have distinct texts
        assert result.citations[0]["text"] == "Alpha benefits are Rs 5000."
        assert result.citations[1]["text"] == "Alpha eligibility requires age 60."
        # Both should have stable chunk IDs
        assert result.citations[0]["chunk_id"] == "alpha::0"
        assert result.citations[1]["chunk_id"] == "alpha::1"
        assert result.citations[0]["citation_key"] != result.citations[1]["citation_key"]


class TestDiscoveryMetadata:
    """Tests for discovery metadata in AnswerResult."""

    def test_discovery_result_has_nullable_metadata_field(self):
        """AnswerResult must accept optional discovery_metadata."""
        result = AnswerResult(
            answer="test",
            citations=[],
            best_score=0.9,
            retrieved_chunks=1,
            provider="local",
            language="English",
        )
        # discovery_metadata should be allowed
        result_with_metadata = AnswerResult(
            answer="test",
            citations=[],
            best_score=0.9,
            retrieved_chunks=1,
            provider="local",
            language="English",
            discovery_metadata={
                "eligible_scheme_count": 10,
                "scope_source": "global",
                "truncated": False,
            },
        )
        assert result.discovery_metadata is None
        assert result_with_metadata.discovery_metadata["eligible_scheme_count"] == 10

    def test_discovery_result_includes_eligible_count_and_scope_source(self):
        """Discovery results must include eligible_scheme_count and scope_source."""
        passage = _passage("alpha", "Alpha Scheme", 0, "Alpha text.")
        schemes = [
            DiscoveredScheme(
                slug="alpha",
                scheme="Alpha Scheme",
                state=None,
                level="Central",
                score=0.95,
                passages=[passage],
                sections=["Benefits"],
                url="https://example.test/alpha",
                retrieved="2026-12-03",
            ),
        ]

        generator = _generator("- Alpha Scheme [1]", discovery_config=_discovery_config(enabled=True))
        generator.resolver.resolve.return_value = ResolvedQuestion(
            question_type=QuestionType.BROAD_GROUP,
            matched_tags={"beneficiary": ["farmers"]},
        )
        generator.resolver.slugs_for_tags.return_value = {"alpha"}

        discovery = DiscoveryResult(
            query="schemes",
            schemes=schemes,
            eligible_scheme_count=15,  # More than returned
            scope_source="reviewed_tags+global",
            truncated=True,
        )
        artifacts = (MagicMock(name="index"), [], MagicMock(name="model"))

        with patch("answer.discover_schemes", return_value=discovery), \
             patch.object(generator, "_get_discovery_artifacts", return_value=artifacts):
            result = generator.generate("What schemes for farmers?")

        assert result.discovery_metadata is not None
        assert result.discovery_metadata["eligible_scheme_count"] == 15
        assert result.discovery_metadata["scope_source"] == "reviewed_tags+global"
        assert result.discovery_metadata["truncated"] is True

    def test_direct_result_has_no_discovery_metadata(self):
        """Direct answers should not have discovery_metadata populated."""
        chunk = _chunk(text="Benefits text.")
        generator = _generator("Benefit [1].")
        generator.resolver.resolve.return_value = ResolvedQuestion(
            question_type=QuestionType.NAMED_SCHEME,
            slug="pm-kisan",
        )

        with patch("answer.retrieve", return_value=([chunk], 0.9)), \
             patch.object(generator, "_format_context", return_value=("[1] PM-KISAN", [chunk])):
            result = generator.generate("What are PM-KISAN benefits?")

        # discovery_metadata should be None for direct answers
        assert result.answer_mode == "direct"
        assert result.discovery_metadata is None


class TestCitationKeyStability:
    """Tests for stable citation_key generation."""

    def test_citation_key_is_chunk_id(self):
        """citation_key must equal chunk_id for stable UI references."""
        chunk = _chunk(text="Test passage.")
        generator = _generator("Benefit [1].")
        generator.resolver.resolve.return_value = ResolvedQuestion(
            question_type=QuestionType.NAMED_SCHEME,
            slug="pm-kisan",
        )

        with patch("answer.retrieve", return_value=([chunk], 0.9)), \
             patch.object(generator, "_format_context", return_value=("[1] PM-KISAN", [chunk])):
            result = generator.generate("What are benefits?")

        citation = result.citations[0]
        assert citation["citation_key"] == citation["chunk_id"]
        assert citation["citation_key"] == "pm-kisan::0"
