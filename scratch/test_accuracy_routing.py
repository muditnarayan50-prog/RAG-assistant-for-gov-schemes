"""Offline regression cases for scheme routing and answer citation boundaries."""
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from resolve import SchemeResolver, QuestionType
from answer import AnswerGenerator


def test_named_scheme_and_hindi_aliases():
    resolver = SchemeResolver()
    for question in (
        "What are the benefits of PM-KISAN?",
        "प्रधानमंत्री किसान सम्मान निधि के लाभ क्या हैं?",
    ):
        result = resolver.resolve(question)
        assert result.question_type is QuestionType.NAMED_SCHEME
        assert result.slug == "pm-kisan"


def test_comparison_resolves_both_named_schemes():
    result = SchemeResolver().resolve("Compare PM-KISAN and Namo Shetkari")
    assert result.question_type is QuestionType.COMPARISON
    assert result.candidate_slugs == {
        "pm-kisan", "namo-shetkari-mahasanman-nidhi-yojana"
    }


def test_broad_farmers_query_uses_only_reviewed_tags(tmp_path):
    tags = {
        "pm-kisan": {"beneficiary": ["farmers"], "policy_area": ["agriculture"], "reviewed": True},
        "unreviewed": {"beneficiary": ["farmers"], "policy_area": ["agriculture"], "reviewed": False},
    }
    tag_path = tmp_path / "tags.json"
    tag_path.write_text(json.dumps(tags), encoding="utf-8")
    resolver = SchemeResolver(tags_path=str(tag_path))
    result = resolver.resolve("What schemes are available for farmers?")
    assert result.question_type is QuestionType.BROAD_GROUP
    assert resolver.slugs_for_tags(result.matched_tags) == {"pm-kisan"}


def test_named_scheme_retrieval_passes_slug_filter():
    gen = AnswerGenerator()
    gen.llm = MagicMock()
    gen.llm.generate_with_citations.return_value = "Benefit [1]."
    chunk = {
        "text": "PM-KISAN benefit details", "scheme": "PM-KISAN", "slug": "pm-kisan",
        "section": "Benefits", "level": "Central", "state": None,
        "url": "https://example.test/pm-kisan", "retrieved": "2026-11-19", "score": 0.9,
    }
    with patch("answer.retrieve", return_value=([chunk], 0.9)) as retrieve_mock, \
         patch.object(gen, "_format_context", return_value=("[1] PM-KISAN", [chunk])):
        gen.generate("What are PM-KISAN benefits?")
    assert retrieve_mock.call_args.kwargs["slug_filter"] == {"pm-kisan"}


def test_cross_scheme_only_citation_abstains():
    gen = AnswerGenerator()
    gen.llm = MagicMock()
    gen.llm.generate_with_citations.return_value = "Unrelated claim [1]."
    foreign = {
        "text": "Namo details", "scheme": "Namo Shetkari",
        "slug": "namo-shetkari-mahasanman-nidhi-yojana", "section": "Benefits",
        "level": "State", "state": "Maharashtra", "url": "https://example.test/namo",
        "retrieved": "2026-11-19", "score": 0.9,
    }
    with patch("answer.retrieve", return_value=([foreign], 0.9)), \
         patch.object(gen, "_format_context", return_value=("[1] Namo", [foreign])):
        result = gen.generate("What are PM-KISAN benefits?")
    assert result.abstained
    assert result.abstain_reason == "cross_scheme_contamination"
    assert result.citations == []

