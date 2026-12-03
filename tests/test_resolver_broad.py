"""Regression tests for broad-phrase precedence over scheme aliases."""
import json

import pytest

from resolve import QuestionType, SchemeResolver


def _resolver(tmp_path, *, reviewed=True):
    aliases = {
        "special needs": "cwsn",
        "pm kisan": "pm-kisan",
        "pm-kisan": "pm-kisan",
        "namo shetkari": "namo-shetkari",
        "persons with disabilities": "aapd",
        "senior citizens": "scss",
        "senior citizen": "scss",
        "दिव्यांग": "aapd",
        "वरिष्ठ नागरिकों": "scss",
    }
    tags = {
        "cwsn": {
            "beneficiary": ["children"],
            "eligibility_group": ["differently-abled"],
            "reviewed": reviewed,
        },
        "aapd": {
            "eligibility_group": ["differently-abled"],
            "reviewed": reviewed,
        },
        "scss": {
            "beneficiary": ["senior-citizens"],
            "reviewed": reviewed,
        },
        "pm-kisan": {
            "beneficiary": ["farmers"],
            "policy_area": ["agriculture"],
            "reviewed": reviewed,
        },
        "namo-shetkari": {
            "beneficiary": ["farmers"],
            "policy_area": ["agriculture"],
            "reviewed": reviewed,
        },
    }
    alias_path = tmp_path / "aliases.json"
    tags_path = tmp_path / "tags.json"
    alias_path.write_text(json.dumps(aliases), encoding="utf-8")
    tags_path.write_text(json.dumps(tags), encoding="utf-8")
    return SchemeResolver(alias_path=str(alias_path), tags_path=str(tags_path))


def test_broad_phrase_precedes_special_needs_alias(tmp_path):
    resolver = _resolver(tmp_path)

    result = resolver.resolve("What schemes are available for special needs children?")

    assert result.question_type is QuestionType.BROAD_GROUP
    assert result.slug is None
    assert resolver.slugs_for_tags(result.matched_tags) == {"cwsn"}


def test_list_of_schemes_phrase_precedes_alias(tmp_path):
    resolver = _resolver(tmp_path)

    result = resolver.resolve("List of schemes for special needs children")

    assert result.question_type is QuestionType.BROAD_GROUP


def test_disability_broad_question_is_not_named_aapd(tmp_path):
    resolver = _resolver(tmp_path)

    result = resolver.resolve("Which schemes support persons with disabilities?")

    assert result.question_type is QuestionType.BROAD_GROUP
    assert result.slug is None
    assert "differently-abled" in result.matched_tags.get("eligibility_group", [])


def test_what_schemes_help_senior_citizens_is_broad(tmp_path):
    resolver = _resolver(tmp_path)

    result = resolver.resolve("What schemes help senior citizens?")

    assert result.question_type is QuestionType.BROAD_GROUP
    assert result.slug is None
    assert "senior-citizens" in result.matched_tags.get("beneficiary", [])


def test_schemes_that_provide_income_support_for_farmers_is_broad(tmp_path):
    resolver = _resolver(tmp_path)

    result = resolver.resolve("Schemes that provide income support for farmers")

    assert result.question_type is QuestionType.BROAD_GROUP
    assert result.slug is None
    assert "farmers" in result.matched_tags.get("beneficiary", [])


@pytest.mark.parametrize(
    "question, tag_type, tag_value",
    [
        (
            "दिव्यांग व्यक्तियों के लिए योजनाएं बताइए",
            "eligibility_group",
            "differently-abled",
        ),
        (
            "वरिष्ठ नागरिकों के लिए योजनाएं बताइए",
            "beneficiary",
            "senior-citizens",
        ),
    ],
)
def test_hindi_broad_list_intent_precedes_group_alias(
    tmp_path, question, tag_type, tag_value
):
    resolver = _resolver(tmp_path)

    result = resolver.resolve(question)

    assert result.question_type is QuestionType.BROAD_GROUP
    assert result.slug is None
    assert tag_value in result.matched_tags.get(tag_type, [])


@pytest.mark.parametrize(
    "question",
    [
        "Which schemes support persons with disabilities?",
        "What schemes help senior citizens?",
        "Schemes that provide income support for farmers",
    ],
)
def test_broad_questions_without_reviewed_scope_stay_broad(tmp_path, question):
    """No reviewed tags means global/broad scope, never a named-scheme fallback."""
    resolver = _resolver(tmp_path, reviewed=False)

    result = resolver.resolve(question)

    assert result.question_type is QuestionType.BROAD_GROUP
    assert result.slug is None
    assert resolver.slugs_for_tags(result.matched_tags) == set()


def test_named_scheme_still_wins_without_broad_phrase(tmp_path):
    resolver = _resolver(tmp_path)

    result = resolver.resolve("What are the benefits of PM-KISAN?")

    assert result.question_type is QuestionType.NAMED_SCHEME
    assert result.slug == "pm-kisan"


def test_comparison_still_wins_over_broad_group_words(tmp_path):
    resolver = _resolver(tmp_path)

    result = resolver.resolve("Compare PM-KISAN and Namo Shetkari")

    assert result.question_type is QuestionType.COMPARISON
    assert result.candidate_slugs == {"pm-kisan", "namo-shetkari"}