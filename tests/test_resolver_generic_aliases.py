"""Regression tests for generic aliases and Hindi broad-group routing."""
import json

import pytest

from resolve import QuestionType, SchemeResolver


def _resolver(tmp_path):
    aliases = {
        "pension scheme": "bdps",
        "pension yojana": "bdps",
        "housing scheme": "ahs",
        "awas yojana": "ahs",
        "financial assistance": "pmsscpecp",
        "farmer scheme": "pm-kisan",
        "kisan yojana": "pm-kisan",
        "special needs": "cwsn",
        "pm kisan": "pm-kisan",
    }
    tags = {
        "pm-kisan": {
            "beneficiary": ["farmers"],
            "policy_area": ["agriculture"],
            "reviewed": False,
        },
        "cwsn": {
            "beneficiary": ["children"],
            "eligibility_group": ["differently-abled"],
            "reviewed": False,
        },
    }
    alias_path = tmp_path / "aliases.json"
    tags_path = tmp_path / "tags.json"
    alias_path.write_text(json.dumps(aliases), encoding="utf-8")
    tags_path.write_text(json.dumps(tags), encoding="utf-8")
    return SchemeResolver(alias_path=str(alias_path), tags_path=str(tags_path))


@pytest.mark.parametrize(
    "question",
    [
        "What is the eligibility for the pension scheme?",
        "How do I apply for the housing scheme?",
        "How much financial assistance is provided?",
        "What are the benefits of the farmer scheme?",
        "पेंशन योजना के लिए पात्रता क्या है?",
        "आवास योजना के लिए आवेदन कैसे करें?",
        "किसान योजना के लाभ क्या हैं?",
    ],
)
def test_generic_aliases_do_not_capture_ambiguous_questions(tmp_path, question):
    result = _resolver(tmp_path).resolve(question)

    assert result.question_type is not QuestionType.NAMED_SCHEME
    assert result.slug is None


def test_specific_alias_still_resolves_after_generic_stoplist(tmp_path):
    result = _resolver(tmp_path).resolve("What are the benefits of PM-KISAN?")

    assert result.question_type is QuestionType.NAMED_SCHEME
    assert result.slug == "pm-kisan"


@pytest.mark.parametrize(
    "question, tag_type, tag_value",
    [
        (
            "What kinds of government assistance are available for persons with disabilities?",
            "eligibility_group",
            "differently-abled",
        ),
        (
            "What government support is available to farmers who need help with their agricultural income?",
            "beneficiary",
            "farmers",
        ),
        (
            "What assistance programs are available for women and new mothers?",
            "beneficiary",
            "women",
        ),
    ],
)
def test_assistance_questions_are_broad(tmp_path, question, tag_type, tag_value):
    result = _resolver(tmp_path).resolve(question)

    assert result.question_type is QuestionType.BROAD_GROUP
    assert result.slug is None
    assert tag_value in result.matched_tags.get(tag_type, [])


def test_production_disability_assistance_is_not_named_alias():
    result = SchemeResolver().resolve(
        "What kinds of government assistance are available for persons with disabilities?"
    )

    assert result.question_type is QuestionType.BROAD_GROUP
    assert result.slug is None


@pytest.mark.parametrize(
    "question, tag_type, tag_value",
    [
        ("किसानों के लिए कौन सी योजनाएं हैं?", "beneficiary", "farmers"),
        ("किसानों को आय सहायता देने वाली कौन सी योजनाएं हैं?", "beneficiary", "farmers"),
        ("छात्रों के लिए कौन सी छात्रवृत्ति योजनाएं हैं?", "beneficiary", "students"),
        ("महिलाओं के लिए कौन सी योजनाएं हैं?", "beneficiary", "women"),
        ("वरिष्ठ नागरिकों के लिए कौन सी पेंशन योजनाएं हैं?", "beneficiary", "senior-citizens"),
        ("दिव्यांग व्यक्तियों के लिए कौन सी योजनाएं हैं?", "eligibility_group", "differently-abled"),
        ("दिव्यांग व्यक्तियों के लिए कौन सी योजनाएं उपलब्ध हैं?", "eligibility_group", "differently-abled"),
        ("आवास के लिए कौन सी योजनाएं उपलब्ध हैं?", "policy_area", "housing"),
        ("आवास के लिए योजनाएं बताइए", "policy_area", "housing"),
        ("दिव्यांग व्यक्तियों के लिए योजनाएं बताइए", "eligibility_group", "differently-abled"),
        ("किसानों के लिए योजनाएं बताइए", "beneficiary", "farmers"),
        ("वरिष्ठ नागरिकों के लिए पेंशन योजना बताइए", "beneficiary", "senior-citizens"),
    ],
)
def test_hindi_broad_group_questions(tmp_path, question, tag_type, tag_value):
    result = _resolver(tmp_path).resolve(question)

    assert result.question_type is QuestionType.BROAD_GROUP
    assert tag_value in result.matched_tags.get(tag_type, [])