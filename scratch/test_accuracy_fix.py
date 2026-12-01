"""
Regression and verification test for RAG scheme isolation & accuracy improvements.
Verifies:
1. SchemeResolver routing (named scheme, Hindi, comparison, broad group, ambiguous)
2. Filtered retrieval (guarantees 0% cross-scheme chunks when slug_filter is set)
3. Answer pipeline isolation & citation enforcement
"""
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from unittest.mock import MagicMock, patch

from resolve import SchemeResolver, QuestionType
from retrieve import retrieve
from answer import AnswerGenerator, AnswerResult


def test_resolver():
    print("\n--- Testing SchemeResolver ---")
    resolver = SchemeResolver()

    # 1. Named scheme English
    r1 = resolver.resolve("What are the benefits of PM-KISAN?")
    assert r1.question_type == QuestionType.NAMED_SCHEME, f"Expected NAMED_SCHEME, got {r1.question_type}"
    assert r1.slug == "pm-kisan", f"Expected 'pm-kisan', got {r1.slug}"
    print("  [PASS] PM-KISAN English -> pm-kisan")

    # 2. Named scheme Hindi
    r2 = resolver.resolve("प्रधानमंत्री किसान सम्मान निधि के लाभ क्या हैं?")
    assert r2.question_type == QuestionType.NAMED_SCHEME, f"Expected NAMED_SCHEME, got {r2.question_type}"
    assert r2.slug == "pm-kisan", f"Expected 'pm-kisan', got {r2.slug}"
    print("  [PASS] PM-KISAN Hindi -> pm-kisan")

    # 3. Comparison
    r3 = resolver.resolve("Compare PM-KISAN and Namo Shetkari scheme")
    assert r3.question_type == QuestionType.COMPARISON, f"Expected COMPARISON, got {r3.question_type}"
    assert "pm-kisan" in r3.candidate_slugs, f"Expected 'pm-kisan' in {r3.candidate_slugs}"
    assert any("shetkari" in s for s in r3.candidate_slugs), f"Expected shetkari in {r3.candidate_slugs}"
    print(f"  [PASS] Comparison -> candidate slugs {sorted(r3.candidate_slugs)}")

    # 4. Broad group
    r4 = resolver.resolve("What schemes are available for farmers?")
    assert r4.question_type == QuestionType.BROAD_GROUP, f"Expected BROAD_GROUP, got {r4.question_type}"
    assert "farmers" in r4.matched_tags.get("beneficiary", []), f"Expected 'farmers' tag in {r4.matched_tags}"
    print(f"  [PASS] Broad group -> tags {r4.matched_tags}")

    # 5. Ambiguous / unrelated
    r5 = resolver.resolve("What is the price of a cricket bat in Mumbai?")
    assert r5.question_type == QuestionType.AMBIGUOUS, f"Expected AMBIGUOUS, got {r5.question_type}"
    print("  [PASS] Ambiguous / unrelated -> AMBIGUOUS")


def test_filtered_retrieval():
    print("\n--- Testing Filtered Retrieval ---")
    # Query with a slug filter
    chunks, best_score = retrieve(
        "What are the benefits of PM-KISAN?",
        slug_filter={"pm-kisan"},
    )
    print(f"  Retrieved {len(chunks)} chunks with slug_filter={{'pm-kisan'}}, best_score={best_score:.4f}")
    for c in chunks:
        assert c["slug"] == "pm-kisan", f"Leaked slug {c['slug']} when filtered to pm-kisan!"
    print("  [PASS] 100% chunks belong to allowed slug 'pm-kisan' (0% leakage)")


def test_answer_citation_enforcement():
    print("\n--- Testing Answer Citation Boundary Enforcement ---")
    generator = AnswerGenerator()

    # Case A: Normal generation with named scheme
    # Mock LLM to return an answer citing passage [1]
    mock_llm = MagicMock()
    mock_llm.generate_with_citations.return_value = "PM-KISAN provides Rs 6000 per year [1]."
    generator.llm = mock_llm

    result = generator.generate("What are the benefits of PM-KISAN?")
    print(f"  Clean citation result: abstained={result.abstained}, citations={len(result.citations)}")
    for c in result.citations:
        assert c["slug"] == "pm-kisan", f"Cross-scheme citation found: {c['slug']}"
    print("  [PASS] Citations match target scheme")

    # Case B: Cross-scheme contamination rejection
    # If LLM somehow cites a passage belonging to another scheme:
    mock_llm.generate_with_citations.return_value = "This gives benefits under Namo Shetkari [1]."
    # Simulate context containing a contaminated chunk
    with patch.object(
        generator, "_format_context",
        return_value=(
            "[1] Namo Shetkari (Maharashtra), Benefits\nSome text",
            [{"slug": "namo-shetkari-mahasanman-nidhi-yojana", "scheme": "Namo Shetkari", "section": "Benefits",
              "url": "http://example.com", "retrieved": "2026-01-01", "score": 0.8}]
        )
    ):
        result_contaminated = generator.generate("What are the benefits of PM-KISAN?")
        print(f"  Contaminated test result: abstained={result_contaminated.abstained}, reason={result_contaminated.abstain_reason}")
        assert result_contaminated.abstained is True, "Expected abstention on cross-scheme contamination!"
        assert result_contaminated.abstain_reason == "cross_scheme_contamination"
        assert len(result_contaminated.citations) == 0
        print("  [PASS] Successfully rejected cross-scheme contamination and abstained")


if __name__ == "__main__":
    test_resolver()
    test_filtered_retrieval()
    test_answer_citation_enforcement()
    print("\nAll accuracy and regression tests passed successfully!")
