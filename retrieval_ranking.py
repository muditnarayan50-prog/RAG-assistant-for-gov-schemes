"""Retrieval ranking helpers for scheme diversification and ordering."""
import re
from typing import Any, Dict, List, Optional, Sequence


_SECTION_INTENT_PATTERNS = (
    ("benefits", re.compile(r"benefit|support|pension|income", re.IGNORECASE)),
    ("eligibility", re.compile(r"eligib|पात्रता", re.IGNORECASE)),
    ("documents", re.compile(r"document|दस्तावेज", re.IGNORECASE)),
    ("application", re.compile(r"apply|application|आवेदन", re.IGNORECASE)),
    ("overview", re.compile(r"overview|about|क्या है", re.IGNORECASE)),
)


def detect_section_intent(question: str) -> Optional[str]:
    """Return the requested section category, or None for an unclear query."""
    for intent, pattern in _SECTION_INTENT_PATTERNS:
        if pattern.search(question):
            return intent
    return None


def prioritize_by_section(
    candidates: List[Dict[str, Any]],
    desired_sections: Sequence[str],
) -> List[Dict[str, Any]]:
    """Stably move requested sections first without altering their scores."""
    desired = set(desired_sections)
    if not desired:
        return candidates
    return [
        candidate for candidate in candidates
        if candidate.get("section") in desired
    ] + [
        candidate for candidate in candidates
        if candidate.get("section") not in desired
    ]


def diversify_by_scheme(
    candidates: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Return the best passage per scheme first, then remaining passages.

    Scheme order follows first appearance in the ranked input. Missing slugs
    are treated as distinct schemes, and duplicate IDs keep their first
    occurrence. All metadata is preserved.
    """
    if not candidates:
        return []

    seen_ids = set()
    deduped = []
    for index, candidate in enumerate(candidates):
        candidate_id = candidate.get("id")
        dedupe_key = (
            ("id", candidate_id)
            if candidate_id is not None else ("index", index)
        )
        if dedupe_key not in seen_ids:
            seen_ids.add(dedupe_key)
            deduped.append(candidate)

    if not deduped:
        return []

    scheme_keys = []
    for index, candidate in enumerate(deduped):
        slug = candidate.get("slug")
        scheme_keys.append(
            slug if slug is not None else ("missing", index)
        )

    first_taken = set()
    first_pass = []
    for candidate, scheme_key in zip(deduped, scheme_keys):
        if scheme_key not in first_taken:
            first_taken.add(scheme_key)
            first_pass.append(candidate)

    first_pass_ids = {id(candidate) for candidate in first_pass}
    remaining = [
        candidate for candidate in deduped
        if id(candidate) not in first_pass_ids
    ]
    return first_pass + remaining