"""
Scheme resolver: maps a user question to a scheme slug, a set of slugs,
tag-based candidates, or a broad/ambiguous search.

Used by answer.py BEFORE calling retrieve() so retrieval can be
restricted to the relevant scheme(s) for named-scheme questions.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional


class QuestionType(Enum):
    NAMED_SCHEME = "named_scheme"   # user named exactly one scheme
    COMPARISON   = "comparison"     # user named two or more schemes to compare
    BROAD_GROUP  = "broad_group"    # user asked about a group/topic (farmers, students …)
    AMBIGUOUS    = "ambiguous"      # no confident match — fall back to global search


@dataclass
class ResolvedQuestion:
    question_type: QuestionType
    slug: Optional[str] = None                  # for NAMED_SCHEME
    candidate_slugs: set[str] = field(default_factory=set)   # for COMPARISON
    matched_tags: dict[str, list[str]] = field(default_factory=dict)  # for BROAD_GROUP
    raw_match: Optional[str] = None             # the matched alias text


# ---------------------------------------------------------------------------
# Keyword tables for broad-group detection
# ---------------------------------------------------------------------------

_COMPARISON_KEYWORDS = frozenset([
    "compare", "comparison", "difference between", "differences between",
    "vs", "versus", "which is better", "contrast",
    "तुलना", "अंतर", "बनाम",
])

_GROUP_KEYWORD_TO_TAGS: list[tuple[re.Pattern, dict]] = [
    (re.compile(r"\bfarmer[s]?\b|\bkisan\b|\bagricultur(e|al)\b|किसान\w*|\bकृषि\b", re.I),
     {"beneficiary": ["farmers"], "policy_area": ["agriculture"]}),
    (re.compile(r"\bstudent[s]?\b|\bscholars?ship\b|\beducation\b|छात्र\w*|छात्रवृत्ति|विद्यार्थी\w*|\bशिक्षा\b", re.I),
     {"beneficiary": ["students"], "policy_area": ["education"]}),
    (re.compile(r"\bwomen?\b|\bgirls?\b|\bmahila\b|महिला\w*|लड़की\w*|बालिका\w*", re.I),
     {"beneficiary": ["women"]}),
    (re.compile(r"\bhealth\b|\bmedical\b|\bhospital\b|\btreatment\b|स्वास्थ्य|अस्पताल|इलाज", re.I),
     {"policy_area": ["healthcare"]}),
    (re.compile(r"\bhousing\b|\bhouse\b|\bawas\b|\bshelter\b|आवास", re.I),
     {"policy_area": ["housing"]}),
    (re.compile(r"\bemployment\b|\bjob[s]?\b|\bskill[s]?\b|\brozgar\b|रोजगार|नौकरी|कौशल", re.I),
     {"policy_area": ["employment"]}),
    (re.compile(r"\bSC\b|\bScheduled Caste\b|\bdalit\b|अनुसूचित जाति", re.I),
     {"eligibility_group": ["SC"]}),
    (re.compile(r"\bST\b|\bScheduled Tribe\b|\btribal\b|अनुसूचित जनजाति", re.I),
     {"eligibility_group": ["ST"]}),
    (re.compile(r"\bOBC\b|\bOther Backward Class\b|अन्य पिछड़ा वर्ग|पिछड़ा वर्ग", re.I),
     {"eligibility_group": ["OBC"]}),
    (re.compile(r"\bEWS\b|\beconomically weaker\b", re.I),
     {"eligibility_group": ["EWS"]}),
    (re.compile(r"\bBPL\b|\bbelow poverty\b|\bpoverty line\b", re.I),
     {"eligibility_group": ["BPL"]}),
    (re.compile(r"\bsenior citizen[s]?\b|\belderly\b|\bold age\b|\bvridha\b|वरिष्ठ नागरिक\w*|\bवृद्ध\w*|\bबुजुर्ग\w*", re.I),
     {"beneficiary": ["senior-citizens"]}),
    (re.compile(
        r"\bdisabilit\w*\b|\bdisabled\b|\bPWD\b|\bdifferently.?abled\b"
        r"|\bhandicapped\b|\bviklang\b|दिव्यांग\w*|विकलांग\w*",
        re.I,
    ),
     {"eligibility_group": ["differently-abled"]}),
    (re.compile(r"\bspecial needs?\b|\bCWSN\b|\bdivyang(?:jan)?\b|विशेष आवश्यकता\w*", re.I),
     {"beneficiary": ["children"], "eligibility_group": ["differently-abled"]}),
    (re.compile(r"\bfisher(man|men|folk|ies)\b|\bmachhua\b", re.I),
     {"beneficiary": ["fishermen"]}),
    (re.compile(r"\bartisan[s]?\b|\bcraft(sman|smen)?\b|\bweaver[s]?\b", re.I),
     {"beneficiary": ["artisans"]}),
    (re.compile(r"\bentrepreneur[s]?\b|\bstart.?up[s]?\b|\bMSME\b", re.I),
     {"beneficiary": ["entrepreneurs"]}),
]

# Phrases that signal "looking for a list/options" rather than a named scheme.
# Besides "schemes for ...", cover common list-intent forms such as
# "what/which schemes ...", "schemes that provide ...", and Hindi
# "कौन सी ... योजना" / "... के लिए योजना ..." word orders.
_BROAD_PHRASES = re.compile(
    r"\bschemes?\b[^?.!]*\bfor\b|\byojana(?:s|en)?\b[^?.!]*\bfor\b"
    r"|\b(?:which|what)\s+schemes?\b|\blist\s+of\s+schemes?\b"
    r"|\bschemes?\s+(?:that|which|who)\b"
    r"|\bschemes?\s+(?:that\s+|which\s+|who\s+)?"
    r"(?:help|support|assist|provid|benefit|serv)\w*\b"
    r"|\b(?:any|some|more)\s+schemes?\b"
    r"|\b(?:assistance|support|benefits?|help|programs?)\b[^?.!]*\b(?:for|to)\b"
    r"|\bkaun\s+si\s+yojana\b|\bkaunsi\s+yojana\b|\bkoi\s+yojana\b"
    r"|\bkya\s+koi\s+yojana\b"
    r"|कौन\s*सी\b[^?.!]*?योजना\w*"
    r"|कौन\s*सा\b[^?.!]*?योजना\w*"
    r"|योजना\w*[^?.!]*?(?:के\s+लिए|हेतु)\b"
    r"|(?:के\s+लिए|हेतु)\b[^?.!]*?योजना\w*"
    r"|\byojana\w*\b[^?.!]*?\b(?:ke\s+liye|hetu)\b"
    r"|\b(?:ke\s+liye|hetu)\b[^?.!]*?\byojana\w*"
    r"|योजना\w*\s+(?:बताइए|बताएं|बताइये|बताओ|सुनाइए|सुझाएं|उपलब्ध)"
    r"|\byojana\w*\s+(?:batao|bataiye|bataye|batayen|uplabdh)\b",
    re.I,
)

# Aliases that describe a category rather than a specific scheme. They must
# not capture an otherwise ambiguous question just because they appear in the
# generated alias table.
_GENERIC_ALIASES = frozenset({
    "scheme", "yojana", "yojna",
    "pension", "pension scheme", "pension yojana",
    "housing", "housing scheme", "awas", "awas yojana",
    "farmer", "farmers", "farmer scheme", "kisan", "kisan scheme",
    "kisan yojana", "financial assistance", "financial assistance scheme",
    "scholarship", "scholarship scheme", "education scheme",
    "health scheme", "insurance scheme", "loan scheme",
    "employment scheme", "women scheme", "mahila yojana",
    "old age pension", "old age pension scheme", "disability scheme",
    "special need", "special needs",
})


_HINDI_SCHEME_TERMS: dict[str, str] = {
    "प्रधानमंत्री": "pradhan mantri",
    "प्रधान मंत्री": "pradhan mantri",
    "मुख्यमंत्री": "mukhyamantri",
    "मुख्य मंत्री": "mukhyamantri",
    "किसान": "kisan",
    "सम्मान": "samman",
    "निधि": "nidhi",
    "योजना": "yojana",
    "अटल": "atal",
    "पेंशन": "pension",
    "सुकन्या": "sukanya",
    "समृद्धि": "samriddhi",
    "आयुष्मान": "ayushman",
    "भारत": "bharat",
    "क्रेडिट": "credit",
    "कार्ड": "card",
    "छात्रवृत्ति": "scholarship",
    "आवास": "awas",
    "आरोग्य": "arogya",
    "राशन": "ration",
}


def _normalize(s: str) -> str:
    """Lowercase, NFC-normalize, replace common Hindi scheme words, collapse whitespace and dashes."""
    s = unicodedata.normalize("NFC", s.lower().strip())
    for h_word, l_word in _HINDI_SCHEME_TERMS.items():
        s = s.replace(h_word, l_word)
    s = re.sub(r"[-_]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


class SchemeResolver:
    """
    Resolves a user question to a QuestionType and associated slug(s) or tags.

    Parameters
    ----------
    alias_path : str
        Path to data/scheme_aliases.json (alias → slug).
    tags_path : str
        Path to data/scheme_tags.json (slug → tag dict).
    """

    def __init__(
        self,
        alias_path: str = "data/scheme_aliases.json",
        tags_path: str = "data/scheme_tags.json",
    ) -> None:
        self._aliases = self._load_json(alias_path, "alias")
        self._tags = self._load_json(tags_path, "tag")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def resolve(self, question: str) -> ResolvedQuestion:
        """
        Determine the type and target of a user question.

        Returns a ResolvedQuestion with:
        - NAMED_SCHEME + slug  → restrict retrieval to that slug
        - COMPARISON + candidate_slugs → restrict retrieval to those slugs
        - BROAD_GROUP + matched_tags → use tags to filter candidate slugs
        - AMBIGUOUS → no restriction, fall back to global FAISS search
        """
        q_norm = _normalize(question)

        # 1. Comparison check (before single-name so "X vs Y" works)
        result = self._check_comparison(q_norm)
        if result:
            return result

        # 2. Broad-list phrasing takes precedence when a recognized group is present.
        #    This prevents aliases such as "special needs" from collapsing a
        #    beneficiary-group question into one scheme.
        if _BROAD_PHRASES.search(question):
            result = self._check_broad_group(question)
            if result:
                return result

        # 3. Single named scheme — highest priority after comparison.
        #    If the user named a scheme, don't fall through to broad_group.
        result = self._check_named_scheme(q_norm)
        if result:
            return result

        # 4. Broad group / topic — only when no specific scheme was identified
        result = self._check_broad_group(question)
        if result:
            return result

        # 4. Fallback
        return ResolvedQuestion(question_type=QuestionType.AMBIGUOUS)

    def slugs_for_tags(self, matched_tags: dict[str, list[str]]) -> set[str]:
        """
        Return slugs whose reviewed tags match ALL tag types in matched_tags.
        Only uses reviewed=True tags.
        """
        result: set[str] = set()
        for slug, tag_dict in self._tags.items():
            if not tag_dict.get("reviewed", False):
                continue
            match = True
            for tag_type, want_values in matched_tags.items():
                scheme_values = set(tag_dict.get(tag_type, []))
                if not any(v in scheme_values for v in want_values):
                    match = False
                    break
            if match:
                result.add(slug)
        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_json(path: str, description: str) -> dict:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(
                f"Scheme {description} file not found: {p}. "
                "Restore the resolver artifacts or update config.yaml."
            )
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Scheme {description} file must contain a JSON object: {p}")
        return data

    def _check_comparison(self, q_norm: str) -> Optional[ResolvedQuestion]:
        """Return COMPARISON if two or more scheme names found with comparison keywords."""
        has_cmp_kw = any(kw in q_norm for kw in _COMPARISON_KEYWORDS)
        if not has_cmp_kw:
            return None
        matched: set[str] = set()
        for alias, slug in self._aliases.items():
            if alias in _GENERIC_ALIASES:
                continue
            if alias in q_norm:
                matched.add(slug)
                if len(matched) >= 4:
                    break  # sanity cap
        if len(matched) >= 2:
            return ResolvedQuestion(
                question_type=QuestionType.COMPARISON,
                candidate_slugs=matched,
            )
        return None

    def _check_named_scheme(self, q_norm: str) -> Optional[ResolvedQuestion]:
        """Return NAMED_SCHEME for the longest alias match in the question.

        Short aliases (≤ 3 words) are matched with word boundaries to avoid
        false positives from sub-phrase matches like 'farmers' or 'women in india'.
        Long aliases (≥ 4 words) use substring matching since they are
        specific enough to be unambiguous.
        """
        # Aliases are stored sorted longest-first (see build_aliases.py)
        for alias, slug in self._aliases.items():
            if alias in _GENERIC_ALIASES:
                continue
            word_count = len(alias.split())
            if word_count >= 4:
                # Long alias: substring is specific enough
                if alias in q_norm:
                    return ResolvedQuestion(
                        question_type=QuestionType.NAMED_SCHEME,
                        slug=slug,
                        raw_match=alias,
                    )
            else:
                # Short alias: require word-boundary match
                pattern = r"(?<!\w)" + re.escape(alias) + r"(?!\w)"
                if re.search(pattern, q_norm):
                    return ResolvedQuestion(
                        question_type=QuestionType.NAMED_SCHEME,
                        slug=slug,
                        raw_match=alias,
                    )
        return None

    def _check_broad_group(self, question: str) -> Optional[ResolvedQuestion]:
        """Return BROAD_GROUP if the question matches a known group keyword.

        Skipped if the question contains a specific scheme abbreviation that
        would otherwise trigger a group keyword (e.g. 'PM-KISAN' contains
        'kisan' but is a specific scheme, not a broad group question).
        """
        # Strip known scheme abbreviations so their substrings don't
        # accidentally trigger a group match.
        question_stripped = re.sub(
            r"\b(?:PM[- ]?KISAN|PMKISAN|PMEGP|PMAY|PMJAY|PMSBY|APY"
            r"|KCC|MNREGS?|NREGA|JNVST|KVPY|NPS|PMJJBY)\b",
            " ",
            question,
            flags=re.I,
        )

        merged_tags: dict[str, set] = {}
        found_any = False

        for pattern, tags in _GROUP_KEYWORD_TO_TAGS:
            if pattern.search(question_stripped):
                found_any = True
                for tag_type, values in tags.items():
                    merged_tags.setdefault(tag_type, set()).update(values)

        if found_any:
            return ResolvedQuestion(
                question_type=QuestionType.BROAD_GROUP,
                matched_tags={k: sorted(v) for k, v in merged_tags.items()},
            )
        return None


# ---------------------------------------------------------------------------
# CLI smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    resolver = SchemeResolver()

    test_cases = [
        "What are the benefits of PM-KISAN?",
        "प्रधानमंत्री किसान सम्मान निधि के लाभ क्या हैं?",
        "Compare PM-KISAN and Namo Shetkari scheme",
        "What schemes are available for farmers?",
        "List of schemes for SC students",
        "What is the eligibility for Ayushman Bharat?",
        "Schemes for women in India",
        "What is the price of rice in Mumbai?",
        "Tell me about Kisan Credit Card",
    ]

    for q in test_cases:
        r = resolver.resolve(q)
        detail = ""
        if r.slug:
            detail = f"slug={r.slug!r}"
        elif r.candidate_slugs:
            detail = f"slugs={sorted(r.candidate_slugs)}"
        elif r.matched_tags:
            detail = f"tags={r.matched_tags}"
        print(f"[{r.question_type.value:<14}] {detail}")
        print(f"  Q: {q}")
        print()
