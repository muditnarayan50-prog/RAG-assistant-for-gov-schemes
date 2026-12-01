"""
Seed data/scheme_tags.json from schemes_clean.json.

Produces a first-pass, auto-generated tag file. All entries are marked
reviewed=false. Human review is required before tags are used in routing.

Usage:
    python scratch/seed_tags.py
    # Then review data/scheme_tags.json and set "reviewed": true per scheme.
"""
import json
import re
from pathlib import Path


# Map myScheme category strings → (tag_type, tag_slug)
CATEGORY_TAG_MAP: list[tuple[str, str, str]] = [
    # (substring to match in category, tag_type, tag_slug)
    ("Agriculture", "policy_area", "agriculture"),
    ("Education", "policy_area", "education"),
    ("Health", "policy_area", "healthcare"),
    ("Housing", "policy_area", "housing"),
    ("Skills", "policy_area", "employment"),
    ("Employment", "policy_area", "employment"),
    ("Business", "policy_area", "entrepreneurship"),
    ("Social welfare", "policy_area", "social-welfare"),
    ("Women", "beneficiary", "women"),
    ("Banking", "policy_area", "financial-services"),
    ("Transport", "policy_area", "transport"),
    ("Science", "policy_area", "technology"),
    ("Sports", "policy_area", "sports"),
    ("Travel", "policy_area", "tourism"),
    ("Utility", "policy_area", "sanitation"),
    ("Public Safety", "policy_area", "law-justice"),
]

# Map beneficiary strings → tag_slug
BENEFICIARY_TAG_MAP: dict[str, tuple[str, str]] = {
    "Individual": ("beneficiary", "individual"),
    "Family": ("beneficiary", "family"),
    "Self Help Groups (SHGS)": ("beneficiary", "self-help-groups"),
    "Joint Liability Groups (JLGS)": ("beneficiary", "joint-liability-groups"),
    "Business Entity": ("beneficiary", "business"),
    "Industries": ("beneficiary", "industries"),
    "Institution": ("beneficiary", "institution"),
    "University / Institution": ("beneficiary", "institution"),
    "NGO": ("beneficiary", "ngo"),
    "Artists": ("beneficiary", "artists"),
    "Sportsperson": ("beneficiary", "sportsperson"),
    "Journalist": ("beneficiary", "journalist"),
    "Safai Karamchari": ("beneficiary", "safai-karamchari"),
    "Village": ("beneficiary", "village"),
    "State Government": ("beneficiary", "state-government"),
    "Government Organisation": ("beneficiary", "government-org"),
    "Trust": ("beneficiary", "trust"),
    "Registered Societies": ("beneficiary", "registered-society"),
}

# Eligibility groups detected in scheme text
ELI_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bSC\b|\bScheduled Caste", re.I), "SC"),
    (re.compile(r"\bST\b|\bScheduled Tribe", re.I), "ST"),
    (re.compile(r"\bOBC\b|\bOther Backward Class", re.I), "OBC"),
    (re.compile(r"\bEWS\b|\beconomically weaker section", re.I), "EWS"),
    (re.compile(r"\bBPL\b|\bbelow poverty line", re.I), "BPL"),
    (re.compile(r"\bPWD\b|\bdifferently.?abled|\bdisabilit", re.I), "differently-abled"),
    (re.compile(r"\bminority\b", re.I), "minority"),
    (re.compile(r"\bwidow\b", re.I), "widow"),
    (re.compile(r"\borphan\b", re.I), "orphan"),
]

# Beneficiary detected in scheme text (supplementing beneficiaries field)
TEXT_BEN_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bfarmer[s]?\b|\bkisan\b|\bagricultur", re.I), "farmers"),
    (re.compile(r"\bstudent[s]?\b|\bscholars?ship\b", re.I), "students"),
    (re.compile(r"\bwomen?\b|\bwoman\b|\bgirl[s]?\b", re.I), "women"),
    (re.compile(r"\bchild(ren)?\b|\bkid[s]?\b", re.I), "children"),
    (re.compile(r"\bsenior citizen[s]?\b|\belderly\b|\bold age\b", re.I), "senior-citizens"),
    (re.compile(r"\bfisher(man|men|folk)\b", re.I), "fishermen"),
    (re.compile(r"\bartisan[s]?\b|\bcraft(sman|smen)\b|\bweaver[s]?\b", re.I), "artisans"),
    (re.compile(r"\bworker[s]?\b|\blabour[ers]?\b|\blabourer[s]?\b", re.I), "workers"),
    (re.compile(r"\bentrepreneur[s]?\b|\bstart.?up\b", re.I), "entrepreneurs"),
    (re.compile(r"\bpregnant\b|\bmaternity\b", re.I), "pregnant-women"),
]


def coverage_from_level(level: str, state: str) -> list[str]:
    lv = level.lower()
    if "central" in lv:
        return ["central"]
    if "state" in lv or "ut" in lv:
        tags = ["state"]
        if state:
            tags.append(state.lower().replace(" ", "-")[:20])
        return tags
    return []


def seed_tags(
    schemes_path: str = "data/schemes_clean.json",
    out_path: str = "data/scheme_tags.json",
) -> None:
    schemes = json.loads(Path(schemes_path).read_text(encoding="utf-8"))
    result: dict = {}

    for s in schemes:
        slug = s.get("slug", "")
        if not slug:
            continue

        policy_areas: set[str] = set()
        beneficiaries: set[str] = set()
        eligibility_groups: set[str] = set()
        coverage = coverage_from_level(s.get("level", ""), s.get("state", ""))

        # From categories
        for cat in s.get("categories", []):
            for substr, tag_type, tag_slug in CATEGORY_TAG_MAP:
                if substr.lower() in cat.lower():
                    if tag_type == "policy_area":
                        policy_areas.add(tag_slug)
                    elif tag_type == "beneficiary":
                        beneficiaries.add(tag_slug)

        # From beneficiaries field
        for ben in s.get("beneficiaries", []):
            if ben in BENEFICIARY_TAG_MAP:
                tt, ts = BENEFICIARY_TAG_MAP[ben]
                if tt == "beneficiary":
                    beneficiaries.add(ts)

        # From scheme text — richer signal for farmers/students etc.
        text_corpus = " ".join(filter(None, [
            s.get("brief", ""), s.get("eligibility", ""), s.get("benefits", "")
        ]))[:3000]  # limit to 3k chars per scheme

        for pattern, tag_slug in TEXT_BEN_PATTERNS:
            if pattern.search(text_corpus):
                beneficiaries.add(tag_slug)

        for pattern, tag_slug in ELI_PATTERNS:
            if pattern.search(text_corpus):
                eligibility_groups.add(tag_slug)

        result[slug] = {
            "beneficiary": sorted(beneficiaries),
            "eligibility_group": sorted(eligibility_groups),
            "policy_area": sorted(policy_areas),
            "coverage": coverage,
            "reviewed": False,          # must be reviewed before use in routing
            "auto_generated": True,
        }

    out = Path(out_path)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Seeded tags for {len(result)} schemes → {out}")

    # Print a quick summary
    has_farmer = sum(1 for v in result.values() if "farmers" in v["beneficiary"])
    has_student = sum(1 for v in result.values() if "students" in v["beneficiary"])
    has_women = sum(1 for v in result.values() if "women" in v["beneficiary"])
    print(f"  farmers tag: {has_farmer} schemes")
    print(f"  students tag: {has_student} schemes")
    print(f"  women tag: {has_women} schemes")


if __name__ == "__main__":
    seed_tags()
