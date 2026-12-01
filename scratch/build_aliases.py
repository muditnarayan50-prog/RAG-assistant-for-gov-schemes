"""
Build data/scheme_aliases.json from schemes_clean.json.

Generates a flat dict: alias_string -> slug
covering full names, short titles, slugs, and common variant spellings.
Run once after any new schemes_clean.json is produced.

Usage:
    python scratch/build_aliases.py
"""
import json
import re
import unicodedata
from pathlib import Path


def normalize(s: str) -> str:
    """Lowercase, collapse whitespace, strip punctuation noise."""
    s = s.lower().strip()
    # Normalize unicode (e.g. Hindi full stops, dashes)
    s = unicodedata.normalize("NFC", s)
    # Collapse multiple spaces/dashes/underscores to single space
    s = re.sub(r"[-_]+", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()



# Common English words that appear as short scheme abbreviations but would
# match generic query words — exclude them from the alias table.
_STOPWORDS = frozenset({
    "all", "and", "are", "for", "ers", "mes", "pric", "the", "of",
    "in", "to", "a", "an", "is", "it", "be", "or", "on", "at",
    "as", "by", "do", "if", "no", "so", "up", "us", "we",
    "new", "old", "per", "get", "set", "out", "one", "two",
    "can", "may", "net", "off", "own", "age", "aid", "act",
    "him", "his", "her", "she", "our", "its", "had", "has",
    "not", "but", "yet", "nor", "any", "few", "far", "big",
    "isa", "ims", "has", "res", "sup", "sub",  # collision-prone 3-char slugs
})


def add(aliases: dict, key: str, slug: str) -> None:
    """Add alias only if key is non-empty, long enough, and not a stopword."""
    key = normalize(key)
    # Minimum 5 chars to avoid matching generic short words in queries
    if not key or len(key) < 5:
        return
    if key in _STOPWORDS:
        return
    # First writer wins; don't overwrite existing slug mapping
    if key not in aliases:
        aliases[key] = slug


def build_aliases(schemes_path: str = "data/schemes_clean.json",
                  out_path: str = "data/scheme_aliases.json") -> None:
    schemes = json.loads(Path(schemes_path).read_text(encoding="utf-8"))
    aliases: dict[str, str] = {}

    for s in schemes:
        slug = s.get("slug", "")
        if not slug:
            continue

        name = s.get("name", "")
        short = s.get("short_title", "").strip()

        # Slug itself
        add(aliases, slug, slug)
        # Slug without hyphens ("pmkisan" style)
        add(aliases, slug.replace("-", ""), slug)

        # Full name
        add(aliases, name, slug)

        # Short title (original casing and lowercase)
        if short and short != slug.upper():
            add(aliases, short, slug)
            # Variants: "PM-KISAN" → "pm kisan", "pmkisan"
            add(aliases, short.replace("-", " "), slug)
            add(aliases, short.replace("-", ""), slug)
            add(aliases, short.replace(" ", ""), slug)

        # Name without parenthetical suffixes: "Foo Scheme (State)" → "foo scheme"
        name_clean = re.sub(r"\s*\(.*?\)\s*$", "", name).strip()
        if name_clean and name_clean != name:
            add(aliases, name_clean, slug)

        # Drop "Scheme" / "Yojana" / "Yojna" suffix variants
        for suffix in [" scheme", " yojana", " yojna", " योजना"]:
            if normalize(name).endswith(suffix):
                base = normalize(name)[: -len(suffix)].strip()
                add(aliases, base, slug)
            if name_clean and normalize(name_clean).endswith(suffix):
                base = normalize(name_clean)[: -len(suffix)].strip()
                add(aliases, base, slug)

        # Hindi tags field (myScheme sometimes stores Hindi name in tags)
        for tag in s.get("tags", []):
            if tag and any(ord(c) > 0x0900 for c in tag):  # contains Devanagari
                add(aliases, tag, slug)

        # Sub-phrase extraction: add every consecutive 2-3 word window from the
        # name that contains at least one capitalized proper-noun word (not just
        # generic title-case). This lets "Namo Shetkari" and "Ayushman Bharat"
        # resolve without storing generic phrases like "farmers scheme".
        _GENERIC_WORDS = frozenset({
            "scheme", "yojana", "yojna", "under", "for", "and", "the",
            "of", "in", "to", "at", "by", "on", "a", "an", "is", "are",
            "national", "state", "central", "india", "government", "govt",
            "ministry", "department", "board", "committee", "authority",
            # Demographic / group descriptors — specific enough to match queries
            # but NOT specific enough to identify a single scheme
            "women", "woman", "girl", "girls", "men", "man", "children", "child",
            "student", "students", "farmer", "farmers", "worker", "workers",
            "sc", "st", "obc", "ews", "bpl", "pwd", "youth", "youth",
            "individual", "family", "citizen", "citizens", "beneficiary",
            "poor", "weaker", "section", "group", "community", "people",
        })
        # Prepositions/conjunctions that make a phrase ambiguous at the start
        _LEADING_STOPWORDS = frozenset({
            "for", "of", "in", "to", "at", "by", "on", "and", "the",
            "under", "from", "with", "about", "into", "onto",
            "scheme", "schemes", "yojana", "yojanas", "a", "an",
        })
        # Only use original (un-normalized) name for proper-noun check
        orig_words = name.split()
        for window_size in (2, 3):
            for start in range(len(orig_words) - window_size + 1):
                window_orig = orig_words[start: start + window_size]
                phrase_norm = normalize(" ".join(window_orig))
                phrase_words = set(phrase_norm.split())
                non_generic = phrase_words - _GENERIC_WORDS
                # Require ALL content words (non-generic, non-stopword) to be
                # Title-cased proper nouns.  This keeps "Namo Shetkari" but drops
                # "SC Students", "women in", "farmers scheme", etc.
                content_words = [
                    w for w in window_orig
                    if w and normalize(w) not in (_GENERIC_WORDS | _LEADING_STOPWORDS)
                ]
                all_proper = bool(content_words) and all(w[0].isupper() for w in content_words)
                if all_proper and len(phrase_norm) >= 8:
                    # Skip phrases that begin with a preposition/conjunction
                    first_word = phrase_norm.split()[0] if phrase_norm else ""
                    if first_word not in _LEADING_STOPWORDS:
                        add(aliases, phrase_norm, slug)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Sort by alias length descending so the resolver can match longest first
    ordered = dict(sorted(aliases.items(), key=lambda x: (-len(x[0]), x[0])))
    out.write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Built {len(aliases)} aliases for {len(schemes)} schemes → {out}")


if __name__ == "__main__":
    build_aliases()
