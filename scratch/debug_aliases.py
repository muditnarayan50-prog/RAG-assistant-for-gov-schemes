"""Debug: show which alias is matching for each test question."""
import json, re, unicodedata
from pathlib import Path

aliases = json.loads(Path("data/scheme_aliases.json").read_text(encoding="utf-8"))

def normalize(s):
    s = unicodedata.normalize("NFC", s.lower().strip())
    s = re.sub(r"[-_]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()

TESTS = [
    "What schemes are available for farmers?",
    "List of schemes for SC students",
    "Schemes for women in India",
]

for q in TESTS:
    q_norm = normalize(q)
    print(f"\nQ: {q}")
    print(f"  q_norm: {q_norm}")
    for alias, slug in aliases.items():
        word_count = len(alias.split())
        if word_count >= 4:
            if alias in q_norm:
                print(f"  MATCH (len={word_count}): alias={alias!r} -> {slug}")
                break
        else:
            pattern = r"(?<!\w)" + re.escape(alias) + r"(?!\w)"
            if re.search(pattern, q_norm):
                print(f"  MATCH (len={word_count}): alias={alias!r} -> {slug}")
                break
    else:
        print("  No match")
