"""Quick inspection of schemes_clean.json for alias/tag generation."""
import json
from pathlib import Path

schemes = json.loads(Path("data/schemes_clean.json").read_text(encoding="utf-8"))
print(f"Total schemes: {len(schemes)}")
print("Sample scheme keys:", list(schemes[0].keys()))

s = schemes[0]
print("\nname:", s.get("name"))
print("short_title:", s.get("short_title"))
print("slug:", s.get("slug"))
print("beneficiaries:", s.get("beneficiaries"))
print("categories:", s.get("categories"))
print("level:", s.get("level"))
print("state:", s.get("state"))

# PM-KISAN check
pm = [s for s in schemes if "kisan" in (s.get("name") or "").lower() or "kisan" in (s.get("slug") or "").lower()]
print(f"\nSchemes with kisan ({len(pm)}):")
for x in pm[:6]:
    print(f"  slug={x['slug']!r}  name={x['name'][:70]!r}")

# Beneficiaries
all_bens = set()
for s in schemes:
    for b in s.get("beneficiaries", []):
        all_bens.add(b)
print("\nAll beneficiary values:", sorted(all_bens)[:40])

# Short titles
with_short = [s for s in schemes if s.get("short_title")]
print(f"\nSchemes with short_title: {len(with_short)} / {len(schemes)}")
for x in with_short[:8]:
    print(f"  slug={x['slug']!r}  short={x['short_title']!r}")
