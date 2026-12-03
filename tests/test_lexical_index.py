"""Offline tests for the FTS5 lexical sidecar and RRF fusion."""
import json

import pytest

from build_lexical_index import build_lexical_index, check_lexical_index
from retrieve import fuse_rrf, search_lexical


def _write_chunks(path, chunks):
    path.write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    return path


def _chunk(chunk_id, slug, text, section="Benefits"):
    return {
        "id": chunk_id,
        "slug": slug,
        "section": section,
        "text": text,
        "scheme": slug.title(),
        "url": f"https://example.test/{slug}",
        "retrieved": "2026-12-03",
    }


def test_build_search_and_scope_lexical_index(tmp_path):
    chunks_path = _write_chunks(
        tmp_path / "chunks.json",
        [
            _chunk("alpha::0", "alpha", "Pradhan Mantri Kisan Samman Nidhi income support"),
            _chunk("beta::0", "beta", "Atal Pension Yojana pension benefits"),
        ],
    )
    db_path = tmp_path / "lexical.sqlite3"

    metadata = build_lexical_index(chunks_path, db_path)
    checked = check_lexical_index(chunks_path, db_path)

    assert metadata["chunk_count"] == 2
    assert checked["fingerprint"] == metadata["fingerprint"]
    assert [hit["id"] for hit in search_lexical("Kisan", db_path, {"alpha"}, 10)] == [
        "alpha::0"
    ]
    assert search_lexical("Kisan", db_path, {"beta"}, 10) == []


def test_lexical_query_handles_punctuation_quotes_and_blank(tmp_path):
    chunks_path = _write_chunks(
        tmp_path / "chunks.json",
        [_chunk("alpha::0", "alpha", "Kisan income support benefits")],
    )
    db_path = tmp_path / "lexical.sqlite3"
    build_lexical_index(chunks_path, db_path)

    assert search_lexical('Kisan\'s "income"?!', db_path, None, 10)[0]["id"] == "alpha::0"
    assert search_lexical("   ", db_path, None, 10) == []
    assert search_lexical("?!...", db_path, None, 10) == []


def test_lexical_query_supports_devanagari_terms(tmp_path):
    chunks_path = _write_chunks(
        tmp_path / "chunks.json",
        [_chunk("alpha::0", "alpha", "किसान सम्मान निधि के लाभ")],
    )
    db_path = tmp_path / "lexical.sqlite3"
    build_lexical_index(chunks_path, db_path)

    assert [hit["id"] for hit in search_lexical("किसान", db_path, None, 10)] == [
        "alpha::0"
    ]


def test_large_scope_uses_temp_table_and_preserves_results(tmp_path):
    chunks = [
        _chunk(f"slug-{index}::0", f"slug-{index}", "common benefit")
        for index in range(501)
    ]
    chunks.append(_chunk("target::0", "target", "common benefit"))
    chunks_path = _write_chunks(tmp_path / "chunks.json", chunks)
    db_path = tmp_path / "lexical.sqlite3"
    build_lexical_index(chunks_path, db_path)

    allowed = {f"slug-{index}" for index in range(501)} | {"target"}
    hits = search_lexical("common", db_path, allowed, 1000)

    assert len(hits) == 502
    assert hits[-1]["id"] == "target::0"


def test_lexical_check_detects_stale_fingerprint(tmp_path):
    chunks = [_chunk("alpha::0", "alpha", "original text")]
    chunks_path = _write_chunks(tmp_path / "chunks.json", chunks)
    db_path = tmp_path / "lexical.sqlite3"
    build_lexical_index(chunks_path, db_path)

    chunks[0]["text"] = "changed text"
    _write_chunks(chunks_path, chunks)

    with pytest.raises(ValueError, match="fingerprint"):
        check_lexical_index(chunks_path, db_path)


def test_rrf_hand_calculated_scores_and_ranks():
    dense = [
        {"id": "a", "row_id": 0, "dense_score": 0.9},
        {"id": "b", "row_id": 1, "dense_score": 0.8},
    ]
    lexical = [
        {"id": "b", "row_id": 1, "lexical_score": -1.2},
        {"id": "c", "row_id": 2, "lexical_score": -0.8},
    ]

    fused = fuse_rrf(dense, lexical, rrf_constant=60, limit=3)

    assert [item["id"] for item in fused] == ["b", "a", "c"]
    assert fused[0]["rrf_score"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[0]["dense_rank"] == 2
    assert fused[0]["lexical_rank"] == 1
    assert fused[1]["rrf_score"] == pytest.approx(1 / 61)
    assert fused[2]["rrf_score"] == pytest.approx(1 / 62)


def test_rrf_deduplicates_within_source_and_tie_breaks_by_id():
    dense = [
        {"id": "b", "row_id": 1, "dense_score": 0.9},
        {"id": "a", "row_id": 0, "dense_score": 0.8},
        {"id": "b", "row_id": 1, "dense_score": 0.7},
    ]
    lexical = [
        {"id": "a", "row_id": 0, "lexical_score": -1.0},
    ]

    fused = fuse_rrf(dense, lexical, rrf_constant=60, limit=10)

    assert [item["id"] for item in fused] == ["a", "b"]
    assert len(fused) == 2
    assert fused[0]["dense_rank"] == 2
    assert fused[0]["lexical_rank"] == 1