"""Integration tests for dense/hybrid retrieval mode and dense gating."""
import json

import numpy as np

from build_lexical_index import build_lexical_index
from conftest import write_artifact_set


def _write_config(artifacts, *, mode, threshold):
    config = artifacts["config"]
    config["retrieval"].update(
        {
            "mode": mode,
            "dense_candidates": 1,
            "lexical_candidates": 40,
            "final_candidates": 30,
            "fusion": "rrf",
            "rrf_constant": 60,
            "lexical_index_path": str(
                artifacts["index_dir"] / "lexical.sqlite3"
            ),
            "score_threshold": threshold,
        }
    )
    artifacts["config_path"].write_text(
        json.dumps(config), encoding="utf-8"
    )
    return config


def _fake_model(monkeypatch, retrieve):
    class FakeModel:
        def __init__(self, name, device):
            self.max_seq_length = None

        def encode(self, texts, convert_to_numpy=True, normalize_embeddings=True):
            return np.array([[1.0, 0.0]], dtype=np.float32)

    monkeypatch.setattr(retrieve, "SentenceTransformer", FakeModel)


def test_hybrid_mode_fuses_scope_and_preserves_dense_scores(tmp_path, monkeypatch):
    import retrieve

    artifacts = write_artifact_set(
        tmp_path,
        chunk_ids=("alpha::0", "alpha::1", "beta::0"),
        texts=("alpha overview", "kisan income support", "kisan beta"),
        vectors=((1.0, 0.0), (0.0, 1.0), (1.0, 0.0)),
    )
    build_lexical_index(
        artifacts["index_dir"] / "chunks.json",
        artifacts["index_dir"] / "lexical.sqlite3",
    )
    _write_config(artifacts, mode="hybrid", threshold=-1.0)
    _fake_model(monkeypatch, retrieve)
    retrieve.clear_caches()
    try:
        results, best_score = retrieve.retrieve(
            "kisan",
            config_path=str(artifacts["config_path"]),
            slug_filter={"alpha"},
        )
    finally:
        retrieve.clear_caches()

    assert {result["id"] for result in results} == {"alpha::0", "alpha::1"}
    assert all("rrf_score" in result for result in results)
    scores = {result["id"]: result["score"] for result in results}
    assert scores["alpha::0"] == 1.0
    assert scores["alpha::1"] == 0.0
    assert best_score == 1.0


def test_hybrid_mode_applies_dense_threshold_after_fusion(tmp_path, monkeypatch):
    import retrieve

    artifacts = write_artifact_set(
        tmp_path,
        chunk_ids=("alpha::0", "alpha::1"),
        texts=("alpha overview", "kisan income support"),
        vectors=((1.0, 0.0), (0.0, 1.0)),
    )
    build_lexical_index(
        artifacts["index_dir"] / "chunks.json",
        artifacts["index_dir"] / "lexical.sqlite3",
    )
    _write_config(artifacts, mode="hybrid", threshold=0.35)
    _fake_model(monkeypatch, retrieve)
    retrieve.clear_caches()
    try:
        results, best_score = retrieve.retrieve(
            "kisan",
            config_path=str(artifacts["config_path"]),
            slug_filter={"alpha"},
        )
    finally:
        retrieve.clear_caches()

    assert [result["id"] for result in results] == ["alpha::0"]
    assert best_score == 1.0


def test_lexical_mode_skips_embedding_model_and_dense_threshold(tmp_path, monkeypatch):
    import retrieve

    artifacts = write_artifact_set(
        tmp_path,
        chunk_ids=("alpha::0", "alpha::1"),
        texts=("alpha overview", "kisan income support"),
        vectors=((1.0, 0.0), (0.0, 1.0)),
    )
    build_lexical_index(
        artifacts["index_dir"] / "chunks.json",
        artifacts["index_dir"] / "lexical.sqlite3",
    )
    _write_config(artifacts, mode="dense", threshold=0.99)
    _fake_model(monkeypatch, retrieve)

    def fail_model(*args, **kwargs):
        raise AssertionError("lexical evaluation must not load the embedding model")

    monkeypatch.setattr(retrieve, "_get_model", fail_model)
    retrieve.clear_caches()
    try:
        results, best_score = retrieve.retrieve(
            "kisan",
            config_path=str(artifacts["config_path"]),
            slug_filter={"alpha"},
            mode="lexical",
        )
    finally:
        retrieve.clear_caches()

    assert [result["id"] for result in results] == ["alpha::1"]
    assert results[0]["lexical_score"] < 0
    assert best_score == 0.0


def test_reranker_reorders_hybrid_candidates_when_enabled(tmp_path, monkeypatch):
    import retrieve

    artifacts = write_artifact_set(
        tmp_path,
        chunk_ids=("alpha::0", "alpha::1"),
        texts=("alpha overview", "kisan income support"),
        vectors=((1.0, 0.0), (0.0, 1.0)),
    )
    build_lexical_index(
        artifacts["index_dir"] / "chunks.json",
        artifacts["index_dir"] / "lexical.sqlite3",
    )
    config = _write_config(artifacts, mode="hybrid", threshold=-1.0)
    config["retrieval"]["reranker"] = {
        "enabled": True,
        "model_name": "fake-reranker",
        "device": "cpu",
        "batch_size": 2,
    }
    artifacts["config_path"].write_text(json.dumps(config), encoding="utf-8")
    _fake_model(monkeypatch, retrieve)

    class FakeReranker:
        def score_pairs(self, pairs):
            return [1.0 if "kisan" in text else 0.0 for _, text in pairs]

    monkeypatch.setattr(
        retrieve, "_get_reranker", lambda *args, **kwargs: FakeReranker()
    )
    retrieve.clear_caches()
    try:
        results, _ = retrieve.retrieve(
            "kisan",
            config_path=str(artifacts["config_path"]),
            slug_filter={"alpha"},
        )
    finally:
        retrieve.clear_caches()

    assert [result["id"] for result in results] == ["alpha::1", "alpha::0"]
    assert results[0]["rerank_score"] == 1.0
    assert results[0]["reranker_status"] == "ok"


def test_rerank_false_skips_reranker_even_when_enabled(tmp_path, monkeypatch):
    import retrieve

    artifacts = write_artifact_set(
        tmp_path,
        chunk_ids=("alpha::0",),
        texts=("alpha overview",),
        vectors=((1.0, 0.0),),
    )
    build_lexical_index(
        artifacts["index_dir"] / "chunks.json",
        artifacts["index_dir"] / "lexical.sqlite3",
    )
    config = _write_config(artifacts, mode="hybrid", threshold=-1.0)
    config["retrieval"]["reranker"] = {
        "enabled": True,
        "model_name": "fake-reranker",
        "device": "cpu",
        "batch_size": 2,
    }
    artifacts["config_path"].write_text(json.dumps(config), encoding="utf-8")
    _fake_model(monkeypatch, retrieve)

    def fail_reranker(*args, **kwargs):
        raise AssertionError("reranker must not load when rerank=False")

    monkeypatch.setattr(retrieve, "_get_reranker", fail_reranker)
    retrieve.clear_caches()
    try:
        results, _ = retrieve.retrieve(
            "alpha",
            config_path=str(artifacts["config_path"]),
            slug_filter={"alpha"},
            rerank=False,
        )
    finally:
        retrieve.clear_caches()

    assert [result["id"] for result in results] == ["alpha::0"]
    assert "rerank_score" not in results[0]
    assert "reranker_status" not in results[0]


def test_reranker_failure_falls_back_to_fused_order(tmp_path, monkeypatch):
    import retrieve

    artifacts = write_artifact_set(
        tmp_path,
        chunk_ids=("alpha::0", "alpha::1"),
        texts=("alpha overview", "kisan income support"),
        vectors=((1.0, 0.0), (0.0, 1.0)),
    )
    build_lexical_index(
        artifacts["index_dir"] / "chunks.json",
        artifacts["index_dir"] / "lexical.sqlite3",
    )
    config = _write_config(artifacts, mode="hybrid", threshold=-1.0)
    config["retrieval"]["reranker"] = {
        "enabled": True,
        "model_name": "fake-reranker",
        "device": "cpu",
        "batch_size": 2,
    }
    artifacts["config_path"].write_text(json.dumps(config), encoding="utf-8")
    _fake_model(monkeypatch, retrieve)

    class FailingReranker:
        def score_pairs(self, pairs):
            raise RuntimeError("model unavailable")

    monkeypatch.setattr(
        retrieve, "_get_reranker", lambda *args, **kwargs: FailingReranker()
    )
    retrieve.clear_caches()
    try:
        results, _ = retrieve.retrieve(
            "kisan",
            config_path=str(artifacts["config_path"]),
            slug_filter={"alpha"},
        )
    finally:
        retrieve.clear_caches()

    assert {result["id"] for result in results} == {"alpha::0", "alpha::1"}
    assert all(result["reranker_status"] == "failed" for result in results)
    assert all("rerank_score" not in result for result in results)


def test_dense_mode_never_calls_lexical_search(tmp_path, monkeypatch):
    import retrieve

    artifacts = write_artifact_set(
        tmp_path,
        chunk_ids=("alpha::0",),
        texts=("alpha overview",),
        vectors=((1.0, 0.0),),
    )
    _write_config(artifacts, mode="dense", threshold=0.0)
    _fake_model(monkeypatch, retrieve)

    def fail_lexical(*args, **kwargs):
        raise AssertionError("lexical search must not run in dense mode")

    monkeypatch.setattr(retrieve, "search_lexical", fail_lexical)
    retrieve.clear_caches()
    try:
        results, _ = retrieve.retrieve(
            "alpha",
            config_path=str(artifacts["config_path"]),
            slug_filter={"alpha"},
        )
    finally:
        retrieve.clear_caches()

    assert [result["id"] for result in results] == ["alpha::0"]