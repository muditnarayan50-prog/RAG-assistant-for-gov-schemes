"""Offline tests for artifact compatibility and stable chunk identity."""
import hashlib
import json

import faiss
import numpy as np
import pytest

from conftest import write_artifact_set


def test_fingerprint_matches_index_builder_algorithm(tmp_path):
    from retrieval_artifacts import fingerprint_chunks

    chunks = [{"id": "one", "text": "first"}, {"id": "two", "text": "दूसरा"}]
    expected = hashlib.sha256()
    for chunk in chunks:
        expected.update(chunk["id"].encode("utf-8"))
        expected.update(b"\0")
        expected.update(chunk["text"].encode("utf-8"))
        expected.update(b"\0")

    assert fingerprint_chunks(chunks) == expected.hexdigest()


def test_load_validated_index_accepts_matching_artifacts(tmp_path):
    from retrieval_artifacts import load_validated_index

    artifacts = write_artifact_set(tmp_path)
    index, chunks, build_info = load_validated_index(artifacts["config"])

    assert index.ntotal == 2
    assert [chunk["id"] for chunk in chunks] == ["alpha::0", "beta::0"]
    assert build_info["model_name"] == "test-model"


def test_load_validated_index_rejects_row_count_mismatch(tmp_path):
    from retrieval_artifacts import load_validated_index

    artifacts = write_artifact_set(tmp_path)
    index_path = artifacts["index_dir"] / "faiss.index"
    index = faiss.read_index(str(index_path))
    index.add(np.array([[0.0, 1.0, 0.0]], dtype=np.float32))
    faiss.write_index(index, str(index_path))

    with pytest.raises(ValueError, match="row count"):
        load_validated_index(artifacts["config"])


def test_load_validated_index_rejects_model_mismatch(tmp_path):
    from retrieval_artifacts import load_validated_index

    artifacts = write_artifact_set(tmp_path)
    artifacts["config"]["embedding"]["model_name"] = "different-model"

    with pytest.raises(ValueError, match="model"):
        load_validated_index(artifacts["config"])


def test_load_validated_index_rejects_fingerprint_mismatch(tmp_path):
    from retrieval_artifacts import load_validated_index

    artifacts = write_artifact_set(tmp_path)
    chunks_path = artifacts["index_dir"] / "chunks.json"
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    chunks[0]["text"] = "changed after indexing"
    chunks_path.write_text(json.dumps(chunks), encoding="utf-8")

    with pytest.raises(ValueError, match="fingerprint"):
        load_validated_index(artifacts["config"])


def test_load_validated_index_requires_build_info(tmp_path):
    from retrieval_artifacts import load_validated_index

    artifacts = write_artifact_set(tmp_path)
    (artifacts["index_dir"] / "build_info.json").unlink()

    with pytest.raises(FileNotFoundError, match="build_info.json"):
        load_validated_index(artifacts["config"])


def test_retrieve_result_contains_stable_chunk_id(tmp_path, monkeypatch):
    import retrieve

    artifacts = write_artifact_set(tmp_path, chunk_ids=("alpha::0",))

    class FakeModel:
        def __init__(self, name, device):
            self.max_seq_length = None

        def encode(self, texts, convert_to_numpy=True, normalize_embeddings=True):
            return np.array([[1.0, 0.0, 0.0]], dtype=np.float32)

    monkeypatch.setattr(retrieve, "SentenceTransformer", FakeModel)
    retrieve.clear_caches()
    try:
        results, _ = retrieve.retrieve(
            "question", config_path=str(artifacts["config_path"])
        )
    finally:
        retrieve.clear_caches()

    assert results[0]["id"] == "alpha::0"


def test_config_paths_do_not_share_model_or_index_caches(tmp_path, monkeypatch):
    import retrieve

    first = write_artifact_set(
        tmp_path / "first", model_name="model-a", max_seq_length=64,
        chunk_ids=("alpha::0",),
    )
    second = write_artifact_set(
        tmp_path / "second", model_name="model-b", max_seq_length=128,
        chunk_ids=("beta::0",),
    )
    instances = []

    class FakeModel:
        def __init__(self, name, device):
            self.name = name
            self.max_seq_length = None
            instances.append(self)

        def encode(self, texts, convert_to_numpy=True, normalize_embeddings=True):
            return np.array([[1.0, 0.0, 0.0]], dtype=np.float32)

    monkeypatch.setattr(retrieve, "SentenceTransformer", FakeModel)
    retrieve.clear_caches()
    try:
        first_results, _ = retrieve.retrieve(
            "question", config_path=str(first["config_path"])
        )
        second_results, _ = retrieve.retrieve(
            "question", config_path=str(second["config_path"])
        )
    finally:
        retrieve.clear_caches()

    assert first_results[0]["id"] == "alpha::0"
    assert second_results[0]["id"] == "beta::0"
    assert [model.name for model in instances] == ["model-a", "model-b"]
    assert [model.max_seq_length for model in instances] == [64, 128]


def test_missing_resolver_alias_file_fails_clearly(tmp_path):
    from resolve import SchemeResolver

    tags_path = tmp_path / "tags.json"
    tags_path.write_text("{}", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="alias"):
        SchemeResolver(
            alias_path=str(tmp_path / "missing-aliases.json"),
            tags_path=str(tags_path),
        )


def test_missing_resolver_tags_file_fails_clearly(tmp_path):
    from resolve import SchemeResolver

    aliases_path = tmp_path / "aliases.json"
    aliases_path.write_text("{}", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="tag"):
        SchemeResolver(
            alias_path=str(aliases_path),
            tags_path=str(tmp_path / "missing-tags.json"),
        )