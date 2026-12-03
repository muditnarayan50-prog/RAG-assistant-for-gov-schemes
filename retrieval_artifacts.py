"""Validated loading for the FAISS index and its matching artifacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import faiss


def fingerprint_chunks(chunks: Sequence[Mapping[str, Any]]) -> str:
    """Fingerprint chunk IDs and text in order, matching index.py."""
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(str(chunk["id"]).encode("utf-8"))
        digest.update(b"\0")
        digest.update(chunk["text"].encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def load_validated_index(
    config: Mapping[str, Any],
) -> tuple[faiss.Index, list[dict[str, Any]], dict[str, Any]]:
    """Load an index, its chunk metadata, and matching build information.

    Raises a clear error instead of allowing mismatched artifacts to return
    embeddings and metadata from different builds.
    """
    index_config = config["index"]
    index_path = Path(index_config["index_path"])
    chunks_path = Path(index_config["chunks_path"])
    build_info_path = Path(
        index_config.get("build_info_path", index_path.with_name("build_info.json"))
    )

    if not index_path.exists():
        raise FileNotFoundError(f"FAISS index not found: {index_path}")
    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunk metadata not found: {chunks_path}")
    if not build_info_path.exists():
        raise FileNotFoundError(f"Index build_info.json not found: {build_info_path}")

    index = faiss.read_index(str(index_path))
    with chunks_path.open("r", encoding="utf-8") as stream:
        chunks = json.load(stream)
    with build_info_path.open("r", encoding="utf-8") as stream:
        build_info = json.load(stream)

    if not isinstance(chunks, list) or not chunks:
        raise ValueError(f"Chunk metadata must be a non-empty list: {chunks_path}")
    if not isinstance(build_info, dict):
        raise ValueError(f"Build metadata must be a JSON object: {build_info_path}")
    if index.ntotal != len(chunks):
        raise ValueError(
            f"FAISS row count {index.ntotal} does not match chunk count "
            f"{len(chunks)} in {chunks_path}"
        )

    configured_model = config.get("embedding", {}).get("model_name")
    built_model = build_info.get("model_name")
    if configured_model != built_model:
        raise ValueError(
            f"Embedding model mismatch: config uses {configured_model!r}, "
            f"but {build_info_path} records {built_model!r}"
        )

    if build_info.get("num_chunks") != len(chunks):
        raise ValueError(
            f"Build metadata chunk count {build_info.get('num_chunks')} does not "
            f"match {len(chunks)} loaded chunks"
        )

    actual_fingerprint = fingerprint_chunks(chunks)
    recorded_fingerprint = build_info.get("input_fingerprint")
    if recorded_fingerprint != actual_fingerprint:
        raise ValueError(
            "Chunk fingerprint mismatch: the index and chunk metadata do not "
            f"match the recorded build in {build_info_path}"
        )

    return index, chunks, build_info