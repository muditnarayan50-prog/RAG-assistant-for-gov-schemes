"""Shared synthetic artifacts for offline retrieval tests."""
import hashlib
import json
from pathlib import Path

import faiss
import numpy as np
import yaml


def fingerprint_chunks(chunks):
    """Independent copy of the index builder's fingerprint algorithm."""
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(str(chunk["id"]).encode("utf-8"))
        digest.update(b"\0")
        digest.update(chunk["text"].encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def write_artifact_set(
    root: Path,
    *,
    model_name: str = "test-model",
    max_seq_length: int = 64,
    chunk_ids=("alpha::0", "beta::0"),
    texts=None,
    vectors=None,
):
    """Write a tiny FAISS index, matching chunks, build info, and config."""
    root = Path(root)
    index_dir = root / "index"
    index_dir.mkdir(parents=True, exist_ok=True)

    texts = list(texts or [f"{chunk_id} text" for chunk_id in chunk_ids])
    chunks = []
    for chunk_id, text in zip(chunk_ids, texts):
        slug = chunk_id.split("::")[0]
        chunks.append(
            {
                "id": chunk_id,
                "text": text,
                "scheme": slug.title(),
                "slug": slug,
                "section": "Benefits",
                "url": f"https://example.test/{slug}",
                "retrieved": "2026-12-03",
                "level": "Central",
                "state": None,
            }
        )

    if vectors is None:
        vectors = np.zeros((len(chunks), 3), dtype=np.float32)
        vectors[:, 0] = 1.0
    vectors = np.asarray(vectors, dtype=np.float32)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, str(index_dir / "faiss.index"))
    (index_dir / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False), encoding="utf-8"
    )

    build_info = {
        "num_chunks": len(chunks),
        "model_name": model_name,
        "max_seq_length": max_seq_length,
        "device": "cuda",
        "fp16": True,
        "shards": 1,
        "build_time_seconds": 0.0,
        "input_fingerprint": fingerprint_chunks(chunks),
    }
    (index_dir / "build_info.json").write_text(
        json.dumps(build_info), encoding="utf-8"
    )

    config = {
        "embedding": {
            "model_name": model_name,
            "device": "cpu",
            "batch_size": 32,
            "normalize_embeddings": True,
        },
        "index": {
            "index_path": str(index_dir / "faiss.index"),
            "chunks_path": str(index_dir / "chunks.json"),
            "index_type": "flat",
        },
        "retrieval": {
            "top_k": 2,
            "slug_filter_multiplier": 4,
            "score_threshold": -1.0,
            "max_context_chars": 4000,
            "discovery": {
                "enabled": False,
                "candidate_passages": 200,
                "max_schemes": 10,
                "passages_per_scheme": 2,
                "min_schemes": 5,
                "max_context_chars": 8000,
            },
        },
    }
    config_path = root / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return {
        "root": root,
        "config": config,
        "config_path": config_path,
        "chunks": chunks,
        "index_dir": index_dir,
        "build_info": build_info,
    }