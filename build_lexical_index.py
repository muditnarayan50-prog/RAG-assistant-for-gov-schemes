"""Build and validate a fingerprinted SQLite FTS5 sidecar for indexed chunks."""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from retrieval_artifacts import fingerprint_chunks


SCHEMA_VERSION = "1"
TOKENIZER = "unicode61"


def _load_chunks(path: str | Path) -> list[dict[str, Any]]:
    chunks_path = Path(path)
    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunk metadata not found: {chunks_path}")
    with chunks_path.open("r", encoding="utf-8") as stream:
        chunks = json.load(stream)
    if not isinstance(chunks, list) or not chunks:
        raise ValueError(f"Chunk metadata must be a non-empty list: {chunks_path}")

    seen: set[str] = set()
    for index, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            raise ValueError(f"Chunk {index} must be an object")
        for field in ("id", "slug", "section", "text"):
            if not isinstance(chunk.get(field), str) or not chunk[field]:
                raise ValueError(f"Chunk {index} has no valid {field}")
        if chunk["id"] in seen:
            raise ValueError(f"Duplicate chunk id: {chunk['id']!r}")
        seen.add(chunk["id"])
    return chunks


def build_lexical_index(
    chunks_path: str | Path,
    out_path: str | Path,
) -> dict[str, Any]:
    """Build a lexical sidecar from the exact indexed chunk records."""
    chunks = _load_chunks(chunks_path)
    fingerprint = fingerprint_chunks(chunks)
    output = Path(out_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    if temp_path.exists():
        temp_path.unlink()

    metadata = {
        "schema_version": SCHEMA_VERSION,
        "fingerprint": fingerprint,
        "chunk_count": str(len(chunks)),
        "tokenizer": TOKENIZER,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    connection = None
    try:
        connection = sqlite3.connect(temp_path)
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute(
            "CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        connection.execute(
            """
            CREATE VIRTUAL TABLE chunks_fts USING fts5(
                chunk_id UNINDEXED,
                slug UNINDEXED,
                section UNINDEXED,
                text,
                tokenize = 'unicode61'
            )
            """
        )
        connection.executemany(
            "INSERT INTO metadata(key, value) VALUES (?, ?)",
            sorted(metadata.items()),
        )
        connection.executemany(
            """
            INSERT INTO chunks_fts(rowid, chunk_id, slug, section, text)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (
                    row_id,
                    chunk["id"],
                    chunk["slug"],
                    chunk["section"],
                    chunk["text"],
                )
                for row_id, chunk in enumerate(chunks)
            ],
        )
        connection.commit()
        connection.close()
        connection = None
        temp_path.replace(output)
    except Exception:
        if connection is not None:
            connection.close()
        if temp_path.exists():
            temp_path.unlink()
        raise

    return {
        "schema_version": SCHEMA_VERSION,
        "fingerprint": fingerprint,
        "chunk_count": len(chunks),
        "tokenizer": TOKENIZER,
        "created_at": metadata["created_at"],
    }


def check_lexical_index(
    chunks_path: str | Path,
    db_path: str | Path,
) -> dict[str, Any]:
    """Validate sidecar freshness against the current chunk metadata."""
    database = Path(db_path)
    if not database.exists():
        raise FileNotFoundError(f"Lexical sidecar not found: {database}")
    chunks = _load_chunks(chunks_path)
    expected_fingerprint = fingerprint_chunks(chunks)

    connection = sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)
    try:
        metadata = dict(connection.execute("SELECT key, value FROM metadata"))
        stored_count = connection.execute(
            "SELECT COUNT(*) FROM chunks_fts"
        ).fetchone()[0]
    finally:
        connection.close()

    if metadata.get("fingerprint") != expected_fingerprint:
        raise ValueError(
            f"Lexical sidecar fingerprint mismatch: {database} is stale"
        )
    if int(metadata.get("chunk_count", -1)) != len(chunks) or stored_count != len(chunks):
        raise ValueError(
            f"Lexical sidecar chunk count does not match {chunks_path}"
        )
    return metadata


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", default="data/index/chunks.json")
    parser.add_argument("--out", default="data/index/lexical.sqlite3")
    parser.add_argument(
        "--check", action="store_true", help="Validate without rebuilding"
    )
    args = parser.parse_args(argv)

    if args.check:
        metadata = check_lexical_index(args.chunks, args.out)
    else:
        metadata = build_lexical_index(args.chunks, args.out)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())