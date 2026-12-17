"""
Index Manager — normal vs incremental indexing  (Step 10)
=========================================================
Keeps ONE FAISS index (+ aligned metadata.json) for every uploaded document
and a registry of what has been indexed:

    data/final_output/faiss_index.bin     vectors (cosine via IndexFlatIP)
    data/final_output/metadata.json       chunk records, same order as vectors
    data/final_output/doc_registry.json   {document: {hash, chunks, indexed_at, ...}}

* Normal indexing      (historical, unchanging data)
      a document whose file hash is already registered is skipped entirely.
* Incremental indexing (data that keeps changing)
      new document      -> its vectors are appended with index.add()
                           (nothing else is re-embedded)
      changed document  -> its old vectors are dropped and the new ones added;
                           other documents' vectors are reused from the index
                           (reconstructed, never re-embedded)
      removed document  -> remove()

Set `indexing.incremental: false` in configs/pipeline.yaml to make every
indexing run replace the whole index (single-document mode).

FAISS is the free local vector database used here; pgvector / Pinecone /
Weaviate can replace it behind this same class.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.utils.config import cfg, resolve_path
from src.utils.helpers import load_json, save_json

_LOCK = threading.RLock()


class IndexIntegrityError(RuntimeError):
    """The index files changed outside the IndexManager (finding 13 — RAG-15)."""


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def _signing_key() -> bytes | None:
    import os

    key = os.getenv("INDEX_SIGNING_KEY", "").strip()
    return key.encode() if key else None


class IndexManager:

    def __init__(self, out_dir: str | Path | None = None, incremental: bool | None = None):
        self.out_dir = Path(out_dir) if out_dir else resolve_path("pipeline.paths.final_output", "data/final_output")
        self.index_path = self.out_dir / "faiss_index.bin"
        self.metadata_path = self.out_dir / "metadata.json"
        self.registry_path = self.out_dir / "doc_registry.json"
        self.info_path = self.out_dir / "index_info.json"
        self.manifest_path = self.out_dir / "index_manifest.json"
        self.incremental = cfg("pipeline.indexing.incremental", True) if incremental is None else incremental

    # ------------------------------------------------------------------
    # Integrity manifest (SHA-256 of every index file, HMAC-signed when
    # INDEX_SIGNING_KEY is set)
    # ------------------------------------------------------------------

    def _manifest_files(self) -> list[Path]:
        return [p for p in (self.index_path, self.metadata_path, self.registry_path) if p.exists()]

    def _manifest_body(self) -> dict:
        return {p.name: _sha256(p) for p in self._manifest_files()}

    @staticmethod
    def _sign(body: dict, key: bytes) -> str:
        import hashlib
        import hmac

        return hmac.new(key, json.dumps(body, sort_keys=True).encode(), hashlib.sha256).hexdigest()

    def write_manifest(self) -> None:
        if not self.exists():
            return
        body = self._manifest_body()
        manifest = {"files": body, "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        key = _signing_key()
        if key:
            manifest["hmac_sha256"] = self._sign(body, key)
        save_json(manifest, self.manifest_path)

    def verify(self) -> str:
        """
        Check the index files against the manifest. Returns "verified", "signed",
        "trusted_legacy" or "disabled"; raises IndexIntegrityError on tampering.
        """
        import hmac

        if not cfg("security.index.verify_integrity", True) or not self.exists():
            return "disabled"
        manifest = load_json(self.manifest_path)
        if not manifest:
            if not cfg("security.index.trust_unsigned_legacy", True):
                raise IndexIntegrityError("The index has no integrity manifest — re-index the documents.")
            self.write_manifest()          # trust on first use, then protect from here on
            return "trusted_legacy"

        expected = manifest.get("files", {})
        actual = self._manifest_body()
        changed = sorted(n for n in set(expected) | set(actual) if expected.get(n) != actual.get(n))
        if changed:
            raise IndexIntegrityError(f"Index files were modified outside the application: {', '.join(changed)}")

        key = _signing_key()
        if key:
            sig = manifest.get("hmac_sha256")
            if not sig or not hmac.compare_digest(sig, self._sign(expected, key)):
                raise IndexIntegrityError("The index manifest signature is missing or invalid.")
            return "signed"
        return "verified"

    # ------------------------------------------------------------------
    # Load / save
    # ------------------------------------------------------------------

    def exists(self) -> bool:
        return self.index_path.exists() and self.metadata_path.exists()

    def _legacy_document_name(self) -> str:
        info = load_json(self.info_path, {}) or {}
        return info.get("document") or "legacy_document"

    def load(self):
        import faiss

        if not self.exists():
            return None, []
        index = faiss.read_index(str(self.index_path))
        metadata = load_json(self.metadata_path, []) or []
        # Indexes built before multi-document support have no "document" field
        legacy = None
        for m in metadata:
            if not m.get("document"):
                legacy = legacy or self._legacy_document_name()
                m["document"] = legacy
        if index.ntotal != len(metadata):
            raise RuntimeError(
                f"FAISS index ({index.ntotal} vectors) and metadata ({len(metadata)} records) "
                f"are out of sync — delete {self.out_dir} and re-index."
            )
        return index, metadata

    def _save(self, index, metadata: list[dict]) -> None:
        import faiss

        self.out_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self.index_path))
        save_json(metadata, self.metadata_path)

    def documents(self) -> dict:
        registry = load_json(self.registry_path, {}) or {}
        if not registry and self.exists():
            # Describe a legacy single-document index
            _, metadata = self.load()
            if metadata:
                registry[metadata[0]["document"]] = {"hash": None, "chunks": len(metadata), "legacy": True}
        return registry

    def is_up_to_date(self, document: str, file_hash: str) -> bool:
        entry = (load_json(self.registry_path, {}) or {}).get(document)
        return bool(entry and entry.get("hash") == file_hash and self.exists())

    # ------------------------------------------------------------------
    # Mutations
    # ------------------------------------------------------------------

    @staticmethod
    def _without(index, metadata: list[dict], document: str):
        """Rebuild the index without `document` — remaining vectors are reused."""
        import faiss

        keep = [i for i, m in enumerate(metadata) if m.get("document") != document]
        new_index = faiss.IndexFlatIP(index.d)
        if keep:
            vectors = index.reconstruct_n(0, index.ntotal)[keep].astype(np.float32)
            new_index.add(vectors)
        return new_index, [metadata[i] for i in keep]

    def upsert(self, document: str, file_hash: str | None, chunks: list[dict],
               embeddings, info: dict | None = None) -> dict:
        import faiss

        vectors = np.asarray(embeddings, dtype=np.float32)
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} embeddings")

        with _LOCK:
            if self.incremental:
                self.verify()           # never build on top of a tampered index
            index, metadata = self.load() if self.incremental else (None, [])
            mode = "full_rebuild" if not self.incremental else "incremental_add"

            if index is not None and any(m.get("document") == document for m in metadata):
                index, metadata = self._without(index, metadata, document)
                mode = "incremental_replace"

            if len(vectors):
                faiss.normalize_L2(vectors)
                if index is None:
                    index = faiss.IndexFlatIP(vectors.shape[1])
                elif index.d != vectors.shape[1]:
                    raise ValueError(f"Embedding dimension {vectors.shape[1]} != index dimension {index.d}")
                index.add(vectors)
            elif index is None:
                index = faiss.IndexFlatIP(int(cfg("models.embedding.dimensions", 1536)))

            for c in chunks:
                record = {
                    "chunk_id": c.get("chunk_id"),
                    "chunk_type": c.get("chunk_type"),
                    "pages": c.get("pages", []),
                    "content": c.get("content", ""),
                    "document": document,
                    "source": c.get("source", c.get("chunk_type")),
                    "strategy": c.get("strategy"),
                }
                if c.get("line_pages"):
                    record["line_pages"] = c["line_pages"]
                if c.get("injection_flags"):
                    record["injection_flags"] = c["injection_flags"]
                metadata.append(record)

            self._save(index, metadata)

            registry = (load_json(self.registry_path, {}) or {}) if self.incremental else {}
            registry[document] = {
                "hash": file_hash,
                "chunks": len(chunks),
                "indexed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                **(info or {}),
            }
            save_json(registry, self.registry_path)
            save_json({"document": document, "documents": sorted(registry), "chunks": len(metadata),
                       "pages": (info or {}).get("pages")}, self.info_path)
            self.write_manifest()

        return {"mode": mode, "document_chunks": len(chunks), "total_vectors": index.ntotal}

    def remove(self, document: str) -> int:
        with _LOCK:
            self.verify()
            index, metadata = self.load()
            if index is None:
                return 0
            before = len(metadata)
            index, metadata = self._without(index, metadata, document)
            self._save(index, metadata)
            registry = load_json(self.registry_path, {}) or {}
            registry.pop(document, None)
            save_json(registry, self.registry_path)
            self.write_manifest()
            return before - len(metadata)
