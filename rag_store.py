"""
FAISS + RAG Knowledge Base Store for OmniMeet AI Studio.

Provides:
- Overlapping transcript/SOP chunking with deterministic metadata
- Lightweight CPU embeddings (OpenRouter / OpenAI-compatible embeddings API with
  deterministic hashed bag-of-n-grams fallback so RAG never hard-fails offline
  or on free-tier quota limits)
- Persistent FAISS IndexFlatIP (cosine similarity) + JSON metadata registry
- Hybrid dense + lexical (BM25-like token overlap) retrieval
- Portable ZIP export/import for ephemeral hosting environments
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np
from openai import OpenAI

DEFAULT_RAG_DIR = Path(".omnimeet_rag")
DEFAULT_EMBED_DIM = 384


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


def _hash_embed_texts(texts: List[str], dim: int = DEFAULT_EMBED_DIM) -> np.ndarray:
    """Deterministic feature-hashed embedding fallback (no PyTorch RAM spike)."""
    mat = np.zeros((len(texts), dim), dtype=np.float32)
    for row_idx, text in enumerate(texts):
        tokens = _tokenize(text)
        if not tokens:
            continue
        for tok in tokens:
            h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).hexdigest(), 16)
            idx = h % dim
            sign = 1.0 if ((h >> 63) & 1) == 0 else -1.0
            mat[row_idx, idx] += sign
        # Add character bigrams for acronym/code resilience
        compact = "".join(tokens)
        for i in range(len(compact) - 1):
            bg = compact[i : i + 2]
            h = int(hashlib.blake2b(bg.encode("utf-8"), digest_size=8).hexdigest(), 16)
            mat[row_idx, h % dim] += 0.35
    return _l2_normalize(mat)


def chunk_for_rag(
    text: str,
    chunk_size: int = 800,
    overlap: int = 120,
) -> List[str]:
    """Split text into overlapping chunks suitable for semantic retrieval."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    step = max(1, chunk_size - overlap)
    chunks: List[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        window = cleaned[start:end]
        if end < len(cleaned):
            split_at = max(window.rfind(". "), window.rfind("; "), window.rfind(" "))
            if split_at > int(chunk_size * 0.55):
                end = start + split_at + 1
                window = cleaned[start:end]
        chunks.append(window.strip())
        if end >= len(cleaned):
            break
        start += step
    return [c for c in chunks if c]


class RagKnowledgeBase:
    """Persistent FAISS-backed RAG store for transcripts, summaries, and SOPs."""

    def __init__(self, store_dir: Path = DEFAULT_RAG_DIR, dim: int = DEFAULT_EMBED_DIM) -> None:
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.store_dir / "index.faiss"
        self.meta_path = self.store_dir / "records.json"
        self.dim = dim
        self.records: List[Dict[str, Any]] = []
        self.index: faiss.IndexFlatIP = faiss.IndexFlatIP(self.dim)
        self._load()

    def _load(self) -> None:
        if self.meta_path.exists():
            try:
                raw = json.loads(self.meta_path.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    self.records = raw
            except Exception:
                self.records = []
        if self.index_path.exists():
            try:
                loaded = faiss.read_index(str(self.index_path))
                if loaded.d == self.dim and loaded.ntotal == len(self.records):
                    self.index = loaded
                else:
                    self.rebuild_index()
            except Exception:
                self.rebuild_index()

    def _save(self) -> None:
        faiss.write_index(self.index, str(self.index_path))
        self.meta_path.write_text(
            json.dumps(self.records, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def embed_texts(
        self,
        texts: List[str],
        client: Optional[OpenAI] = None,
        embedding_model: str = "",
    ) -> Tuple[np.ndarray, str]:
        """Embed texts via API if configured, otherwise deterministic CPU hashing."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32), "none"

        if client is not None and embedding_model.strip():
            try:
                resp = client.embeddings.create(model=embedding_model.strip(), input=texts)
                vecs = np.array([item.embedding for item in resp.data], dtype=np.float32)
                if vecs.ndim == 2 and vecs.shape[0] == len(texts) and vecs.shape[1] > 0:
                    if vecs.shape[1] != self.dim:
                        self.dim = int(vecs.shape[1])
                        self.rebuild_index()
                    return _l2_normalize(vecs), f"api:{embedding_model.strip()}"
            except Exception:
                pass

        return _hash_embed_texts(texts, dim=self.dim), "cpu-hash-fallback"

    def rebuild_index(self) -> None:
        """Rebuild FAISS index from stored records using CPU hash embeddings."""
        self.index = faiss.IndexFlatIP(self.dim)
        if not self.records:
            self._save()
            return
        texts = [str(r.get("text", "")) for r in self.records]
        vecs = _hash_embed_texts(texts, dim=self.dim)
        self.index.add(vecs)
        self._save()

    def clear(self) -> None:
        """Remove all indexed records and reset FAISS index."""
        self.records = []
        self.dim = DEFAULT_EMBED_DIM
        self.index = faiss.IndexFlatIP(self.dim)
        self._save()

    def ingest_document(
        self,
        title: str,
        text: str,
        doc_type: str = "transcript",
        tags: Optional[List[str]] = None,
        client: Optional[OpenAI] = None,
        embedding_model: str = "",
        chunk_size: int = 800,
        overlap: int = 120,
    ) -> Dict[str, Any]:
        """Chunk, embed, and add a document to FAISS."""
        chunks = chunk_for_rag(text, chunk_size=chunk_size, overlap=overlap)
        if not chunks:
            return {"doc_id": "", "chunks_added": 0, "embed_mode": "none"}

        doc_id = hashlib.sha1(f"{title}:{len(text)}:{datetime.now(timezone.utc).isoformat()}".encode()).hexdigest()[:10]
        created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        clean_tags = [t.strip() for t in (tags or []) if t.strip()]

        vecs, embed_mode = self.embed_texts(chunks, client=client, embedding_model=embedding_model)
        if self.index.ntotal == 0 and vecs.shape[1] != self.dim:
            self.dim = int(vecs.shape[1])
            self.index = faiss.IndexFlatIP(self.dim)

        start_idx = len(self.records)
        for i, chunk in enumerate(chunks):
            self.records.append(
                {
                    "record_id": f"{doc_id}_c{i}",
                    "doc_id": doc_id,
                    "title": title.strip() or "Untitled Document",
                    "doc_type": doc_type,
                    "tags": clean_tags,
                    "created_at": created_at,
                    "chunk_index": i,
                    "text": chunk,
                    "embed_mode": embed_mode,
                }
            )

        if vecs.shape[1] == self.dim:
            self.index.add(vecs)
            self._save()
        else:
            self.rebuild_index()

        return {
            "doc_id": doc_id,
            "chunks_added": len(chunks),
            "total_records": len(self.records) - start_idx + start_idx,
            "embed_mode": embed_mode,
        }

    def list_documents(self) -> List[Dict[str, Any]]:
        """Return deduplicated document summary rows for UI browsing."""
        grouped: Dict[str, Dict[str, Any]] = {}
        for r in self.records:
            doc_id = r.get("doc_id", "unknown")
            if doc_id not in grouped:
                grouped[doc_id] = {
                    "doc_id": doc_id,
                    "title": r.get("title", "Untitled"),
                    "doc_type": r.get("doc_type", "transcript"),
                    "tags": ", ".join(r.get("tags") or []),
                    "created_at": r.get("created_at", ""),
                    "chunks": 0,
                }
            grouped[doc_id]["chunks"] += 1
        return list(grouped.values())

    def search(
        self,
        query: str,
        top_k: int = 5,
        doc_type_filter: Optional[str] = None,
        client: Optional[OpenAI] = None,
        embedding_model: str = "",
        alpha: float = 0.72,
    ) -> List[Dict[str, Any]]:
        """Hybrid dense FAISS + lexical overlap retrieval."""
        if not self.records or self.index.ntotal == 0 or not query.strip():
            return []

        q_vecs, _ = self.embed_texts([query], client=client, embedding_model=embedding_model)
        dense_scores: Dict[int, float] = {}
        if q_vecs.shape[1] == self.dim:
            k = min(self.index.ntotal, max(top_k * 4, 12))
            scores, indices = self.index.search(q_vecs, k)
            for idx, score in zip(indices[0], scores[0]):
                if 0 <= idx < len(self.records):
                    dense_scores[int(idx)] = float(score)

        q_tokens = set(_tokenize(query))
        combined: List[Dict[str, Any]] = []
        for idx, rec in enumerate(self.records):
            if doc_type_filter and doc_type_filter != "all" and rec.get("doc_type") != doc_type_filter:
                continue
            rec_tokens = set(_tokenize(str(rec.get("text", ""))) + _tokenize(str(rec.get("title", ""))))
            lexical = (len(q_tokens & rec_tokens) / math.sqrt(len(q_tokens) * len(rec_tokens))) if (q_tokens and rec_tokens) else 0.0
            dense = max(0.0, dense_scores.get(idx, 0.0))
            hybrid_score = alpha * dense + (1.0 - alpha) * lexical
            if hybrid_score > 0.0 or idx in dense_scores:
                item = dict(rec)
                item["dense_score"] = round(dense, 4)
                item["lexical_score"] = round(lexical, 4)
                item["score"] = round(hybrid_score, 4)
                combined.append(item)

        combined.sort(key=lambda x: x["score"], reverse=True)
        return combined[:top_k]

    def export_zip_bytes(self) -> bytes:
        """Export FAISS index + metadata JSON as a downloadable ZIP backup."""
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            if self.meta_path.exists():
                zf.write(self.meta_path, arcname="records.json")
            if self.index_path.exists():
                zf.write(self.index_path, arcname="index.faiss")
        return buf.getvalue()

    def import_zip_bytes(self, zip_bytes: bytes) -> int:
        """Restore FAISS index + metadata JSON from a ZIP backup."""
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            names = set(zf.namelist())
            if "records.json" not in names:
                raise ValueError("ZIP archive missing records.json")
            records_raw = json.loads(zf.read("records.json").decode("utf-8"))
            if not isinstance(records_raw, list):
                raise ValueError("Invalid records.json format")
            self.meta_path.write_text(json.dumps(records_raw, indent=2, ensure_ascii=False), encoding="utf-8")
            if "index.faiss" in names:
                self.index_path.write_bytes(zf.read("index.faiss"))
            else:
                self.index_path.unlink(missing_ok=True)
        self.records = []
        self._load()
        return len(self.records)
