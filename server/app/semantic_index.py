"""Persistent, scope-limited semantic indexing and explicit model installation."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import threading

import httpx

from research import semantic
from .config import DATA_DIR
from .storage import Store

_index_lock = threading.Lock()
_status = {"state": "idle", "processed": 0, "error": ""}


def index_status(store, paper_id=""):
    condition, args = (" AND c.paper_id=?", (semantic.MODEL_VERSION, paper_id)) if paper_id else ("", (semantic.MODEL_VERSION,))
    rows = store.rows("SELECT count(*) AS total,sum(CASE WHEN v.chunk_id IS NOT NULL THEN 1 ELSE 0 END) AS indexed FROM chunks c LEFT JOIN semantic_vectors v ON c.id=v.chunk_id AND v.model_version=? WHERE 1=1" + condition, args)
    counts = rows[0]
    return {**_status, "model": semantic.MODEL_VERSION, "available": semantic.available(), "total_chunks": counts["total"], "indexed_chunks": counts["indexed"] or 0, "notice": _status['error'] or ("语义模型在本机运行，论文不会发送到模型下载站点。" if semantic.available() else "语义模型尚未安装或已关闭，当前使用关键词与章节检索。")}


def index_pending(store, paper_id="", *, encoder=None, stop_event=None):
    if encoder is None and not semantic.available():
        return index_status(store, paper_id)
    if not _index_lock.acquire(blocking=False):
        return index_status(store, paper_id)
    try:
        _status.update(state="indexing", processed=0, error="")
        encoder = encoder or semantic.get_encoder(str(semantic.model_directory()))
        rows = store.rows("SELECT c.id,c.text FROM chunks c JOIN papers p ON p.id=c.paper_id JOIN collections l ON l.id=p.collection_id" + (" WHERE c.paper_id=?" if paper_id else "") + " ORDER BY CASE WHEN l.scope='personal' THEN 0 ELSE 1 END,p.created_at DESC,c.page_start", (paper_id,) if paper_id else ())
        cached_hashes = {r['chunk_id']: r['text_hash'] for r in store.rows('SELECT chunk_id,text_hash FROM semantic_vectors WHERE model_version=?', (semantic.MODEL_VERSION,))}
        pending = []
        for row in rows:
            digest = hashlib.sha256(row["text"].encode()).hexdigest()
            if cached_hashes.get(row['id']) != digest:
                pending.append((row, digest))
        for start in range(0, len(pending), 8):
            if stop_event is not None and stop_event.is_set():
                _status["state"] = "idle"
                return index_status(store, paper_id)
            batch = pending[start:start + 8]
            vectors = encoder.encode_chunks([row["text"] for row, _ in batch])
            with store.connect() as db:
                for (row, digest), passages in zip(batch, vectors, strict=True):
                    # Upload/deletion can occur while the background encoder runs.
                    # One versioned row contains all passage vectors for this chunk.
                    db.execute("INSERT INTO semantic_vectors(chunk_id,model_version,text_hash,vector) SELECT ?,?,?,? WHERE EXISTS(SELECT 1 FROM chunks WHERE id=? AND text=?) ON CONFLICT(chunk_id,model_version) DO UPDATE SET text_hash=excluded.text_hash,vector=excluded.vector", (row["id"], semantic.MODEL_VERSION, digest, passages.astype("float32").tobytes(), row["id"], row["text"]))
            _status["processed"] += len(batch)
        _status["state"] = "ready"
    except Exception:
        _status.update(state="unavailable", error="语义索引暂不可用，关键词检索仍可使用。")
    finally:
        _index_lock.release()
    return index_status(store, paper_id)


def semantic_scores(store, rows, query):
    if not semantic.available():
        return {}, {"available": False, "notice": "当前使用关键词与章节检索；未加载语义模型。"}
    try:
        import numpy as np
        known = {}
        for start in range(0, len(rows), 400):
            ids = [r["id"] for r in rows[start:start + 400]]
            if ids:
                entries = store.rows("SELECT chunk_id,text_hash,vector FROM semantic_vectors WHERE model_version=? AND chunk_id IN (" + ",".join("?" for _ in ids) + ")", (semantic.MODEL_VERSION, *ids))
                known.update({r["chunk_id"]: r for r in entries})
        selected, groups, offsets = [], [], []
        vector_count = 0
        row_bytes = semantic.VECTOR_DIMENSION * np.dtype(np.float32).itemsize
        for row in rows:
            item = known.get(row["id"])
            if not item or item["text_hash"] != hashlib.sha256(row["text"].encode()).hexdigest():
                continue
            blob = item["vector"]
            if not blob or len(blob) % row_bytes:
                continue
            passages = np.frombuffer(blob, dtype=np.float32).reshape(-1, semantic.VECTOR_DIMENSION)
            if np.isfinite(passages).all():
                selected.append(row["id"])
                groups.append(passages)
                offsets.append(vector_count)
                vector_count += len(passages)
        if not groups:
            return {}, {"available": False, "notice": "当前范围的语义索引正在准备，暂使用关键词检索。"}
        query_embedding = semantic.query_vector(query, str(semantic.model_directory()))
        passage_scores = np.concatenate(groups) @ query_embedding
        scores = np.maximum.reduceat(passage_scores, offsets)
        return {key: float(score) for key, score in zip(selected, scores)}, {"available": True, "model": semantic.MODEL_VERSION, "indexed_chunks": len(selected), "scope_chunks": len(rows), "notice": "本地多语言语义匹配已启用。" if len(selected) == len(rows) else f"部分语义索引已就绪（{len(selected)}/{len(rows)}），其余片段仍使用关键词检索。"}
    except Exception:
        return {}, {"available": False, "notice": "语义服务暂不可用，已降级为关键词检索。"}


async def install_model():
    directory = semantic.model_directory()
    directory.mkdir(parents=True, exist_ok=True)
    async with httpx.AsyncClient(timeout=90, follow_redirects=True) as client:
        for name, (remote, expected_size, expected_hash) in semantic.FILES.items():
            target = directory / name
            if target.is_file() and target.stat().st_size == expected_size and hashlib.sha256(target.read_bytes()).hexdigest() == expected_hash:
                print(f"Verified {name}", flush=True); continue
            temporary = target.with_suffix(target.suffix + ".download")
            digest = hashlib.sha256(); length = 0
            try:
                url = f"https://huggingface.co/{semantic.MODEL_REPOSITORY}/resolve/{semantic.MODEL_REVISION}/{remote}"
                async with client.stream("GET", url) as response:
                    response.raise_for_status()
                    with temporary.open("wb") as stream:
                        async for block in response.aiter_bytes():
                            length += len(block)
                            if length > expected_size:
                                raise ValueError("Unexpected model size")
                            digest.update(block); stream.write(block)
                if length != expected_size or digest.hexdigest() != expected_hash:
                    raise ValueError("Model asset verification failed")
                temporary.replace(target)
                print(f"Installed and verified {name} ({length} bytes)", flush=True)
            finally:
                temporary.unlink(missing_ok=True)
    print("Local multilingual model ready.", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Install a fixed local CPU embedding model and build the paper index.")
    parser.add_argument("--download-model", action="store_true")
    parser.add_argument("--index", action="store_true")
    args = parser.parse_args()
    if args.download_model:
        asyncio.run(install_model())
    if args.index:
        if not semantic.available():
            raise SystemExit("Run with --download-model first.")
        print(json.dumps(index_pending(Store(DATA_DIR)), ensure_ascii=False))


if __name__ == "__main__":
    main()
