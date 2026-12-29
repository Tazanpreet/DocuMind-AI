"""Document store: ingest -> chunk -> index. Persists chunks to JSON so restarts keep data."""
from __future__ import annotations
import hashlib
import json
import threading
from pathlib import Path

from .loaders import load_any
from .nlp import chunk_text, clean_text, extract_entities, keywords
from .retrieval import Chunk, HybridIndex

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class DocumentStore:
    def __init__(self, persist: bool = True):
        self.persist = persist
        self.lock = threading.Lock()
        self.docs: dict[str, dict] = {}
        self.chunks: list[Chunk] = []
        self.index = HybridIndex()
        if persist:
            DATA_DIR.mkdir(exist_ok=True)
            self._load()

    def _file(self) -> Path:
        return DATA_DIR / "store.json"

    def _load(self):
        f = self._file()
        if not f.exists():
            return
        raw = json.loads(f.read_text(encoding="utf-8"))
        self.docs = raw["docs"]
        self.chunks = [Chunk(**c) for c in raw["chunks"]]
        self.index.rebuild(self.chunks)

    def _save(self):
        if not self.persist:
            return
        self._file().write_text(json.dumps({
            "docs": self.docs, "chunks": [c.__dict__ for c in self.chunks]}), encoding="utf-8")

    def add(self, filename: str, data: bytes) -> dict:
        doc_id = hashlib.sha1(data).hexdigest()[:12]
        with self.lock:
            if doc_id in self.docs:
                return {**self.docs[doc_id], "duplicate": True}
            pages = load_any(filename, data)
            new_chunks, full = [], []
            for page, raw in pages:
                text = clean_text(raw)
                full.append(text)
                for piece in chunk_text(text):
                    new_chunks.append(Chunk(id=len(self.chunks) + len(new_chunks), doc_id=doc_id,
                                            doc_name=filename, page=page, text=piece))
            if not new_chunks:
                raise ValueError("No extractable text found (scanned PDF? try OCR first).")
            joined = "\n".join(full)
            self.docs[doc_id] = {"id": doc_id, "name": filename, "pages": len(pages),
                                 "chunks": len(new_chunks), "words": len(joined.split()),
                                 "keywords": keywords(joined), "entities": extract_entities(joined)}
            self.chunks.extend(new_chunks)
            self.index.rebuild(self.chunks)
            self._save()
            return self.docs[doc_id]

    def remove(self, doc_id: str) -> bool:
        with self.lock:
            if doc_id not in self.docs:
                return False
            del self.docs[doc_id]
            self.chunks = [c for c in self.chunks if c.doc_id != doc_id]
            for i, c in enumerate(self.chunks):
                c.id = i
            self.index.rebuild(self.chunks)
            self._save()
            return True
