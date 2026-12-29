"""Hybrid retrieval: BM25 (lexical) + dense vectors (semantic), fused with Reciprocal Rank Fusion.

Dense vectors use sentence-transformers if installed (free, local). Otherwise we fall back to
TF-IDF + TruncatedSVD (LSA), so the project works with zero extra downloads.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .nlp import tokenize


@dataclass
class Chunk:
    id: int
    doc_id: str
    doc_name: str
    page: int
    text: str
    meta: dict = field(default_factory=dict)


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs: list[list[str]] = []
        self.df: dict[str, int] = {}
        self.avgdl = 0.0

    def fit(self, texts: list[str]):
        self.docs = [tokenize(t) for t in texts]
        self.df = {}
        for d in self.docs:
            for t in set(d):
                self.df[t] = self.df.get(t, 0) + 1
        self.avgdl = sum(len(d) for d in self.docs) / max(len(self.docs), 1)

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        n = len(self.docs)
        out = np.zeros(n)
        for i, d in enumerate(self.docs):
            if not d:
                continue
            tf: dict[str, int] = {}
            for t in d:
                tf[t] = tf.get(t, 0) + 1
            s = 0.0
            for t in q:
                if t not in tf:
                    continue
                idf = math.log(1 + (n - self.df[t] + 0.5) / (self.df[t] + 0.5))
                s += idf * tf[t] * (self.k1 + 1) / (tf[t] + self.k1 * (1 - self.b + self.b * len(d) / self.avgdl))
            out[i] = s
        return out


class DenseIndex:
    def __init__(self):
        self.model = None
        try:  # optional upgrade
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer("all-MiniLM-L6-v2")
            self.backend = "sentence-transformers/all-MiniLM-L6-v2"
        except Exception:
            self.backend = "tfidf-lsa"
        self.matrix: np.ndarray | None = None
        self.tfidf = None
        self.svd = None

    def fit(self, texts: list[str]):
        if not texts:
            self.matrix = None
            return
        if self.model is not None:
            self.matrix = np.asarray(self.model.encode(texts, normalize_embeddings=True))
            return
        self.tfidf = TfidfVectorizer(tokenizer=tokenize, lowercase=False, ngram_range=(1, 2),
                                     sublinear_tf=True, token_pattern=None)
        X = self.tfidf.fit_transform(texts)
        dims = max(1, min(128, X.shape[0] - 1, X.shape[1] - 1))
        if dims >= 2:
            self.svd = TruncatedSVD(n_components=dims, random_state=42)
            M = self.svd.fit_transform(X)
        else:
            M = X.toarray()
        norms = np.linalg.norm(M, axis=1, keepdims=True)
        self.matrix = M / np.where(norms == 0, 1, norms)

    def scores(self, query: str) -> np.ndarray:
        if self.matrix is None:
            return np.zeros(0)
        if self.model is not None:
            q = np.asarray(self.model.encode([query], normalize_embeddings=True))[0]
        else:
            v = self.tfidf.transform([query])
            q = self.svd.transform(v)[0] if self.svd is not None else v.toarray()[0]
            n = np.linalg.norm(q)
            q = q / n if n else q
        return self.matrix @ q


def rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return fused


class HybridIndex:
    def __init__(self):
        self.chunks: list[Chunk] = []
        self.bm25 = BM25()
        self.dense = DenseIndex()

    def rebuild(self, chunks: list[Chunk]):
        self.chunks = chunks
        texts = [c.text for c in chunks]
        self.bm25.fit(texts)
        self.dense.fit(texts)

    def search(self, query: str, top_k: int = 5, doc_ids: list[str] | None = None):
        if not self.chunks:
            return []
        allowed = [i for i, c in enumerate(self.chunks) if not doc_ids or c.doc_id in doc_ids]
        if not allowed:
            return []
        b = self.bm25.scores(query)
        d = self.dense.scores(query)
        b_rank = [i for i in sorted(allowed, key=lambda i: -b[i]) if b[i] > 0][:20]
        d_rank = sorted(allowed, key=lambda i: -d[i])[:20]
        fused = rrf([b_rank, d_rank])
        top = sorted(fused, key=lambda i: -fused[i])[:top_k]
        return [(self.chunks[i], float(fused[i]), float(b[i]), float(d[i])) for i in top]
