"""Retrieval over the help-centre corpus: dense (Chroma, cosine), BM25, hybrid RRF, re-rank.

Every document is indexed as the string "<doc_id>: <text>" because customers quote policy
identifiers. Dense embeddings: the brief's free path names all-MiniLM-L6-v2; the Hugging Face hub
was not reachable from the build machine, so the documented fallback is used: TF-IDF vectors
(character 3-5-grams within word boundaries, L2-normalised) with cosine similarity, fitted
deterministically on the 18 indexed strings. Set EMBEDDER=minilm to use sentence-transformers.
"""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache

import numpy as np

CORPUS_PATH = "data/help_center.json"
CHROMA_PATH = "chroma_store"
COLLECTION = "help_center"
RRF_K = 60


def load_corpus() -> list[dict]:
    return json.load(open(CORPUS_PATH, encoding="utf-8"))


def indexed_strings(corpus=None) -> list[str]:
    corpus = corpus or load_corpus()
    return [f"{d['doc_id']}: {d['text']}" for d in corpus]


def category_of(doc_id: str) -> str:
    return doc_id.split("-")[1]          # the two letters after ZPOL-


class Embedder:
    """Same model for documents and queries; returns unit-length float vectors."""

    def __init__(self):
        self.kind = os.environ.get("EMBEDDER", "tfidf")
        if self.kind == "minilm":
            from sentence_transformers import SentenceTransformer  # optional dependency
            self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            self.name = "all-MiniLM-L6-v2 (384-d)"
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.model = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True,
                                         sublinear_tf=True, norm="l2").fit(indexed_strings())
            self.name = f"TF-IDF char_wb 3-5-grams ({len(self.model.vocabulary_)}-d), dense stand-in"

    @property
    def dim(self) -> int:
        return 384 if self.kind == "minilm" else len(self.model.vocabulary_)

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.kind == "minilm":
            return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float64)
        v = self.model.transform(texts).toarray().astype(np.float64)
        n = np.linalg.norm(v, axis=1, keepdims=True)
        return np.divide(v, n, out=np.zeros_like(v), where=n > 0)


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return Embedder()


def chroma_client():
    import chromadb
    from chromadb.config import Settings
    return chromadb.PersistentClient(path=CHROMA_PATH, settings=Settings(anonymized_telemetry=False))


def build_index():
    """(Re)build the persisted cosine collection. Returns (collection, embeddings)."""
    corpus = load_corpus()
    docs = indexed_strings(corpus)
    emb = get_embedder().encode(docs)
    client = chroma_client()
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"}, embedding_function=None)
    col.add(ids=[d["doc_id"] for d in corpus], documents=docs, embeddings=emb.tolist(),
            metadatas=[{"category": category_of(d["doc_id"])} for d in corpus])
    return col, emb


@lru_cache(maxsize=1)
def get_collection():
    client = chroma_client()
    return client.get_collection(COLLECTION, embedding_function=None)


def dense_search(query: str, k: int = 10, where: dict | None = None) -> list[tuple[str, float]]:
    """[(doc_id, cosine similarity)] best first; similarity = 1 - Chroma cosine distance."""
    q = get_embedder().encode([query])[0].tolist()
    col = get_collection()
    n = min(k, col.count())
    res = col.query(query_embeddings=[q], n_results=n, where=where)
    return [(i, 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0])]


def bm25_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


@lru_cache(maxsize=1)
def _bm25():
    from rank_bm25 import BM25Okapi
    corpus = load_corpus()
    return BM25Okapi([bm25_tokens(s) for s in indexed_strings(corpus)]), [d["doc_id"] for d in corpus]


def bm25_search(query: str, k: int = 10) -> list[tuple[str, float]]:
    """BM25 (Okapi: tf saturation k1=1.5, idf, length normalisation b=0.75); positive scores only."""
    bm, ids = _bm25()
    scores = bm.get_scores(bm25_tokens(query))
    order = sorted(range(len(ids)), key=lambda i: (-scores[i], i))
    return [(ids[i], float(scores[i])) for i in order if scores[i] > 0][:k]


def hybrid_search(query: str, k: int = 10) -> list[tuple[str, float]]:
    """Reciprocal rank fusion of dense top 10 and BM25 top 10: sum of 1/(60 + rank)."""
    fused: dict[str, float] = {}
    for ranking in (dense_search(query, 10), bm25_search(query, 10)):
        for r, (doc, _) in enumerate(ranking, start=1):
            fused[doc] = fused.get(doc, 0.0) + 1.0 / (RRF_K + r)
    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:k]


def rerank_search(query: str, k: int = 10) -> tuple[list[tuple[str, float]], str]:
    """Hybrid top 10 re-ordered by a cross-encoder when one can be loaded; otherwise unchanged."""
    hyb = hybrid_search(query, 10)
    try:
        if os.environ.get("RERANKER", "none") == "none":
            raise RuntimeError("no cross-encoder configured")
        from sentence_transformers import CrossEncoder  # optional dependency
        ce = CrossEncoder(os.environ["RERANKER"])
        text = dict(zip([d["doc_id"] for d in load_corpus()], indexed_strings()))
        scores = ce.predict([(query, text[d]) for d, _ in hyb])
        out = sorted(zip([d for d, _ in hyb], map(float, scores)), key=lambda x: -x[1])
        return out[:k], os.environ["RERANKER"]
    except Exception:
        return hyb[:k], "none (identical to hybrid)"


def doc_text(doc_id: str) -> str:
    return {d["doc_id"]: d["text"] for d in load_corpus()}[doc_id]
