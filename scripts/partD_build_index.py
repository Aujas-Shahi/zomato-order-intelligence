"""Rebuild the persisted Chroma collection (cosine) from data/help_center.json.

Run from the repository root:  PYTHONPATH=. python scripts/partD_build_index.py
The chroma_store/ folder is gitignored; this one command recreates it.
"""
import numpy as np

from app.retrieval import CHROMA_PATH, build_index, get_embedder, indexed_strings

col, emb = build_index()
emb_dim = get_embedder().dim
assert emb.shape == (18, emb_dim), emb.shape
assert np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-6)
print(f"Embedder: {get_embedder().name}")
print(f"Vectors: {emb.shape[0]} x {emb.shape[1]}, all unit length (within 1e-6)")
print(f"Collection '{col.name}' at {CHROMA_PATH}/ with space={col.metadata.get('hnsw:space')}: count = {col.count()}")
print(f"Longest indexed string: {max(len(s) for s in indexed_strings())} characters")
