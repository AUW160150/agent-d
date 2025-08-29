# app/retrieval.py
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

@dataclass
class Chunk:
    source_id: str   # e.g., "S1"
    chunk_id: str    # e.g., "S1-0001"
    text: str

def chunk_text(text: str, source_id: str, max_chars: int = 1000, overlap: int = 120) -> List[Chunk]:
    if not text: return []
    out: List[Chunk] = []
    i = 0; k = 1
    while i < len(text):
        piece = text[i:i+max_chars].strip()
        if piece:
            out.append(Chunk(source_id, f"{source_id}-{k:04d}", piece))
            k += 1
        i += max_chars - overlap
    return out

class TfIdfIndex:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.doc_matrix = None
        self.chunks: List[Chunk] = []

    def fit(self, chunks: List[Chunk]):
        self.chunks = chunks
        texts = [c.text for c in chunks] if chunks else [""]
        self.doc_matrix = self.vectorizer.fit_transform(texts)

    def search(self, query: str, top_k: int = 5) -> List[Tuple[Chunk, float]]:
        if not self.chunks or self.doc_matrix is None or not query.strip():
            return []
        qv = self.vectorizer.transform([query])
        sims = cosine_similarity(qv, self.doc_matrix).ravel()
        idxs = sims.argsort()[::-1][:top_k]
        return [(self.chunks[i], float(sims[i])) for i in idxs]
