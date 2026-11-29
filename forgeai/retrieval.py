"""Retrieval: a dependency-free BM25 index.

Why BM25 and not embeddings? It runs anywhere with zero model downloads, it is
deterministic (easier to evaluate "retrieval miss" separately from model
errors), and on small policy / catalogue corpora it is hard to beat. The
retrieval *parameters* are part of the declarative agent definition, so the
optimizer can tune them.
"""
from __future__ import annotations

import math
from collections import Counter

from .docs import Chunk
from .textutil import tokens


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.4, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        # index heading + body, so "leave policy" style questions hit the section title
        self._tf = [Counter(tokens(c.section + " " + c.text)) for c in chunks]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg = (sum(self._len) / len(self._len)) if self._len else 1.0
        df: Counter = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = len(chunks)
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        q = tokens(query)
        scored = []
        for i, tf in enumerate(self._tf):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self._idf.get(t, 0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self._len[i] / self._avg))
            if s > 0:
                scored.append((self.chunks[i], s))
        scored.sort(key=lambda x: -x[1])
        return scored[:k]

    @staticmethod
    def coverage(query: str, chunk: Chunk) -> float:
        """Fraction of distinct query terms that appear in the chunk (0..1).

        Used as a cheap, model-free 'is this question even about our documents'
        signal for the optional retrieval gate.
        """
        q = set(tokens(query))
        if not q:
            return 0.0
        c = set(tokens(chunk.section + " " + chunk.text))
        return len(q & c) / len(q)
