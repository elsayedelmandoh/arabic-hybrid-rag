"""Hybrid retrieval: BM25 + bge-m3 dense, fused with RRF, then cross-encoder rerank."""
import json
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from config import *
from ingest import tokenize
from tracing import observe, update_span

class HybridRetriever:
    def __init__(self):
        self.chunks = json.load(open(f"{INDEX_DIR}/chunks.json", encoding="utf-8"))
        self._emb = None
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        self._embedder = None
        self._reranker = None

    @property
    def emb(self):
        if self._emb is None:
            self._emb = np.load(f"{INDEX_DIR}/emb.npy")
        return self._emb

    # lazy so a BM25-only run never loads a 2 GB encoder
    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = SentenceTransformer(EMBED_MODEL)
        return self._embedder

    @property
    def reranker(self):
        if self._reranker is None:
            self._reranker = CrossEncoder(RERANK_MODEL)
        return self._reranker

    def bm25_rank(self, q, k):
        s = self.bm25.get_scores(tokenize(q))
        return list(np.argsort(-s)[:k])

    def dense_rank(self, q, k):
        qe = self.embedder.encode([q], normalize_embeddings=True)[0]
        return list(np.argsort(-(self.emb @ qe))[:k])

    def fuse(self, *rankings):
        scores = {}
        for r in rankings:
            for pos, idx in enumerate(r):
                scores[idx] = scores.get(idx, 0) + 1 / (RRF_K + pos + 1)
        return [i for i, _ in sorted(scores.items(), key=lambda x: -x[1])]

    @observe(name="retrieve", as_type="retriever")
    def search(self, q, mode="hybrid_rerank"):
        """Same passages as `_search`, wrapped in one Langfuse span when tracing is on."""
        hits = self._search(q, mode)
        update_span(
            input={"question": q, "mode": mode},
            output=[
                {"chunk_id": c["id"], "source": c["source"], "reranker": s, "text": c["text"]}
                for c, s in hits
            ],
            metadata={
                "corpus_chunks": len(self.chunks),
                "top_k_retrieve": TOP_K_RETRIEVE,
                "top_k_rerank": TOP_K_RERANK,
                "abstain_threshold": ABSTAIN_THRESHOLD,
            },
        )
        return hits

    def _search(self, q, mode="hybrid_rerank"):
        """mode: bm25 | dense | hybrid | hybrid_rerank (used for ablation in evaluate.py)"""
        if mode == "bm25":
            ids = self.bm25_rank(q, TOP_K_RERANK)
            return [(self.chunks[i], None) for i in ids]
        if mode == "dense":
            ids = self.dense_rank(q, TOP_K_RERANK)
            return [(self.chunks[i], None) for i in ids]
        fused = self.fuse(self.bm25_rank(q, TOP_K_RETRIEVE), self.dense_rank(q, TOP_K_RETRIEVE))
        if mode == "hybrid":
            return [(self.chunks[i], None) for i in fused[:TOP_K_RERANK]]
        cand = fused[:TOP_K_RETRIEVE]
        # CrossEncoder(num_labels=1) already applies the sigmoid, so these are probabilities.
        # Applying sigmoid a second time squashes them into [0.5, 0.73] and the abstention gate can never fire.
        probs = np.asarray(self.reranker.predict([(q, self.chunks[i]["text"]) for i in cand]), dtype=float)
        order = np.argsort(-probs)[:TOP_K_RERANK]
        return [(self.chunks[cand[o]], float(probs[o])) for o in order]
