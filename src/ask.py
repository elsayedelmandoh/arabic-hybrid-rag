"""Ask one question from the command line: hybrid retrieval, reranking, abstention gate.

Prints the retrieved passages with their source documents, chunk ids and reranker
scores, the gate decision, and the citations - the same retrieval path the API in
`app.py` uses.

    PYTHONPATH=src python src/ask.py "ما المستويان الأساسيان للتعلم في تعلم الآلة؟"

On a small CPU box, set RAG_BF16=1 to load bge-m3 and the reranker in bfloat16
(about half the RAM; the numbers in the README come from the float32 run).
"""
import argparse
import ctypes
import gc
import os
import sys
import time

import torch

if os.environ.get("RAG_BF16") == "1":
    import sentence_transformers

    _st = sentence_transformers.SentenceTransformer
    _ce = sentence_transformers.CrossEncoder

    def _st_bf16(*args, **kwargs):
        kwargs.setdefault("model_kwargs", {})["torch_dtype"] = torch.bfloat16
        return _st(*args, **kwargs)

    def _ce_bf16(*args, **kwargs):
        kwargs.setdefault("automodel_args", {})["torch_dtype"] = torch.bfloat16
        return _ce(*args, **kwargs)

    sentence_transformers.SentenceTransformer = _st_bf16
    sentence_transformers.CrossEncoder = _ce_bf16

from config import ABSTAIN_THRESHOLD, TOP_K_RERANK, TOP_K_RETRIEVE  # noqa: E402
from retrieve import HybridRetriever  # noqa: E402
from tracing import flush, observe, update_span  # noqa: E402

if os.environ.get("RAG_BF16") == "1":
    import retrieve

    retrieve.SentenceTransformer = _st_bf16
    retrieve.CrossEncoder = _ce_bf16

ABSTAIN_MSG = "لا أستطيع الإجابة من المصادر المتاحة."


def fmt(name):
    return name.replace(".txt", "").replace("_", " ")


def search_low_ram(retriever, question):
    """retriever.search(), but free bge-m3 before the cross-encoder loads.

    Both models are 568M parameters; keeping them resident at once needs more than
    the 2 GB this was measured on, so the encoder is released once the query vector
    is computed.
    """
    dense_rank = retriever.dense_rank

    def dense_rank_then_free(q, k):
        ids = dense_rank(q, k)
        retriever._embedder = None
        gc.collect()
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass
        return ids

    retriever.dense_rank = dense_rank_then_free
    return retriever.search(question)


@observe(name="ask")
def main():
    parser = argparse.ArgumentParser(description="Ask one question over the committed corpus.")
    parser.add_argument("question")
    parser.add_argument("--threshold", type=float, default=ABSTAIN_THRESHOLD)
    args = parser.parse_args()
    update_span(input={"question": args.question})

    t0 = time.time()
    retriever = HybridRetriever()
    hits = search_low_ram(retriever, args.question)
    elapsed = time.time() - t0
    best = hits[0][1] if hits and hits[0][1] is not None else 0.0

    print(f"question   {args.question}")
    print(f"corpus     {len(retriever.chunks)} chunks from {len({c['source'] for c in retriever.chunks})} documents")
    print(f"pipeline   BM25 top {TOP_K_RETRIEVE} + bge-m3 dense top {TOP_K_RETRIEVE} -> RRF -> rerank top {TOP_K_RETRIEVE} -> keep {TOP_K_RERANK}")
    print(f"threshold  {args.threshold:.2f}")
    print(f"latency    {elapsed:.1f} s")
    print()

    if best < args.threshold:
        print(f"gate       CLOSED - best reranker score {best:.4f} is below the {args.threshold:.2f} threshold")
        print(f"answer     {ABSTAIN_MSG}")
        print()
        print("closest passages considered, all under the gate:")
    else:
        print(f"gate       OPEN - best reranker score {best:.4f} is above the {args.threshold:.2f} threshold")
        print()
        print("passages")

    for rank, (chunk, score) in enumerate(hits, 1):
        text = " ".join(chunk["text"].split())
        if len(text) > 420:
            text = text[:420].rsplit(" ", 1)[0] + " …"
        print()
        print(f"  [{rank}] {fmt(chunk['source'])} · {chunk['id']} · reranker {score:.4f}")
        print(f"      {text}")

    print()
    print(f"citations  {', '.join(c['id'] for c, _ in hits)}")
    flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
