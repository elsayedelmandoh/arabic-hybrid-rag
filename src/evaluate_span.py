"""Chunk-level retrieval metrics: a retrieved chunk counts as relevant only when it contains
the question's gold answer span (the "gold" field in data/eval.jsonl).

The file-level metric in evaluate.py is easy to saturate, because a corpus of topically
distinct documents puts almost any lexical hit inside the right file. This script measures
whether the answer itself was retrieved.

    PYTHONPATH=src python src/evaluate_span.py data/eval.jsonl bm25,dense,hybrid,hybrid_rerank
"""
import json, re, sys
from retrieve import HybridRetriever
from config import ABSTAIN_THRESHOLD, TOP_K_RERANK

AR_DIACRITICS = re.compile(r"[\u064B-\u0652\u0640]")
AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

def norm(t):
    t = AR_DIACRITICS.sub("", t).translate(AR_DIGITS)
    t = re.sub("[إأآا]", "ا", t)
    return t.replace("ى", "ي").replace("ة", "ه").lower()

def main(path="data/eval.jsonl", modes=None):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    modes = modes or ["bm25", "dense", "hybrid", "hybrid_rerank"]
    r = HybridRetriever()
    ans = [x for x in rows if x.get("answerable", True) and x.get("gold")]
    for mode in modes:
        hit = rr = 0
        for x in ans:
            hits = r.search(x["question"], mode)[:TOP_K_RERANK]
            g = norm(x["gold"])
            rel = [i for i, (c, _) in enumerate(hits) if g in norm(c["text"])]
            hit += bool(rel)
            rr += 1 / (rel[0] + 1) if rel else 0
        print(f"{mode:14s} chunk-level Recall@{TOP_K_RERANK}={hit/len(ans):.3f}  MRR={rr/len(ans):.3f}  (n={len(ans)})")
    un = [x for x in rows if not x.get("answerable", True)]
    if un and "hybrid_rerank" in modes:
        ok = sum(1 for x in un if (lambda h: not h or h[0][1] < ABSTAIN_THRESHOLD)(r.search(x["question"])))
        print(f"abstention accuracy on unanswerable: {ok/len(un):.3f} (n={len(un)}, threshold={ABSTAIN_THRESHOLD})")

if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else "data/eval.jsonl"
    m = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    main(p, m)
