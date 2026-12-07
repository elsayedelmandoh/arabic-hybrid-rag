"""Ablation: Recall@k and MRR for bm25 / dense / hybrid / hybrid_rerank.
Eval file: data/eval.jsonl, one JSON per line: {"question": "...", "relevant_ids": ["file.txt#0"]}
Also reports abstention accuracy for lines with "answerable": false (relevant_ids = []).
"""
import json, sys
from retrieve import HybridRetriever
from config import ABSTAIN_THRESHOLD

def main(path="data/eval.jsonl", k=5, modes=None):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    r = HybridRetriever()
    ans = [x for x in rows if x.get("answerable", True)]
    for mode in (modes or ["bm25", "dense", "hybrid", "hybrid_rerank"]):
        hit = rr = 0
        for x in ans:
            ids = [c["id"] for c, _ in r.search(x["question"], mode)][:k]
            want = set(x["relevant_ids"])
            want_src = {w.split("#")[0] for w in want}
            rel = [i for i, d in enumerate(ids) if d in want or d.split("#")[0] in want_src]
            hit += bool(rel)
            rr += 1 / (rel[0] + 1) if rel else 0
        print(f"{mode:14s} Recall@{k}={hit/len(ans):.3f}  MRR={rr/len(ans):.3f}  (n={len(ans)})")
    un = [x for x in rows if not x.get("answerable", True)]
    if un and (modes is None or "hybrid_rerank" in modes):
        ok = sum(1 for x in un if (lambda h: not h or h[0][1] < ABSTAIN_THRESHOLD)(r.search(x["question"])))
        print(f"abstention accuracy on unanswerable: {ok/len(un):.3f} (n={len(un)})")

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/eval.jsonl"
    modes = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    main(path, modes=modes)
