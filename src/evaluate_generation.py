"""End-to-end answer evaluation: retrieve, rerank, then answer with ALLaM-7B.

Retrieval is the pipeline from retrieve.py (hybrid RRF over BM25 + bge-m3, then the
cross-encoder, top 5). Generation is generate.py: ALLaM-7B-Instruct in 4-bit NF4,
greedy decoding, answering only from the retrieved passages.

Answer quality is measured two ways against the gold answer span in data/eval.jsonl,
both after the same Arabic normalization the retriever uses:

  containment  the gold span appears verbatim in the generated answer
  token F1     SQuAD-style word-overlap F1 between the answer and the gold span

An abstention counts as a miss for both. Separately, abstention behaviour is measured
on the 10 unanswerable questions, and false abstentions on the 32 answerable ones.

    PYTHONPATH=src python src/evaluate_generation.py
"""
import json, os, re, sys, time
from collections import Counter

import torch

from config import ABSTAIN_THRESHOLD, TOP_K_RERANK
from retrieve import HybridRetriever
from generate import Generator

AR_DIACRITICS = re.compile(r"[\u064B-\u0652\u0640]")
AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
RESULTS_DIR = "data/results"
HITS_CACHE = "data/index/hits.json"

def norm(t):
    t = AR_DIACRITICS.sub("", t).translate(AR_DIGITS)
    t = re.sub("[إأآا]", "ا", t)
    return t.replace("ى", "ي").replace("ة", "ه").lower()

def tokens(t):
    return re.findall(r"\w+", norm(t))

def token_f1(pred, gold):
    p, g = tokens(pred), tokens(gold)
    if not p or not g:
        return 0.0
    overlap = sum((Counter(p) & Counter(g)).values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(p), overlap / len(g)
    return 2 * precision * recall / (precision + recall)

def retrieve_all(rows):
    if os.path.exists(HITS_CACHE):
        return json.load(open(HITS_CACHE, encoding="utf-8"))
    r = HybridRetriever()
    hits = {}
    for i, x in enumerate(rows):
        hits[str(i)] = [{"id": c["id"], "score": s, "text": c["text"]} for c, s in r.search(x["question"])]
    os.makedirs("data/index", exist_ok=True)
    json.dump(hits, open(HITS_CACHE, "w", encoding="utf-8"), ensure_ascii=False)
    del r
    torch.cuda.empty_cache()
    return hits

def main():
    rows = [json.loads(l) for l in open("data/eval.jsonl", encoding="utf-8") if l.strip()]
    hits = retrieve_all(rows)
    gen = Generator()
    out_rows = []
    for i, x in enumerate(rows):
        h = [(c, c["score"]) for c in hits[str(i)]]
        t0 = time.time()
        res = gen.answer(x["question"], h)
        rec = {
            "question": x["question"],
            "answerable": x.get("answerable", True),
            "gold": x.get("gold"),
            "answer": res["answer"],
            "abstained": res["abstained"],
            "sources": res["sources"],
            "best_rerank_prob": h[0][1] if h else None,
            "seconds": round(time.time() - t0, 2),
        }
        if rec["answerable"] and rec["gold"]:
            rec["containment"] = norm(rec["gold"]) in norm(res["answer"])
            rec["token_f1"] = round(token_f1(res["answer"], rec["gold"]), 4)
        out_rows.append(rec)
        print(f"[{i+1}/{len(rows)}] abstained={rec['abstained']} "
              f"f1={rec.get('token_f1', '-')} :: {x['question'][:50]}", flush=True)

    ans = [r for r in out_rows if r["answerable"]]
    un = [r for r in out_rows if not r["answerable"]]
    summary = {
        "date": time.strftime("%Y-%m-%d"),
        "questions": len(out_rows),
        "answerable": len(ans),
        "unanswerable": len(un),
        "containment_rate": round(sum(r["containment"] for r in ans) / len(ans), 3),
        "mean_token_f1": round(sum(r["token_f1"] for r in ans) / len(ans), 3),
        "answered": sum(1 for r in ans if not r["abstained"]),
        "false_abstentions": sum(1 for r in ans if r["abstained"]),
        "abstention_accuracy_unanswerable": round(sum(1 for r in un if r["abstained"]) / len(un), 3),
        "abstain_threshold": ABSTAIN_THRESHOLD,
        "top_k_rerank": TOP_K_RERANK,
        "model": "humain-ai/ALLaM-7B-Instruct-preview (4-bit NF4)",
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    json.dump({"summary": summary, "rows": out_rows},
              open(f"{RESULTS_DIR}/generation_eval.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n== generation summary ==")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"\nwrote {RESULTS_DIR}/generation_eval.json")

if __name__ == "__main__":
    main()
