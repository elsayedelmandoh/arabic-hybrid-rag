"""Chunking sweep on top of the retrieval ablation in `evaluate_span.py`.

`evaluate_span.py` fixes the chunking at 120 words / 30 overlap and varies the retriever.
This script does the opposite: it holds the eval set, the metric and the fusion constants
still and varies the chunking, for every retriever mode, so the question "does the chunk
size the repo picked actually matter?" gets a measured answer.

It is staged and resumable, because embedding a whole corpus on a small CPU box does not
fit in one sitting:

    PYTHONPATH=src python src/eval_chunking.py prepare --strategies fixed_120_30,fixed_60_15
    PYTHONPATH=src python src/eval_chunking.py embed   --strategies fixed_120_30 --max-seconds 90
    PYTHONPATH=src python src/eval_chunking.py eval    --strategies fixed_120_30 --max-seconds 90
    PYTHONPATH=src python src/eval_chunking.py report

`prepare` writes the chunk sets, `embed` computes bge-m3 vectors for them, `eval` runs the
four retrieval modes over `data/eval.jsonl` and scores them, `report` aggregates every
finished strategy into `docs/evals/chunking_sweep.{csv,md}` with paired bootstrap
confidence intervals against the 120/30 baseline.

Two embedding backends. The default is sentence-transformers, the same stack the rest of
the repo uses. `--backend onnx` runs an int8 ONNX export of the same bge-m3 and
bge-reranker-v2-m3 weights through onnxruntime, which needs about 1.1 GB of RAM instead of
2.2 GB per model; that is what the committed numbers were produced with, and the 120/30 row
was checked against the published run before anything else was trusted (see docs/CHUNKING.md).
"""
import argparse
import json
import math
import os
import re
import sys
import time

import numpy as np
from rank_bm25 import BM25Okapi

from chunkers import STRATEGIES, build_chunks
from config import ABSTAIN_THRESHOLD, RRF_K, TOP_K_RERANK, TOP_K_RETRIEVE

EVAL_PATH = "data/eval.jsonl"
CACHE_DIR = "data/results/chunking"
OUT_CSV = "docs/evals/chunking_sweep.csv"
OUT_MD = "docs/evals/chunking_sweep.md"
BASELINE = "fixed_120_30"
MODES = ["bm25", "dense", "hybrid", "hybrid_rerank"]
CONTEXT_WORDS = 600  # fixed-context budget for the secondary recall metric
EMBED_BATCH = 8
BOOTSTRAP = 10000
SEED = 20261209

AR_DIACRITICS = re.compile(r"[\u064B-\u0652\u0640]")
AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


# --- the normalization and tokenization of ingest.py, kept local -----------------------
# ingest.py imports sentence-transformers at module level, and this script has to run on
# boxes where torch is not installed. The two functions below are the same code; the check
# that they agree is the baseline row reproducing the published BM25 number exactly.
def normalize(t):
    t = AR_DIACRITICS.sub("", t)
    t = t.translate(AR_DIGITS)
    t = re.sub("[إأآا]", "ا", t)
    return t.replace("ى", "ي").replace("ة", "ه")


def tokenize(t):
    return re.findall(r"\w+", normalize(t).lower())


def norm_span(t):
    return normalize(t).lower()


# --- backends -------------------------------------------------------------------------
class SentenceTransformerEncoder:
    def __init__(self, name):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(name)

    def encode(self, texts):
        return np.asarray(self.model.encode(texts, normalize_embeddings=True, batch_size=EMBED_BATCH), dtype=np.float32)


class OnnxEncoder:
    """bge-m3 from its int8 ONNX export: CLS pooling, then L2 normalization."""

    def __init__(self, model_dir):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(os.path.join(model_dir, "model_quantized.onnx"), opts,
                                         providers=["CPUExecutionProvider"])
        self.tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self.tok.enable_truncation(max_length=512)
        self.tok.enable_padding(pad_id=1, pad_token="<pad>")

    def encode(self, texts):
        out = []
        for i in range(0, len(texts), EMBED_BATCH):
            batch = self.tok.encode_batch(texts[i:i + EMBED_BATCH])
            ids = np.asarray([b.ids for b in batch], dtype=np.int64)
            mask = np.asarray([b.attention_mask for b in batch], dtype=np.int64)
            hidden = self.sess.run(None, {"input_ids": ids, "attention_mask": mask})[0]
            out.append(hidden[:, 0, :])  # CLS pooling, as bge-m3 was trained
        v = np.vstack(out).astype(np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


class SentenceTransformerReranker:
    def __init__(self, name):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(name)

    def predict(self, pairs):
        return np.asarray(self.model.predict(pairs), dtype=float)


class OnnxReranker:
    """bge-reranker-v2-m3 from its int8 ONNX export; the sigmoid is applied once here."""

    def __init__(self, model_dir):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(os.path.join(model_dir, "model_quantized.onnx"), opts,
                                         providers=["CPUExecutionProvider"])
        self.tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self.tok.enable_truncation(max_length=512)
        self.tok.enable_padding(pad_id=1, pad_token="<pad>")

    def predict(self, pairs):
        out = []
        for i in range(0, len(pairs), 1):  # one pair at a time: padding to the batch's
            # longest passage costs more than the extra kernel launches save on a small CPU box
            batch = self.tok.encode_batch([list(p) for p in pairs[i:i + 1]])
            ids = np.asarray([b.ids for b in batch], dtype=np.int64)
            mask = np.asarray([b.attention_mask for b in batch], dtype=np.int64)
            logits = self.sess.run(None, {"input_ids": ids, "attention_mask": mask})[0]
            out.append(logits.reshape(len(batch), -1)[:, 0])
        z = np.concatenate(out).astype(float)
        return 1.0 / (1.0 + np.exp(-z))


def make_encoder(args):
    return OnnxEncoder(args.embed_model_dir) if args.backend == "onnx" else SentenceTransformerEncoder(args.embed_model)


def make_reranker(args):
    return OnnxReranker(args.rerank_model_dir) if args.backend == "onnx" else SentenceTransformerReranker(args.rerank_model)


# The two int8 models are about 1 GB resident each, which does not fit next to each other
# on a small box, so the stages load one at a time: the encoder embeds chunks and queries,
# the reranker scores candidate passages, never both at once.


# --- caching --------------------------------------------------------------------------
def cdir(strategy):
    return os.path.join(CACHE_DIR, strategy)


def load_eval():
    return [json.loads(l) for l in open(EVAL_PATH, encoding="utf-8") if l.strip()]


def prepare(strategy):
    os.makedirs(cdir(strategy), exist_ok=True)
    chunks = build_chunks(strategy)
    json.dump(chunks, open(os.path.join(cdir(strategy), "chunks.json"), "w", encoding="utf-8"), ensure_ascii=False)
    words = [len(c["text"].split()) for c in chunks]
    print(f"{strategy:14s} chunks={len(chunks):5d}  mean_words={np.mean(words):6.1f}  "
          f"min={min(words)} max={max(words)}")
    return chunks


def load_chunks(strategy):
    path = os.path.join(cdir(strategy), "chunks.json")
    if not os.path.exists(path):
        return prepare(strategy)
    return json.load(open(path, encoding="utf-8"))


# --- stages ---------------------------------------------------------------------------
def embed(strategy, encoder, max_seconds):
    chunks = load_chunks(strategy)
    n = len(chunks)
    path = os.path.join(cdir(strategy), "emb.npy")
    emb = np.load(path) if os.path.exists(path) else None
    done = 0 if emb is None else emb.shape[0]
    if emb is not None and done < n:  # resume: grow the partial matrix back to full size
        emb = np.vstack([emb, np.zeros((n - done, emb.shape[1]), dtype=np.float32)])
    t0 = time.time()
    while done < n and time.time() - t0 < max_seconds:
        batch = [c["text"] for c in chunks[done:done + EMBED_BATCH]]
        v = encoder.encode(batch)
        if emb is None:
            emb = np.zeros((n, v.shape[1]), dtype=np.float32)
        emb[done:done + len(batch)] = v
        done += len(batch)
        np.save(path, emb[:done])
    print(f"{strategy:14s} embedded {done}/{n}", flush=True)
    return done == n


def query_vectors(strategy, encoder):
    path = os.path.join(cdir(strategy), "qemb.npy")
    if os.path.exists(path):
        return np.load(path)
    qs = [r["question"] for r in load_eval()]
    if encoder is None:
        raise SystemExit(f"{strategy}: query vectors are missing, run the embed stage first")
    q = encoder.encode(qs)
    np.save(path, q)
    return q


def fuse(*rankings):
    """Reciprocal rank fusion, same formula and constant as retrieve.HybridRetriever.fuse."""
    scores = {}
    for r in rankings:
        for pos, idx in enumerate(r):
            scores[idx] = scores.get(idx, 0) + 1 / (RRF_K + pos + 1)
    return [i for i, _ in sorted(scores.items(), key=lambda x: -x[1])]


def evaluate(strategy, reranker, max_seconds):
    chunks = load_chunks(strategy)
    emb_path = os.path.join(cdir(strategy), "emb.npy")
    if not os.path.exists(emb_path):
        raise SystemExit(f"{strategy}: run the embed stage first")
    emb = np.load(emb_path)
    bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
    rows = load_eval()
    qemb = query_vectors(strategy, None)
    depth = max(TOP_K_RETRIEVE, TOP_K_RERANK)

    ranks_path = os.path.join(cdir(strategy), "ranks.json")
    keys = MODES + [f"{m}_deep" for m in MODES] + ["best_prob"]
    ranks = json.load(open(ranks_path, encoding="utf-8")) if os.path.exists(ranks_path) else {}
    for k in keys:
        ranks.setdefault(k, [None] * len(rows))
    probs_path = os.path.join(cdir(strategy), "rerank_probs.json")
    probs = json.load(open(probs_path, encoding="utf-8")) if os.path.exists(probs_path) else {}

    # pass 1: the lexical, dense and fused rankings, which cost no model calls
    for qi, row in enumerate(rows):
        if any(ranks[m][qi] is None for m in ("bm25", "dense", "hybrid")):
            q = row["question"]
            b = list(np.argsort(-bm25.get_scores(tokenize(q)))[:depth])
            d = list(np.argsort(-(emb @ qemb[qi]))[:depth])
            fused = fuse(b, d)
            ranks["bm25"][qi] = [chunks[i]["id"] for i in b[:TOP_K_RERANK]]
            ranks["dense"][qi] = [chunks[i]["id"] for i in d[:TOP_K_RERANK]]
            ranks["hybrid"][qi] = [chunks[i]["id"] for i in fused[:TOP_K_RERANK]]
            ranks["bm25_deep"][qi] = [chunks[i]["id"] for i in b]
            ranks["dense_deep"][qi] = [chunks[i]["id"] for i in d]
            ranks["hybrid_deep"][qi] = [chunks[i]["id"] for i in fused[:depth]]
    json.dump(ranks, open(ranks_path, "w", encoding="utf-8"), ensure_ascii=False)

    # pass 2: the cross-encoder, one query at a time, resumable
    by_id = {c["id"]: c for c in chunks}
    t0 = time.time()
    for qi, row in enumerate(rows):
        if ranks["hybrid_rerank"][qi] is not None:
            continue
        if time.time() - t0 > max_seconds:
            json.dump(ranks, open(ranks_path, "w", encoding="utf-8"), ensure_ascii=False)
            json.dump(probs, open(probs_path, "w", encoding="utf-8"))
            score(strategy, chunks, rows, ranks)  # score what is done, so a partial run still reports
            done = sum(1 for x in ranks["hybrid_rerank"] if x is not None)
            print(f"{strategy:14s} reranked {done}/{len(rows)} questions, rerun to continue", flush=True)
            return False
        cand = ranks["hybrid_deep"][qi][:TOP_K_RERANK * 4]
        missing = [cid for cid in cand if f"{qi}|{cid}" not in probs]
        if missing:
            scores = reranker.predict([(row["question"], by_id[cid]["text"]) for cid in missing])
            for cid, sc in zip(missing, scores):
                probs[f"{qi}|{cid}"] = float(sc)
        order = sorted(cand, key=lambda cid: -probs[f"{qi}|{cid}"])
        ranks["hybrid_rerank"][qi] = order[:TOP_K_RERANK]
        ranks["hybrid_rerank_deep"][qi] = order
        ranks["best_prob"][qi] = max(probs[f"{qi}|{cid}"] for cid in cand)
        json.dump(ranks, open(ranks_path, "w", encoding="utf-8"), ensure_ascii=False)
        json.dump(probs, open(probs_path, "w", encoding="utf-8"))

    json.dump(ranks, open(ranks_path, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(probs, open(probs_path, "w", encoding="utf-8"))
    score(strategy, chunks, rows, ranks)
    return True


def score(strategy, chunks, rows, ranks):
    """Per-question recall@5, MRR, fixed-budget recall and abstention for each mode."""
    by_id = {c["id"]: c for c in chunks}
    mean_words = float(np.mean([len(c["text"].split()) for c in chunks]))
    k_budget = max(1, int(round(CONTEXT_WORDS / mean_words)))
    ans = [i for i, r in enumerate(rows) if r.get("answerable", True)]
    un = [i for i, r in enumerate(rows) if not r.get("answerable", True)]
    res = {"strategy": strategy, "n_chunks": len(chunks), "mean_words": mean_words,
           "k_budget": k_budget, "n_answerable": len(ans), "n_unanswerable": len(un), "modes": {}}
    for mode in MODES:
        if any(ranks[mode][qi] is None for qi in ans):
            continue  # the reranking pass has not reached every question yet
        r5, mrr, rb = [], [], []
        deep_key = f"{mode}_deep"
        for qi in ans:
            gold = norm_span(rows[qi]["gold"])
            rel = [p for p, cid in enumerate(ranks[mode][qi]) if gold in norm_span(by_id[cid]["text"])]
            r5.append(1.0 if rel else 0.0)
            mrr.append(1.0 / (rel[0] + 1) if rel else 0.0)
            deep = ranks[deep_key][qi][:k_budget]
            relb = [p for p, cid in enumerate(deep) if gold in norm_span(by_id[cid]["text"])]
            rb.append(1.0 if relb else 0.0)
        entry = {"recall5": r5, "mrr": mrr, "recall_budget": rb,
                 "mean_recall5": float(np.mean(r5)), "mean_mrr": float(np.mean(mrr)),
                 "mean_recall_budget": float(np.mean(rb))}
        if mode == "hybrid_rerank" and un and all(ranks["best_prob"][qi] is not None for qi in un):
            ok = [1.0 if ranks["best_prob"][qi] < ABSTAIN_THRESHOLD else 0.0 for qi in un]
            entry["abstention"] = ok
            entry["mean_abstention"] = float(np.mean(ok))
        res["modes"][mode] = entry
    out = os.path.join(cdir(strategy), "results.json")
    json.dump(res, open(out, "w", encoding="utf-8"))
    print(f"{strategy:14s} chunks={len(chunks)} " + "  ".join(
        f"{m}: R@5={res['modes'][m]['mean_recall5']:.3f} MRR={res['modes'][m]['mean_mrr']:.3f}"
        for m in res["modes"]), flush=True)


def paired_bootstrap(a, b, n=BOOTSTRAP, seed=SEED):
    """Mean of a-b over questions, with a 95% percentile interval from paired resampling."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    d = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(a.mean() - b.mean()), float(lo), float(hi), float(np.mean(d <= 0))


def report(strategies):
    results = {}
    for s in strategies:
        p = os.path.join(cdir(s), "results.json")
        if os.path.exists(p):
            results[s] = json.load(open(p, encoding="utf-8"))
    if BASELINE not in results:
        raise SystemExit(f"baseline {BASELINE} has no results.json; run its stages first")
    order = [s for s in STRATEGIES if s in results]
    # a mode is reported only once every strategy has it, so a half-finished reranking
    # pass cannot leave a column of blanks in the middle of the table
    modes = [m for m in MODES if all(m in results[s]["modes"] for s in order)]
    lines = ["strategy,mode,n_chunks,mean_chunk_words,recall_at_5,mrr,recall_at_budget,k_budget,"
             "abstention,d_recall_at_5,d_recall_lo,d_recall_hi,p_leq_0,d_mrr,d_mrr_lo,d_mrr_hi"]
    for s in order:
        r = results[s]
        for mode in modes:
            m = r["modes"][mode]
            d_r, lo_r, hi_r, p_r = paired_bootstrap(m["recall5"], results[BASELINE]["modes"][mode]["recall5"])
            d_m, lo_m, hi_m, _ = paired_bootstrap(m["mrr"], results[BASELINE]["modes"][mode]["mrr"])
            abst = m.get("mean_abstention")
            lines.append(",".join([
                s, mode, str(r["n_chunks"]), f"{r['mean_words']:.1f}",
                f"{m['mean_recall5']:.4f}", f"{m['mean_mrr']:.4f}", f"{m['mean_recall_budget']:.4f}", str(r["k_budget"]),
                "" if abst is None else f"{abst:.4f}",
                f"{d_r:+.4f}", f"{lo_r:+.4f}", f"{hi_r:+.4f}", f"{p_r:.4f}",
                f"{d_m:+.4f}", f"{lo_m:+.4f}", f"{hi_m:+.4f}",
            ]))
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    open(OUT_CSV, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    md = [f"| Chunking | Mode | Chunks | Mean words | Recall@5 | MRR | Recall@%d-word budget | Δ Recall@5 vs 120/30 [95%% CI] |" % CONTEXT_WORDS,
          "|---|---|---:|---:|---:|---:|---:|---|"]
    for s in order:
        r = results[s]
        for mode in modes:
            m = r["modes"][mode]
            d_r, lo_r, hi_r, p_r = paired_bootstrap(m["recall5"], results[BASELINE]["modes"][mode]["recall5"])
            delta = "baseline" if s == BASELINE else f"{d_r:+.3f} [{lo_r:+.3f}, {hi_r:+.3f}]"
            md.append(f"| {s} | {mode} | {r['n_chunks']} | {r['mean_words']:.0f} | {m['mean_recall5']:.3f} | "
                      f"{m['mean_mrr']:.3f} | {m['mean_recall_budget']:.3f} (k={r['k_budget']}) | {delta} |")
    open(OUT_MD, "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwrote {OUT_CSV} and {OUT_MD}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["prepare", "embed", "eval", "report", "all"])
    ap.add_argument("--strategies", default=",".join(STRATEGIES))
    ap.add_argument("--backend", choices=["st", "onnx"], default="st")
    ap.add_argument("--embed-model", default="BAAI/bge-m3")
    ap.add_argument("--rerank-model", default="BAAI/bge-reranker-v2-m3")
    ap.add_argument("--embed-model-dir", default="/tmp/models/bge-m3")
    ap.add_argument("--rerank-model-dir", default="/tmp/models/bge-reranker")
    ap.add_argument("--max-seconds", type=float, default=90.0)
    args = ap.parse_args(argv)
    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]

    if args.stage == "report":
        return report(strategies)
    if args.stage == "prepare":
        for s in strategies:
            prepare(s)
        return
    if args.stage in ("embed", "all"):
        encoder = make_encoder(args)
        for s in strategies:
            embed(s, encoder, args.max_seconds)
        for s in [x for x in STRATEGIES if os.path.isdir(cdir(x))]:  # 42 queries each, cheap
            query_vectors(s, encoder)
        del encoder
    if args.stage in ("eval", "all"):
        for s in strategies:
            query_vectors(s, None)  # fail loudly if the embed stage never ran
        reranker = make_reranker(args)
        for s in strategies:
            evaluate(s, reranker, args.max_seconds)


if __name__ == "__main__":
    main()
