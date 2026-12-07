# Arabic Hybrid RAG

Arabic question answering over your own documents: hybrid retrieval, cross-encoder reranking, citations, and an abstention gate that refuses when the evidence is weak.

## How it works

1. **Normalize and chunk** the Arabic text: strip diacritics and tatweel, unify the alef forms, ى to ي and ة to ه, then split into 120-word chunks with 30 words of overlap (`src/ingest.py`).
2. **Retrieve** with two independent rankers: BM25 (lexical, `rank-bm25`) and dense embeddings from `BAAI/bge-m3`.
3. **Fuse** both ranked lists with Reciprocal Rank Fusion (k = 60).
4. **Rerank** the top 20 fused passages with the cross-encoder `BAAI/bge-reranker-v2-m3` and keep the top 5.
5. **Abstain** instead of answering when the best reranked score is below `ABSTAIN_THRESHOLD` (0.35 in `src/config.py`).
6. **Generate** with ALLaM-7B loaded in 4-bit NF4, answering only from the retrieved passages and citing them as [n].

A component-by-component map of each stage, where it lives in the code and how to check it: [docs/SKILLS.md](docs/SKILLS.md).

## Requirements

- Python 3.10 or newer.
- A GPU for the 7B model. A free Colab T4 is enough with 4-bit loading (about 5 GB of weights instead of about 15 GB in fp16); CPU is not practical.
- No paid keys: bge-m3 and bge-reranker-v2-m3 are open, and ALLaM-7B-Instruct-preview is Apache-2.0 and not gated.

## Install

```
pip install -r requirements.txt
```

## Add your documents and questions

- Put Arabic `.txt` files in `data/docs/`. Around 30 files is a reasonable starting corpus.
- The corpus committed here is 32 Arabic Wikipedia articles about AI, machine learning and the computing topics around them, licensed CC BY-SA 4.0; `data/docs/SOURCES.md` lists every article and `tools/fetch_corpus.py` rebuilds them.
- Write `data/eval.jsonl`, one JSON object per line:
  - `{"question": "...", "relevant_ids": ["policy.txt#0"]}`
  - and for questions the corpus cannot answer: `{"question": "...", "relevant_ids": [], "answerable": false}`
- Chunk ids are `<file name>#<chunk index>` and are printed when the index is built.

## Build the index

```
PYTHONPATH=src python src/ingest.py
```

This writes `data/index/chunks.json` and `data/index/emb.npy`.

## Run the API

```
PYTHONPATH=src uvicorn app:app --app-dir src --port 8000
curl -X POST localhost:8000/ask -H 'content-type: application/json' -d '{"question":"..."}'
```

The response carries `answer`, `abstained`, and the `sources` (chunk id and reranker score) the answer was built from.

## Configuration

Tunables live in `src/config.py`: the three models, chunk size and overlap, top-k before and after reranking, the RRF constant, and the abstention threshold.

Optional tracing reads these environment variables, by name only:
`LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST`, `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`.
Copy `.env.example` to `.env` and fill in your own values. `.env` is git-ignored; never commit it.

```
pip install -r requirements-observability.txt
PYTHONPATH=src python src/eval_langsmith.py
```

## Evaluation

`src/evaluate.py` runs a retrieval ablation on `data/eval.jsonl` and prints Recall@5 and MRR for four configurations: BM25 only, dense only, hybrid (RRF), and hybrid plus reranking. It also reports abstention accuracy on the questions marked unanswerable.

```
PYTHONPATH=src python src/evaluate.py
```

Recall@5 is the share of questions whose relevant chunk appears in the top 5. MRR is the mean reciprocal rank of the first relevant chunk. Both measure retrieval only, not answer quality.

### Results

Measured 2026-12-07 on the committed corpus (32 documents, 415 chunks) and eval set (32 answerable questions plus 10 unanswerable ones), on **CPU only, no GPU**: bge-m3 and the reranker ran in float32 on one core and the full ablation took about an hour. A T4 run should be close but will not be bit-identical.

Relevance is chunk-level: a retrieved chunk counts only if it contains the question's answer span.

```
PYTHONPATH=src python src/evaluate_span.py data/eval.jsonl
```

| Method | Recall@5 | MRR |
|---|---|---|
| BM25 | 0.844 | 0.712 |
| bge-m3 dense | 0.875 | 0.875 |
| Hybrid (RRF) | 0.875 | 0.812 |
| Hybrid + rerank | 0.875 | 0.875 |

Abstention accuracy on the 10 unanswerable questions: **1.000** at the 0.35 threshold.

`src/evaluate.py` reports the same ablation with file-level relevance, which saturates on a corpus of 32 topically distinct documents: all four configurations score Recall@5 = 1.000 and MRR = 1.000. The chunk-level numbers above are the ones that discriminate.

**Not run: the ALLaM-7B generation step.** It needs a GPU (4-bit NF4, about 5 GB of weights); this run had none, so `src/generate.py`, the `/ask` endpoint and answer quality are still untested end to end. The Colab notebook below is the way to run that part.

One bug this run exposed: `CrossEncoder` with `num_labels=1` already returns sigmoid probabilities, and `retrieve.py` applied the sigmoid a second time, which squeezed every score into 0.5-0.73 and made the abstention gate unable to fire. Fixed here; before the fix the abstention accuracy was 0.000.

## Repository layout

```
src/          config, ingest, retrieve, generate, the FastAPI app, and evaluation
notebooks/    a Colab notebook that runs the whole pipeline on a free T4
data/docs/    your Arabic .txt documents (the committed README.txt explains the format)
data/eval.jsonl  labeled questions used by the evaluation
docs/         run guide, component map, and the observability walkthrough
```

## Colab

`notebooks/arabic_hybrid_rag_colab.ipynb` runs the pipeline end to end on a free T4 over a small built-in Arabic corpus and prints the BM25, dense, RRF and reranked rankings, the reranker scores, and the final cited answer. Upload it to Colab, choose a T4 GPU, and Run all. Steps and the memory budget: [docs/colab-notebook.md](docs/colab-notebook.md).

`src/config.py` now uses the current `humain-ai/ALLaM-7B-Instruct-preview` id, matching the notebook.

## License

No license file is included yet, so the code is not licensed for reuse.

## Status

Retrieval runs end to end on the committed corpus: BM25, bge-m3 dense, RRF fusion and cross-encoder reranking all produced the numbers above on 2026-12-07, on CPU. Generation with ALLaM-7B has not been run yet (needs a GPU); treat `src/generate.py` and the API as untested until the Colab notebook has been run once.
