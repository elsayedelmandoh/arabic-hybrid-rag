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

No numbers are recorded here yet. The code has been syntax-checked but not run end to end with the models, so the table below is deliberately empty. Run the command above on your own corpus to fill it.

| Method | Recall@5 | MRR |
|---|---|---|
| BM25 | | |
| bge-m3 dense | | |
| Hybrid (RRF) | | |
| Hybrid + rerank | | |

Abstention accuracy:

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

Note: the notebook loads `humain-ai/ALLaM-7B-Instruct-preview`, while `src/config.py` still carries the older `ALLaM-AI/...` id.

## License

No license file is included yet, so the code is not licensed for reuse.

## Status

Syntax-checked only, not yet run end to end with the models. Expect small fixes.
