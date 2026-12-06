# Colab notebook: run the pipeline on a free T4

`arabic_hybrid_rag_colab.ipynb` runs this project end to end on a free Colab T4: BM25 + bge-m3 dense retrieval, RRF fusion, bge-reranker-v2-m3, then ALLaM-7B in 4-bit answering with `[n]` citations, over a small built-in Arabic corpus.

It is self-contained on purpose: the pipeline code is written out in the cells (same functions as `src/`), so it runs without cloning this private repo and without a Hugging Face token.

## How to run

1. Open <https://colab.research.google.com>, `File > Upload notebook`, pick the `.ipynb`.
2. `Runtime > Change runtime type > T4 GPU`.
3. `Runtime > Run all`. About 10 minutes on a free T4, most of it downloading weights (about 20 GB of disk).

## What it shows

- Arabic normalization and overlapping chunking (`normalize`, `tokenize`, `chunk` from `src/ingest.py`).
- BM25 ranking and bge-m3 dense ranking side by side, then the RRF-fused order.
- Reranker scores per passage, and the abstention decision when the top score is below `ABSTAIN_THRESHOLD`.
- ALLaM-7B answering one question with citations and refusing a second question the corpus cannot answer.

## Memory budget on a 16 GB T4

| Stage | Loaded | Peak VRAM |
|---|---|---|
| bge-m3 embeddings | ~2.3 GB | ~3 GB |
| bge-reranker-v2-m3 | ~2.3 GB | ~3 GB |
| ALLaM-7B, 4-bit NF4 | ~5 GB | ~6 GB |

The notebook frees the embedding model and the reranker before loading the 7B, so the stages never compete for VRAM.

## What it does not do

- It does not run `src/evaluate.py`. The Recall@k / MRR numbers for the CV come from the ablation on your own `data/eval.jsonl`, not from this demo.
- The sample corpus is five short documents. Replace `DOCS` in cell 3 with real Arabic files, or mount Drive.

## Note on the model id

`src/config.py` says `ALLaM-AI/ALLaM-7B-Instruct-preview`; the model now lives at `humain-ai/ALLaM-7B-Instruct-preview` (the org was renamed). The old id still resolves, but the notebook uses the current one.
