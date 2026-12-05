# Arabic Hybrid RAG (BM25 + bge-m3 + reranker + ALLaM-7B 4-bit)

Arabic question answering over your own documents.

Pipeline: normalize Arabic -> chunk -> BM25 and bge-m3 dense retrieval -> RRF fusion -> bge-reranker-v2-m3 -> abstain if the top score is below a threshold -> ALLaM-7B (4-bit NF4) answers with [n] citations.

Every skill used here, where it is in the code, and the checklist to finish before putting it on your CV: [docs/SKILLS.md](docs/SKILLS.md).

## Run
```
pip install -r requirements.txt
# put Arabic .txt files in data/docs, write data/eval.jsonl
PYTHONPATH=src python src/ingest.py
PYTHONPATH=src python src/evaluate.py
PYTHONPATH=src uvicorn app:app --app-dir src --port 8000
curl -X POST localhost:8000/ask -H 'content-type: application/json' -d '{"question":"..."}'
```
A GPU is needed for ALLaM (free Colab T4 works for 4-bit).

## Colab, no local GPU
`notebooks/arabic_hybrid_rag_colab.ipynb` runs the whole pipeline on a free T4 (ALLaM-7B in 4-bit), over a small built-in Arabic corpus, printing the BM25/dense/RRF rankings, the reranker scores and the final cited answer. Upload it to Colab, pick T4 GPU, Run all. Steps and the memory budget: [docs/colab-notebook.md](docs/colab-notebook.md).

## Phase 2: observability (optional, after the pipeline runs)
Add Langfuse and LangSmith tracing and tracked evaluation. Steps are in [docs/arabic-rag-and-observability-projects.md](docs/arabic-rag-and-observability-projects.md).
```
pip install -r requirements-observability.txt
cp .env.example .env   # fill in your own keys, never commit .env
PYTHONPATH=src python src/eval_langsmith.py
```

## Status
The code is syntax-checked only, not yet run with the models. Expect small fixes. Add skills to your CV only after you run it and have your own results.

## Results
Fill in after you run it (do not copy numbers from anywhere else):

| Method | Recall@5 | MRR |
|---|---|---|
| BM25 | | |
| bge-m3 dense | | |
| Hybrid (RRF) | | |
| Hybrid + rerank | | |

Abstention accuracy: 
