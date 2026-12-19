# Arabic Hybrid RAG

Weights & Biases: [arabic-hybrid-retrieval-ablation](https://forge.coreweave.com/wandb/elsayedelmandoh7/arabic-hybrid-retrieval-ablation) - the logged run.

<figure align="center">
  <img src="docs/evals/figures/results.png" alt="chunk-level retrieval results: BM25, bge-m3 dense, hybrid RRF and hybrid plus reranker" width="80%">
  <figcaption>Measured chunk-level results on the 32-document Arabic corpus: Recall@5 and MRR for the four retrieval configurations, plus abstention accuracy on the 10 unanswerable questions.</figcaption>
</figure>

Arabic question answering over your own documents: hybrid retrieval, cross-encoder reranking, citations, and an abstention gate that refuses when the evidence is weak.

**Live demo:** https://elsayedelmandoh-arabic-hybrid-rag-demo.static.hf.space - BM25 retrieval and the retrieval eval running in the browser on this corpus; the dense encoder, the reranker and ALLaM-7B are shown there from a recorded run.

## Table of Contents
* [Overview](#overview)
* [Key Features](#key-features)
* [How it works](#how-it-works)
* [Results](#results)
  - [Evaluation](#evaluation)
  - [Generation results (answer quality)](#generation-results-answer-quality)
  - [Screenshots](#screenshots)
  - [Demo: one real run](#demo-one-real-run)
* [Observability with Langfuse (optional)](#observability-with-langfuse-optional)
* [Setup](#setup)
  - [0. Prerequisites](#0-prerequisites)
  - [1. Clone the Repository](#1-clone-the-repository)
  - [2. Create the Environment](#2-create-the-environment)
  - [3. Environment Variables](#3-environment-variables)
  - [4. Usage](#4-usage)
* [Project Structure](#project-structure)
* [Contributing](#contributing)
* [License](#license)
* [Author](#author)


## Overview
* **Problem:** Arabic question answering over a private corpus fails in two ways: lexical search misses paraphrases, dense search misses exact terms, and a model that always answers will happily answer from nothing when the retrieved passages are irrelevant.
* **Goal:** a retrieval pipeline that answers only from your own documents, shows which passages the answer came from, and refuses when the evidence is too weak.
* **Solution:** two independent rankers (BM25 and bge-m3 dense) fused with Reciprocal Rank Fusion, a cross-encoder reranker on top, an abstention threshold on the reranker score, and ALLaM-7B generating with citations. The aha moment was the reranker path: a second sigmoid was flattening every score into a narrow band, which made the abstention gate unable to fire.
* **Results:** on the committed corpus, hybrid plus reranking reaches Recall@5 0.875 and MRR 0.875 at chunk level, against BM25 at 0.844 / 0.712, and abstention is 1.000 on the 10 unanswerable questions. With ALLaM-7B answering on a free T4, 0.625 of the 32 answerable questions contain the gold span and mean token F1 is 0.323.
* **Status:** retrieval runs end to end on the committed corpus: BM25, bge-m3 dense, RRF fusion and cross-encoder reranking produced the numbers in [Results](#results) on 2026-12-07, on CPU. Generation with ALLaM-7B ran the same day on a free Colab T4 (4-bit NF4, about 5 GB of weights) and produced the generation table there too, over the same 42 questions.


## Key Features
* **Hybrid retrieval:** BM25 and bge-m3 dense ranking run independently and are fused with Reciprocal Rank Fusion, so exact Arabic terms and paraphrases both count.
* **Arabic-aware preprocessing:** diacritics, tatweel, alef forms, ى and ة are normalized before chunking, with overlapping 120-word chunks.
* **Cross-encoder reranking:** `BAAI/bge-reranker-v2-m3` rescores the top 20 fused passages and keeps the top 5.
* **Abstention gate:** questions whose best reranked score falls below 0.35 are refused instead of answered, and the gate scores 1.000 on the 10 unanswerable questions in the eval set.
* **Citations:** answers are built only from the retrieved passages and cite them as [n]; the API returns the source chunk ids and reranker scores.
* **FastAPI endpoint:** `POST /ask` returns `answer`, `abstained` and `sources`.
* **Retrieval ablation built in:** one command reports Recall@5 and MRR for BM25, dense, hybrid and hybrid plus reranking, at chunk and file level.
* **Observability:** a LangSmith evaluation script (`src/eval_langsmith.py`) that uploads the eval set as a dataset and scores retrieval hits, plus optional Langfuse tracing of retrieval and generation (`src/tracing.py`) that is off unless you set its keys.
* **Free stack:** bge-m3 and bge-reranker-v2-m3 are open, ALLaM-7B-Instruct-preview is Apache-2.0 and not gated, and the whole retrieval pipeline runs on CPU.


## How it works

1. **Normalize and chunk** the Arabic text: strip diacritics and tatweel, unify the alef forms, ى to ي and ة to ه, then split into 120-word chunks with 30 words of overlap (`src/ingest.py`).
2. **Retrieve** with two independent rankers: BM25 (lexical, `rank-bm25`) and dense embeddings from `BAAI/bge-m3`.
3. **Fuse** both ranked lists with Reciprocal Rank Fusion (k = 60).
4. **Rerank** the top 20 fused passages with the cross-encoder `BAAI/bge-reranker-v2-m3` and keep the top 5.
5. **Abstain** instead of answering when the best reranked score is below `ABSTAIN_THRESHOLD` (0.35 in `src/config.py`).
6. **Generate** with ALLaM-7B loaded in 4-bit NF4, answering only from the retrieved passages and citing them as [n].

**Why this shape:** lexical search misses paraphrases and dense search misses exact terms, so the two rankers run independently and Reciprocal Rank Fusion combines them, which is what lets exact Arabic terms and paraphrases both count. Reranking then reads each fused passage against the question before anything is generated, and the abstention gate keys on that reranker score rather than on a retrieval score. ALLaM-7B loads in 4-bit NF4 because that is what fits a free Colab T4 (about 5 GB of weights instead of about 15 GB in fp16), and everything up to generation runs on CPU.

**Parameters:** `src/config.py` holds the three model ids, chunk size and overlap, top-k before and after reranking, the RRF constant, and the abstention threshold. The model ids match the notebooks (`humain-ai/ALLaM-7B-Instruct-preview`).

A component-by-component map of each stage, where it lives in the code and how to check it: [docs/SKILLS.md](docs/SKILLS.md).


## Results

Retrieval quality is measured on its own first, then the full pipeline including generation. Screenshots of both runs are at the end of this section.

**Data and notebooks**

Kaggle notebook: https://www.kaggle.com/code/elsayedelmandoh/arabic-hybrid-retrieval-ablation - the same four retrieval configurations and the abstention gate scored on the 42-question eval set, run on Kaggle.

Dataset: [Kaggle](https://www.kaggle.com/datasets/elsayedelmandoh/arabic-ai-and-ml-corpus-with-retrieval-eval-set) and [Hugging Face](https://huggingface.co/datasets/elsayedelmandoh/arabic-ai-and-ml-corpus-with-retrieval-eval-set) - the 32-document corpus and the 42-question eval set, published in both places with the same files.

### Evaluation

`src/evaluate.py` runs a retrieval ablation on `data/eval.jsonl` and prints Recall@5 and MRR for four configurations: BM25 only, dense only, hybrid (RRF), and hybrid plus reranking. It also reports abstention accuracy on the questions marked unanswerable.

Recall@5 is the share of questions whose relevant chunk appears in the top 5. MRR is the mean reciprocal rank of the first relevant chunk. Both measure retrieval only, not answer quality.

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

Chunk size is not measured above: `config.py` fixes it at 120 words with 30 words of overlap. [docs/CHUNKING.md](docs/CHUNKING.md) sweeps five chunkings over the same four modes and eval set, with paired bootstrap intervals, and finds that chunking moves where the right passage ranks but not whether it is retrieved, and that once the cross-encoder is on top every chunking lands on the same 0.875 / 0.875.

`src/evaluate.py` reports the same ablation with file-level relevance, which saturates on a corpus of 32 topically distinct documents: all four configurations score Recall@5 = 1.000 and MRR = 1.000. The chunk-level numbers above are the ones that discriminate.

### Generation results (answer quality)

`src/evaluate_generation.py` runs the whole pipeline, retrieval plus ALLaM-7B generation, over the same 42 questions and scores each answer against the gold span in `data/eval.jsonl`, after the same Arabic normalization the retriever uses. An abstention counts as a miss.

```
PYTHONPATH=src python src/evaluate_generation.py
```

Measured 2026-12-07 on a free Colab T4 (16 GB): ALLaM-7B-Instruct-preview in 4-bit NF4, greedy decoding, the top 5 reranked passages, `ABSTAIN_THRESHOLD` 0.35.

| Metric | Value |
|---|---|
| Answer containment, 32 answerable questions | 0.625 |
| Mean token F1, 32 answerable questions | 0.323 |
| Questions answered without abstaining | 32 / 32 |
| False abstentions | 0 |
| Abstention accuracy, 10 unanswerable questions | 1.000 |

Containment is strict: the gold span has to appear in the answer verbatim after normalization, so a correct paraphrase scores zero, and an answer that pads around the span counts only if the span is intact. Token F1 is word overlap with the gold span, which penalizes padding.

Colab's own `transformers` (5.x) cannot load ALLaM's SentencePiece tokenizer, so that session pinned `transformers==4.46.3`, `sentence-transformers==3.3.1` and `protobuf>=7.36.1` before running. The retrieval ablation re-ran in the same T4 session and reproduced the CPU numbers above exactly. The executed notebook is [notebooks/arabic_hybrid_rag_full_eval.ipynb](notebooks/arabic_hybrid_rag_full_eval.ipynb).

One bug this run exposed: `CrossEncoder` with `num_labels=1` already returns sigmoid probabilities, and `retrieve.py` applied the sigmoid a second time, which squeezed every score into 0.5-0.73 and made the abstention gate unable to fire. Fixed here; before the fix the abstention accuracy was 0.000.

### Screenshots

Retrieval and the abstention gate on the committed corpus, run on CPU:

![An answerable question: five reranked passages with their chunk ids, reranker scores and citations](docs/images/retrieval-answerable-question.png)
*An answerable question. BM25 and bge-m3 each rank 20 passages, RRF fuses them, the cross-encoder reranks the top 20 and keeps 5, and the best reranker score (1.0000) opens the 0.35 gate.*

![A question the corpus cannot answer, refused by the abstention gate](docs/images/retrieval-abstained-question.png)
*A question the corpus cannot answer. The best reranker score (0.0000) falls below 0.35, so the gate closes and the pipeline refuses instead of answering.*

![Chunk-level retrieval ablation table](docs/images/retrieval-ablation.png)
*The chunk-level ablation on the 42-question eval set: BM25, bge-m3 dense, hybrid RRF and hybrid plus reranking, with abstention accuracy on the 10 unanswerable questions.*


### Demo: one real run

Also on YouTube: [arabic-hybrid-rag - hybrid Arabic RAG demo](https://youtu.be/uyyxEDvtzWA).

The `ask.py` CLI end to end on the committed corpus, on a CPU-only machine: the gate opening, the five reranked passages with their chunk ids and reranker scores, and the citations line.

![A real run of src/ask.py: hybrid retrieval, reranking, the abstention gate and the citations line](docs/images/ask-cli-demo.gif)
*A real run of `src/ask.py`, captured on a CPU-only machine and played back at 1.5x (the run itself took 16.6 s). This is the retrieval path ending at the citations line; the generated answer needs a GPU and is not part of this clip. Full-length mp4: [ask-cli-demo.mp4](docs/images/ask-cli-demo.mp4).*

## Observability with Langfuse (optional)

Tracing is off unless you turn it on. With `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` unset, `src/tracing.py` imports nothing from langfuse and hands every decorated function back unchanged: the default run is the same code path as before, fully offline, and no request leaves the machine.

To enable it:

```bash
pip install -r requirements-observability.txt
export LANGFUSE_PUBLIC_KEY=pk-lf-...      # or put both in .env
export LANGFUSE_SECRET_KEY=sk-lf-...
PYTHONPATH=src python src/ask.py "ما المستويان الأساسيان للتعلم في تعلم الآلة؟"
```

One trace per question then shows:

* a **`retrieve`** span with the five reranked passages, their chunk ids, source documents, reranker scores and full text, plus the corpus size and top-k settings;
* a **`generate`** generation with the exact prompt the model saw (system instruction, the numbered passages, the question), the answer, the model id, token usage and the abstention decision;
* the latency of both stages, so the slow one is visible without instrumenting anything else.

![The Langfuse trace list: one trace per question with its total latency](docs/images/langfuse-trace-list.png)
*The trace list. Each row is one question, with its total latency.*

![One trace opened: the ask span with its retrieve and generate children](docs/images/langfuse-trace-detail.png)
*One trace opened. `retrieve` took 1.06 s and returned the five passages with their chunk ids, source documents and reranker scores; `generate` took 2.01 s.*

![The generate span: the prompt sent to ALLaM and the answer it returned](docs/images/langfuse-trace-answer.png)
*The `generate` span: the system instruction, the five numbered passages and the question went in, and the cited answer came out. Captured from a real run on a free Colab T4.*

`src/ask.py` stops at the citations line, so it traces retrieval only. `POST /ask`, or the Colab snippet in [docs/OBSERVABILITY.md](docs/OBSERVABILITY.md), traces generation too, and a question the corpus cannot answer is traced with the gate closed and the refusal recorded as the output.

Steps and what to look for in the UI: [docs/OBSERVABILITY.md](docs/OBSERVABILITY.md).

## Setup

### 0. Prerequisites
Before running this project, ensure you have the following installed:
* [Git](https://git-scm.com/)
* Python 3.10 or newer
* A GPU for the 7B model. A free Colab T4 is enough with 4-bit loading (about 5 GB of weights instead of about 15 GB in fp16); CPU is not practical for generation.
* No paid keys: bge-m3 and bge-reranker-v2-m3 are open, and ALLaM-7B-Instruct-preview is Apache-2.0 and not gated.

### 1. Clone the Repository
```bash
git clone https://github.com/elsayedelmandoh/arabic-hybrid-rag
cd arabic-hybrid-rag
```

### 2. Create the Environment
```bash
pip install -r requirements.txt
```

### 3. Environment Variables
Tracing is optional and reads these variables by name only:
`LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST`, `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`.

Copy `.env.example` to `.env` and fill in your own values. `.env` is git-ignored; never commit it.
```bash
pip install -r requirements-observability.txt
PYTHONPATH=src python src/eval_langsmith.py
```

### 4. Usage

Add your documents and questions:
- Put Arabic `.txt` files in `data/docs/`. Around 30 files is a reasonable starting corpus.
- The corpus committed here is 32 Arabic Wikipedia articles about AI, machine learning and the computing topics around them, licensed CC BY-SA 4.0; `data/docs/SOURCES.md` lists every article and `tools/fetch_corpus.py` rebuilds them.
- Write `data/eval.jsonl`, one JSON object per line:
  - `{"question": "...", "relevant_ids": ["policy.txt#0"]}`
  - and for questions the corpus cannot answer: `{"question": "...", "relevant_ids": [], "answerable": false}`
- Chunk ids are `<file name>#<chunk index>` and are printed when the index is built.

Build the index:
```bash
PYTHONPATH=src python src/ingest.py
```
This writes `data/index/chunks.json` and `data/index/emb.npy`.

Run the API:
```bash
PYTHONPATH=src uvicorn app:app --app-dir src --port 8000
curl -X POST localhost:8000/ask -H 'content-type: application/json' -d '{"question":"..."}'
```
The response carries `answer`, `abstained`, and the `sources` (chunk id and reranker score) the answer was built from.

Ask a single question from the command line:
```bash
PYTHONPATH=src python src/ask.py "ما المستويان الأساسيان للتعلم في تعلم الآلة؟"
```
It prints the retrieved passages with their source documents, chunk ids and reranker scores, the gate decision, and the citations.

Evaluation: `src/evaluate_span.py` (chunk-level retrieval), `src/evaluate.py` (file-level) and `src/evaluate_generation.py` (retrieval plus generation) are documented with the numbers they produce in [Results](#results).

Configuration: tunables live in `src/config.py`.

Colab: `notebooks/arabic_hybrid_rag_colab.ipynb` runs the pipeline end to end on a free T4 over a small built-in Arabic corpus and prints the BM25, dense, RRF and reranked rankings, the reranker scores, and the final cited answer. Upload it to Colab, choose a T4 GPU, and Run all. Steps and the memory budget: [docs/colab-notebook.md](docs/colab-notebook.md). The executed run behind the generation numbers above is [notebooks/arabic_hybrid_rag_full_eval.ipynb](notebooks/arabic_hybrid_rag_full_eval.ipynb), kept with its outputs.


## Project Structure
```
src/          config, ingest, retrieve, generate, the FastAPI app, the ask.py CLI, and evaluation
notebooks/    a Colab notebook that runs the whole pipeline on a free T4
data/docs/    your Arabic .txt documents (the committed corpus is listed in data/docs/SOURCES.md)
data/eval.jsonl  labeled questions used by the evaluation
docs/         run guide, component map, and the observability walkthrough
```

A component-by-component map of the pipeline: [docs/SKILLS.md](docs/SKILLS.md).


## Contributing
Contributions are welcome! If you'd like to improve this project, please follow these steps:
1. Fork the repository.
2. Create a branch for your feature or bug fix (git checkout -b feature/my-new-feature).
3. Commit your changes with clear messages (git commit -m 'add some feature').
4. Push to your fork (git push origin feature/my-new-feature)
5. Open a pull request.

## License

MIT, copyright Elsayed Elmandoh 2026. The full text is in [LICENSE](LICENSE).
The 32-document corpus in `data/docs/` is Arabic Wikipedia material under CC BY-SA 4.0, listed in
`data/docs/SOURCES.md`; the MIT license covers this repository's code, not those texts.

## Author

Developed by

* Elsayed Elmandoh - NLP/LLM Engineer - [elsayedelmandoh.github.io](https://elsayedelmandoh.github.io/)
