# Running the pipeline end to end

This is the record of the run behind the numbers in [Results](../README.md#results): what was executed, on what hardware, how to reproduce it, and what the numbers do and do not support.

**Run date: 2026-12-07.** Retrieval ran on CPU (float32) and was reproduced exactly in the GPU session. Generation ran once, on a free Colab Tesla T4 (16 GB), with ALLaM-7B-Instruct-preview in 4-bit NF4.

The executed notebook, kept with its real outputs, is [notebooks/arabic_hybrid_rag_full_eval.ipynb](../notebooks/arabic_hybrid_rag_full_eval.ipynb). Every figure below appears there or in the README.

## 1. Environment

```bash
git clone https://github.com/elsayedelmandoh/arabic-hybrid-rag
cd arabic-hybrid-rag
pip install -r requirements.txt
pip install "transformers==4.46.3" "sentence-transformers==3.3.1" "protobuf>=7.36.1"
```

The session that produced the numbers: Python 3.13, torch 2.14.1+cu130, CUDA 13.0 (driver 580.82.07), Tesla T4 with 15360 MiB.

The three pins are not decoration. Colab's default `transformers` 5.x cannot load ALLaM's SentencePiece tokenizer: it falls back to a TikToken extractor and dies on `tokenizer.model`. `sentencepiece` also needs a protobuf runtime at least as new as its generated code, and Colab pinned 6.33.6 against gencode 7.36.1. Both tracebacks are kept in the notebook, because the retrieval numbers came out of the same cell that hit them.

Models, all free and ungated, no Hugging Face token:

| Role | Model |
|---|---|
| Dense retrieval | `BAAI/bge-m3` |
| Reranker | `BAAI/bge-reranker-v2-m3` |
| Generation | `humain-ai/ALLaM-7B-Instruct-preview` (Apache-2.0) |

ALLaM loads in 4-bit NF4 through `bitsandbytes`, about 5 GB of weights in three shards (4.98, 4.99 and 4.03 GB), instead of roughly 15 GB in fp16.

## 2. Corpus and eval set

- **Corpus:** 32 Arabic Wikipedia articles on AI, machine learning and the computing topics around them, each truncated to its first 8000 characters, CC BY-SA 4.0. Every article is listed with its source URL in [data/docs/SOURCES.md](../data/docs/SOURCES.md), and `tools/fetch_corpus.py` pulls them from the MediaWiki API.
- **Eval set:** [data/eval.jsonl](../data/eval.jsonl), 42 questions. 32 are answerable and carry a `gold` answer span plus `relevant_ids`; 10 are unanswerable and carry `"answerable": false`.

## 3. Build the index

```bash
PYTHONPATH=src python src/ingest.py
```

Prints `Indexed 415 chunks` and writes `data/index/chunks.json` and `data/index/emb.npy` (415 x 1024, bge-m3, normalized vectors, batch size 16). Both files are git-ignored, so every clone rebuilds them. Arabic normalization happens here: diacritics and tatweel stripped, alef forms unified, ى to ي, ة to ه, Arabic-Indic digits mapped to ASCII, then 120-word chunks with 30 words of overlap.

## 4. Retrieval ablation

```bash
PYTHONPATH=src python src/evaluate_span.py data/eval.jsonl
```

Literal output from the run:

```
bm25           chunk-level Recall@5=0.844  MRR=0.712  (n=32)
dense          chunk-level Recall@5=0.875  MRR=0.875  (n=32)
hybrid         chunk-level Recall@5=0.875  MRR=0.812  (n=32)
hybrid_rerank  chunk-level Recall@5=0.875  MRR=0.875  (n=32)
abstention accuracy on unanswerable: 1.000 (n=10, threshold=0.35)
```

A chunk counts as relevant only if it contains the question's gold span after the same normalization the retriever uses. The README records the same four numbers from a CPU-only float32 run of about an hour; the notebook shows them coming back in the T4 session.

`src/evaluate.py` is the file-level version of the same ablation. It scores 1.000 Recall@5 and 1.000 MRR for all four configurations here, because 32 topically distinct documents put almost any lexical hit inside the right file, so it cannot separate the methods. That is why the chunk-level script is the one quoted.

## 5. Generation

```bash
PYTHONPATH=src python src/evaluate_generation.py
```

Retrieval runs first, then ALLaM-7B answers the same 42 questions: greedy decoding, `max_new_tokens=300`, the top 5 reranked passages in the prompt, the 0.35 abstention gate in front, answers required to cite passages as `[n]`. It prints one line per question and then a summary:

```
date: 2026-12-07
questions: 42
answerable: 32
unanswerable: 10
containment_rate: 0.625
mean_token_f1: 0.323
answered: 32
false_abstentions: 0
abstention_accuracy_unanswerable: 1.0
abstain_threshold: 0.35
top_k_rerank: 5
model: humain-ai/ALLaM-7B-Instruct-preview (4-bit NF4)
```

It also writes `data/results/generation_eval.json`, one row per question with the answer, the gold span, the reranker probability and the per-question latency. `data/results/` is git-ignored, so the committed per-question record is the notebook output; rerun the script to get the JSON back.

Retrieval hits are cached in `data/index/hits.json` so the generation pass does not re-embed. Delete that file to force a fresh retrieval pass.

## 6. Results as measured

Retrieval, chunk level, 32 answerable questions:

| Method | Recall@5 | MRR |
|---|---|---|
| BM25 | 0.844 | 0.712 |
| bge-m3 dense | 0.875 | 0.875 |
| Hybrid (RRF) | 0.875 | 0.812 |
| Hybrid + rerank | 0.875 | 0.875 |

Abstention accuracy on the 10 unanswerable questions: 1.000 at threshold 0.35.

Generation, same 42 questions, ALLaM-7B in 4-bit on a T4:

| Metric | Value |
|---|---|
| Gold-span containment, 32 answerable | 0.625 |
| Mean token F1, 32 answerable | 0.323 |
| Answered without abstaining | 32 / 32 |
| False abstentions | 0 |
| Abstention accuracy, 10 unanswerable | 1.000 |

## 7. What this run does not establish

- **One small corpus.** 32 documents, 415 chunks, a single subject area, Wikipedia extracts. Nothing here says how the pipeline behaves on a real document collection, another domain, or a much larger index. BM25 is in memory and dense search is brute-force numpy over 415 vectors; scaling is untested.
- **A small eval set, written by the person who built the corpus.** 32 answerable and 10 unanswerable questions. One question is worth 0.031 of Recall@5, so a gap of one question is noise, not a ranking.
- **A single run.** Greedy decoding, no sampling seeds, no repeats, so none of these numbers has an error bar.
- **The abstention threshold is in-sample.** 0.35 was chosen on this eval set and is reported on it. Ten unanswerable questions is a coarse measure either way, and a held-out set would be the honest test of the gate.
- **Reranking did not improve chunk-level ranking here.** Dense alone and hybrid plus rerank both score 0.875 / 0.875, and RRF without the reranker scored a lower MRR (0.812). What the reranker measurably bought in this run is the abstention signal, not a better top 5.
- **Generation quality is moderate.** 0.625 containment and 0.323 token F1. Containment is strict verbatim matching after normalization, so a correct paraphrase scores zero; token F1 penalizes padding. Neither measures whether an answer is right beyond the gold span.
- **Decoding was not ideal.** `transformers` warned on every step that the attention mask and pad token id were not set (pad equals eos for this model). Generation ran and the answers are as recorded, but the warning is real.
- **Hardware and versions matter.** Free T4, 4-bit NF4. A different GPU, dtype or library version can move these numbers. The CPU and T4 retrieval runs agreed exactly here; that is luck, not a guarantee.
- **One bug was fixed mid-run, and the numbers are post-fix.** `CrossEncoder(num_labels=1)` already returns sigmoid probabilities, and `retrieve.py` applied a second sigmoid, which squeezed every score into 0.5 to 0.73 and made the gate unable to fire. Before the fix, abstention accuracy was 0.000.

## 8. Ask one question, or serve the API

```bash
PYTHONPATH=src python src/ask.py "ما المستويان الأساسيان للتعلم في تعلم الآلة؟"
```

Prints the gate decision, the five reranked passages with their chunk ids and reranker scores, and the citations line. On a small CPU box set `RAG_BF16=1` to load bge-m3 and the reranker in bfloat16 at about half the RAM; the numbers above come from float32.

```bash
PYTHONPATH=src uvicorn app:app --app-dir src --port 8000
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question":"ما المستويان الأساسيان للتعلم في تعلم الآلة؟"}'
```

`POST /ask` returns `answer`, `abstained` and `sources`, each source carrying its chunk id and reranker score. The API loads ALLaM at startup, so it needs the GPU; `src/ask.py` is the retrieval-only path and runs on CPU.

## 9. Where the evidence lives

| Artifact | What it holds |
|---|---|
| [notebooks/arabic_hybrid_rag_full_eval.ipynb](../notebooks/arabic_hybrid_rag_full_eval.ipynb) | The executed session: GPU check, index build, retrieval ablation, the two failed generation attempts, the successful one, and every per-question line |
| [README.md](../README.md#results) | The same numbers, summarised, with screenshots of the CPU retrieval runs and the figure at the top |
| `data/results/generation_eval.json` | Per-question answers and scores, written by the script, git-ignored |
| [docs/SKILLS.md](SKILLS.md) | Component-by-component map of the pipeline, and what to be able to explain about each stage |
| [docs/colab-notebook.md](colab-notebook.md) | The self-contained demo notebook and its VRAM budget per stage |
