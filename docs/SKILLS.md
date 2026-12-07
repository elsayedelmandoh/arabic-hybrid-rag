# Skills map and CV checklist

Rule: add a skill to your CV only after you ran it yourself, have your own numbers, and can explain it without reading. "Syntax-checked" is not "run". Do not copy numbers from anywhere.

## Pipeline in one line
Arabic text -> normalize -> chunk -> BM25 + bge-m3 dense -> RRF fusion -> bge-reranker-v2-m3 -> abstain if score is low -> ALLaM-7B (4-bit) answers with [n] citations -> evaluate -> trace (Langfuse / LangSmith).

## 1. Arabic text normalization and chunking
- What: remove diacritics and tatweel, unify alef forms, ى -> ي, ة -> ه, so the same word matches in different spellings. Chunk by words (120 words, 30 overlap) so each piece fits the models and keeps context across borders.
- Code: `src/ingest.py` (`normalize`, `tokenize`, `chunk`), sizes in `src/config.py`.
- Run and understand:
  - [ ] Print `normalize()` on 5 real sentences and explain each change.
  - [ ] Change CHUNK_WORDS (60 / 120 / 250), re-ingest, compare Recall@5. Say why the result moved.
  - [ ] Explain why ة -> ه can hurt (it merges different words) and when you would not do it.

## 2. BM25 (lexical retrieval)
- What: keyword scoring by term frequency and rarity (rank-bm25, BM25Okapi). Good for exact names, numbers, rare terms. Weak on paraphrase and Arabic morphology (no stemming here).
- Code: `src/retrieve.py` (`bm25_rank`), tokens from `ingest.tokenize`.
- Run and understand:
  - [ ] Find 3 questions where BM25 finds the right chunk and dense misses it, and 3 the other way.
  - [ ] Explain the BM25 formula in plain words (tf saturation, idf, length normalization, k1, b).
  - [ ] Explain what an Arabic stemmer or light stemming would change (not implemented here).

## 3. bge-m3 dense embeddings
- What: multilingual embedding model (BAAI/bge-m3). Text -> vector; similar meaning -> close vectors. Here: normalized vectors, dot product = cosine similarity, brute-force search with numpy.
- Code: `src/ingest.py` (encode and save `emb.npy`), `src/retrieve.py` (`dense_rank`).
- Run and understand:
  - [ ] Check the index shape (chunks x 1024) and say why.
  - [ ] Explain why normalize_embeddings=True lets you use a dot product.
  - [ ] Explain why brute force is fine for ~thousands of chunks and when you would need FAISS or a vector DB (not used here).
  - Note: only the dense vector of bge-m3 is used. Its sparse and multi-vector modes are not used. Do not claim them.

## 4. Hybrid retrieval with RRF
- What: merge the BM25 and dense rankings with Reciprocal Rank Fusion, score = sum of 1/(60 + rank). No score scaling needed.
- Code: `src/retrieve.py` (`fuse`), RRF_K in config.
- Run and understand:
  - [ ] Show hybrid vs each single method in your results table.
  - [ ] Explain why RRF uses ranks and not raw scores (different scales).
  - [ ] Try RRF_K 10 / 60 / 100 and report the effect.

## 5. Cross-encoder reranker (bge-reranker-v2-m3)
- What: scores each (question, chunk) pair jointly. More accurate than vectors but slow, so it only reranks the top 20 candidates. Output goes through a sigmoid to get a 0..1 score.
- Code: `src/retrieve.py` (`search`, mode `hybrid_rerank`), TOP_K_* in config.
- Run and understand:
  - [ ] Explain bi-encoder vs cross-encoder and why you use both (speed vs accuracy).
  - [ ] Measure latency with and without the reranker.
  - [ ] Show one example where reranking fixed the order.

## 6. Abstention (refusing when evidence is weak)
- What: if the best reranked score < ABSTAIN_THRESHOLD (0.35), the system answers "I cannot answer from the sources" instead of guessing. Reduces hallucination.
- Code: `src/generate.py` (`answer`), threshold in config, measured in `src/evaluate.py`.
- Run and understand:
  - [ ] Write unanswerable questions in `data/eval.jsonl` (`"answerable": false`).
  - [ ] Tune the threshold on a validation split, not on the same questions you report. Report abstention accuracy and what it costs in missed answerable questions.

## 7. ALLaM-7B in 4-bit (generation)
- What: Arabic LLM (ALLaM-7B-Instruct-preview) loaded with bitsandbytes NF4 4-bit quantization so it fits a free Colab T4. Answers only from the given passages with [n] citations. Greedy decoding (do_sample=False).
- Code: `src/generate.py`, model name in config (check the model card for the current name and license).
- Run and understand:
  - [ ] Actually load it on a GPU and answer 10 questions.
  - [ ] Explain NF4 quantization: memory saved, small quality loss.
  - [ ] Check whether the citations [n] are correct; note failures honestly.
  - [ ] Explain the prompt: why "answer only from the passages".
  - Not covered by this repo: fine-tuning, LoRA, vLLM. Do not list them.

## 8. Retrieval evaluation (Recall@k, MRR, ablation)
- What: measure each stage on your own labeled questions. Recall@5 = fraction of questions with a relevant chunk in the top 5. MRR = average of 1/rank of the first relevant chunk. Ablation = bm25 vs dense vs hybrid vs hybrid+rerank.
- Code: `src/evaluate.py`, data in `data/eval.jsonl`.
- Run and understand:
  - [ ] Collect at least 30 documents and write about 40 questions (including some unanswerable). The repo has only 2 placeholder lines now.
  - [ ] Run `evaluate.py` and fill the README table with your real numbers.
  - [ ] Explain Recall@k vs MRR, and why a small eval set gives noisy numbers.
  - Not covered: answer-quality evaluation (faithfulness, LLM-as-judge). Evaluation here measures retrieval and abstention only.

## 9. API serving (FastAPI)
- What: `POST /ask` runs retrieval then generation.
- Code: `src/app.py`.
- Run and understand:
  - [ ] Start it with uvicorn and call it with curl.
  - [ ] Explain why models are loaded once at startup. Note: no auth, no streaming, no batching, no Docker. Do not claim "production deployed".

## 10. Observability: Langfuse and LangSmith (Phase 2)
- What: tracing (one trace per question with nested spans and latency), datasets, scored experiments.
- Code in the repo: `src/eval_langsmith.py` (LangSmith dataset + `retrieval_hit` evaluator), `src/tracing.py` (optional Langfuse tracing of retrieval and generation, off unless both keys are set), `requirements-observability.txt`, `.env.example`, and the walkthrough in `docs/OBSERVABILITY.md`. Langfuse datasets and scores, and LangSmith tracing with `@traceable` (Step 3), are still instructions only in `docs/arabic-rag-and-observability-projects.md`.
- Run and understand:
  - [ ] Create free accounts, put keys in `.env` (never commit it).
  - [ ] Add Langfuse tracing to the pipeline yourself, ask 10 questions, find the slowest span in the UI.
  - [ ] Run `eval_langsmith.py`, open the experiment, compare two settings (for example two thresholds).
  - [ ] Keep one screenshot of a trace from each tool for the README.
  - SDK versions change; expect to fix calls using the current docs.

## CV wording (only after the boxes above are ticked)
- "Built an Arabic RAG pipeline: BM25 + bge-m3 hybrid retrieval (RRF), bge-reranker-v2-m3, ALLaM-7B 4-bit with citations and abstention, evaluated with Recall@5 / MRR ablation on N self-labeled questions."
- "Instrumented it with Langfuse and LangSmith (tracing, datasets, experiment comparison)." Only after Section 10 is done.
- Put your real numbers in. Be ready to explain every line in an interview.
