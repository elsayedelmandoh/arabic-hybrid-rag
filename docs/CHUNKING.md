# Chunking sweep: does the 120/30 chunking actually matter?

`config.py` fixes the chunking at 120 words with 30 words of overlap, and everything in the
repo is measured on it. Nothing in the repo tested that choice. This sweep does: same corpus,
same 42 questions, same metric, same fusion constants, four retriever modes, five chunkings.

The point is not to find a better chunking. It is to know how much of the pipeline's quality
is actually a property of the retriever and how much is a property of an arbitrary constant
someone typed into `config.py`.

## What was held fixed

Everything except the chunk boundaries: `data/eval.jsonl` (32 answerable questions with a gold
answer span, 10 unanswerable), bge-m3 for dense vectors, BM25 over the same Arabic
normalization, RRF with k=60 over the top 20 of each retriever, top 5 kept, the 0.35 abstention
threshold, and the chunk-level relevance rule from `evaluate_span.py`: a retrieved chunk counts
only if it contains the question's gold span after normalization.

## The five chunkings

| Name | What it does |
|---|---|
| `fixed_120_30` | 120 words, 30 overlap. The current default; reproduces `ingest.chunk()` exactly. |
| `fixed_120_0` | 120 words, no overlap. Isolates what the overlap buys. |
| `fixed_60_15` | 60 words, 15 overlap. Small chunks, same 25% overlap. |
| `fixed_240_60` | 240 words, 60 overlap. Large chunks, same 25% overlap. |
| `paragraph_200` | Whole paragraphs packed up to 200 words, no overlap. Cuts on structure instead of word count. |

Chunk counts: 415 / 317 / 817 / 217 / 214. Mean chunk length: 114 / 114 / 59 / 216 / 169 words.

## Metrics

- **Recall@5** and **MRR** over the top 5, the same definitions `evaluate_span.py` uses.
- **Recall at a fixed 600-word budget**: the number of chunks that fits roughly 600 words of
  context, which is 5 chunks at the baseline and 10 for 60-word chunks. Recall@5 quietly
  rewards big chunks, because five 240-word chunks put four times as much text in front of the
  reader as five 60-word chunks. This metric takes that advantage away.
- **Abstention accuracy** on the 10 unanswerable questions, for the reranked pipeline.
- **Paired bootstrap** (10,000 resamples over questions, seed 20260909) for every difference
  against the 120/30 baseline, because with 32 questions a single question is worth 0.031 of
  recall and a bare difference of that size means nothing.

## Results

Measured 2026-12-09. Machine: one CPU core, 2 GB of RAM, so bge-m3 and the reranker ran as int8
ONNX exports through onnxruntime rather than float32 in sentence-transformers. That substitution
is not free, so it was checked first: on the baseline chunking the int8 run reproduces the
published float32 run on all four modes exactly (BM25 0.844 / 0.712, dense 0.875 / 0.875, hybrid
0.875 / 0.812, hybrid + rerank 0.875 / 0.875). Nothing below is compared across backends.

| Chunking | Mode | Chunks | Mean words | Recall@5 | MRR | Recall@600-word budget | Δ Recall@5 vs 120/30 [95% CI] |
|---|---|---:|---:|---:|---:|---:|---|
| fixed_120_30 | bm25 | 415 | 114 | 0.844 | 0.712 | 0.844 (k=5) | baseline |
| fixed_120_30 | dense | 415 | 114 | 0.875 | 0.875 | 0.875 (k=5) | baseline |
| fixed_120_30 | hybrid | 415 | 114 | 0.875 | 0.812 | 0.875 (k=5) | baseline |
| fixed_120_30 | hybrid_rerank | 415 | 114 | 0.875 | 0.875 | 0.875 (k=5) | baseline |
| fixed_120_0 | bm25 | 317 | 114 | 0.875 | 0.734 | 0.875 (k=5) | +0.031 [+0.000, +0.094] |
| fixed_120_0 | dense | 317 | 114 | 0.875 | 0.875 | 0.875 (k=5) | +0.000 [+0.000, +0.000] |
| fixed_120_0 | hybrid | 317 | 114 | 0.875 | 0.797 | 0.875 (k=5) | +0.000 [+0.000, +0.000] |
| fixed_120_0 | hybrid_rerank | 317 | 114 | 0.875 | 0.875 | 0.875 (k=5) | +0.000 [+0.000, +0.000] |
| fixed_60_15 | bm25 | 817 | 59 | 0.719 | 0.659 | 0.875 (k=10) | -0.125 [-0.250, -0.031] |
| fixed_60_15 | dense | 817 | 59 | 0.875 | 0.807 | 0.875 (k=10) | +0.000 [+0.000, +0.000] |
| fixed_60_15 | hybrid | 817 | 59 | 0.875 | 0.766 | 0.875 (k=10) | +0.000 [+0.000, +0.000] |
| fixed_60_15 | hybrid_rerank | 817 | 59 | 0.875 | 0.875 | 0.875 (k=10) | +0.000 [+0.000, +0.000] |
| fixed_240_60 | bm25 | 217 | 216 | 0.875 | 0.839 | 0.875 (k=3) | +0.031 [+0.000, +0.094] |
| fixed_240_60 | dense | 217 | 216 | 0.875 | 0.844 | 0.875 (k=3) | +0.000 [+0.000, +0.000] |
| fixed_240_60 | hybrid | 217 | 216 | 0.875 | 0.875 | 0.875 (k=3) | +0.000 [+0.000, +0.000] |
| fixed_240_60 | hybrid_rerank | 217 | 216 | 0.875 | 0.875 | 0.875 (k=3) | +0.000 [+0.000, +0.000] |
| paragraph_200 | bm25 | 214 | 169 | 0.875 | 0.756 | 0.844 (k=4) | +0.031 [+0.000, +0.094] |
| paragraph_200 | dense | 214 | 169 | 0.875 | 0.859 | 0.875 (k=4) | +0.000 [+0.000, +0.000] |
| paragraph_200 | hybrid | 214 | 169 | 0.875 | 0.812 | 0.875 (k=4) | +0.000 [+0.000, +0.000] |
| paragraph_200 | hybrid_rerank | 214 | 169 | 0.875 | 0.875 | 0.875 (k=4) | +0.000 [+0.000, +0.000] |

The same numbers with the full bootstrap columns are in
[evals/chunking_sweep.csv](evals/chunking_sweep.csv), and
[evals/chunking_sweep.md](evals/chunking_sweep.md) holds the generated table.

## What the numbers say

**Coverage is not what chunking moves.** Dense retrieval scores 0.875 Recall@5 under all five
chunkings, and the hybrid does too. On this corpus the right passage is in the top 5 whatever the
chunk size, so a chunking experiment that only reported Recall@5 would conclude "chunking does not
matter". That conclusion would be an artifact of the metric and the corpus.

**Ranking is.** The same configurations differ by up to 0.109 MRR: hybrid at 240/60 scores 0.875,
hybrid at 60/15 scores 0.766. Chunking decides where the right passage lands in the top 5, not
whether it lands there.

**Once the cross-encoder is on top, chunking stops mattering at all.** `hybrid_rerank` scores
0.875 Recall@5 and 0.875 MRR under every one of the five chunkings, including the 60-word one that
cost BM25 twelve points of recall. The reranker reads query and passage together and repairs the
ordering the chunk boundaries broke. So the honest summary is narrower than "chunking matters": it
matters to the retriever you use, and it stops mattering to the pipeline once reranking is in front.

**The abstention gate is not an artifact of chunk size.** Accuracy on the 10 unanswerable questions
is 1.000 under all five chunkings. The reranker's best-passage probability separates answerable from
unanswerable regardless of how the corpus was cut, which is the property the 0.35 threshold depends on.

**Small chunks break lexical retrieval, and the interval says so.** BM25 at 60/15 drops 0.125 of
Recall@5, CI [-0.250, -0.031], the only interval in the table that excludes zero in the negative
direction. The mechanism is plain: a 59-word chunk is often too short to contain the whole gold
answer span, so BM25 can rank the right passage first and still be scored as a miss.

**The fixed-budget metric changes the story for small chunks.** At five slots, 60/15 looks far
worse than the baseline. Given ten slots, so the same 600 words of context, it recovers to 0.875.
Small chunks were being penalised for the budget, not for the retrieval. This is the one place
where the headline number and the fair number disagree, and it is worth stating in both directions.

**Overlap does not pay for itself here.** 120/0 versus 120/30 moves BM25 Recall@5 by +0.031, which
is one question, and its CI starts at zero. Dense is identical, and hybrid MRR is slightly worse
without overlap (0.797 against 0.812). On this corpus the 30 words of overlap buy nothing
measurable; they cost 98 extra chunks (415 against 317), a third more index and a third more
embedding time.

**Bigger chunks help the lexical retriever most.** BM25 MRR rises from 0.712 at the default to
0.839 at 240/60, because a larger window is more likely to contain the answer span. The dense and
hybrid modes barely move.

## What this does not establish

- **32 questions, one corpus.** One question is 0.031 of recall. The bootstrap intervals are
  honest about that: most differences in the table are compatible with zero, and only the 60/15
  BM25 drop is not. A larger eval set is the fix, and it is the next thing worth doing.
- **A single run, no seeds.** Retrieval is deterministic here, so there is no run-to-run noise to
  report, but the bootstrap covers only question sampling, not corpus sampling.
- **The reranker was run at a fixed depth.** It scored the top 20 fused candidates for every
  chunking, so a 60-word chunking competes for the same 20 slots as a 240-word one. That is the
  comparison the repo's own pipeline makes, but it does mean the rerank result is about this depth,
  not about reranking in general.
- **The abstention threshold is in-sample.** 0.35 was tuned on this eval set at the default
  chunking. It happens to score 1.000 under every chunking, but that is ten unanswerable questions
  and a threshold that was never held out, so it is evidence that the gate is robust to chunk size,
  not that 0.35 is the right number.
- **`paragraph_200` hard-splits any paragraph over 400 words.** That happens rarely in this
  corpus and is documented here so the strategy is not mistaken for pure structure-aware chunking.

## Reproduce

```bash
PYTHONPATH=src python src/eval_chunking.py prepare
PYTHONPATH=src python src/eval_chunking.py embed --max-seconds 90   # rerun until every strategy is full
PYTHONPATH=src python src/eval_chunking.py eval  --max-seconds 90   # rerun until the rerank pass is done
PYTHONPATH=src python src/eval_chunking.py report
```

Every stage resumes: `embed` and `eval` stop when their time budget runs out, keep what they
finished under `data/results/chunking/`, and continue on the next call. With a GPU, drop
`--max-seconds` and the whole sweep runs in one pass; add `--backend onnx --embed-model-dir` and
`--rerank-model-dir` to use the int8 exports the committed numbers came from.
