"""Chunking strategies, so the retrieval ablation can treat chunk size as a variable.

`ingest.py` hard-codes one chunking (120 words, 30 words of overlap, in `config.py`).
Every strategy here returns the same shape that the rest of the pipeline expects:

    [{"id": "05_معالجة_اللغات_الطبيعية.txt#3", "source": "...txt", "text": "..."}]

`fixed_120_30` reproduces `ingest.chunk()` byte for byte, so a sweep can be anchored to
the numbers the repo already publishes. Nothing here imports torch, so the strategies can
be inspected and unit-checked without loading a model.
"""
import glob
import os
import re

DOCS_DIR = "data/docs"

# A paragraph longer than this is hard-split instead of being kept whole, so one wall of
# text cannot become a single unusable chunk.
PARAGRAPH_MAX_WORDS = 200
PARAGRAPH_HARD_SPLIT = 400


def fixed_words(text, size, overlap):
    """`size` words per chunk, stepping `size - overlap`. Same loop as ingest.chunk()."""
    words = text.split()
    step = max(size - overlap, 1)
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words), 1), step)]


def paragraphs(text, max_words=PARAGRAPH_MAX_WORDS, hard_split=PARAGRAPH_HARD_SPLIT):
    """Greedy paragraph packing: add whole paragraphs until the next one would pass
    `max_words`, then start a new chunk. No overlap, no chunk ends mid-paragraph unless a
    single paragraph is longer than `hard_split`, which is cut at word boundaries."""
    paras = [" ".join(p.split()) for p in re.split(r"\n\s*\n", text)]
    paras = [p for p in paras if p]
    chunks, buf, n = [], [], 0
    for p in paras:
        words = p.split()
        if len(words) > hard_split:
            if buf:
                chunks.append(" ".join(buf))
                buf, n = [], 0
            chunks.extend(fixed_words(p, hard_split, 0))
            continue
        if buf and n + len(words) > max_words:
            chunks.append(" ".join(buf))
            buf, n = [], 0
        buf.append(p)
        n += len(words)
    if buf:
        chunks.append(" ".join(buf))
    return chunks


# name -> (callable, one-line description used in the report)
STRATEGIES = {
    "fixed_120_30": (lambda t: fixed_words(t, 120, 30), "fixed 120 words, 30 overlap (current default)"),
    "fixed_120_0": (lambda t: fixed_words(t, 120, 0), "fixed 120 words, no overlap"),
    "fixed_60_15": (lambda t: fixed_words(t, 60, 15), "fixed 60 words, 15 overlap"),
    "fixed_240_60": (lambda t: fixed_words(t, 240, 60), "fixed 240 words, 60 overlap"),
    "paragraph_200": (paragraphs, "whole paragraphs, packed up to 200 words, no overlap"),
}


def build_chunks(strategy, docs_dir=DOCS_DIR):
    """Chunk every document in `docs_dir` with `strategy`, in the order ingest.py uses."""
    if strategy not in STRATEGIES:
        raise KeyError(f"unknown strategy {strategy!r}; known: {', '.join(STRATEGIES)}")
    fn = STRATEGIES[strategy][0]
    chunks = []
    for path in sorted(glob.glob(f"{docs_dir}/*.txt")):
        if os.path.basename(path).lower().startswith("readme"):
            continue
        text = open(path, encoding="utf-8").read()
        for i, c in enumerate(fn(text)):
            if not c.strip():
                continue
            chunks.append({"id": f"{os.path.basename(path)}#{i}", "source": os.path.basename(path), "text": c})
    return chunks
