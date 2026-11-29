# Two learning projects: Arabic hybrid RAG, then LLM observability
Project 1 builds Arabic RAG with BM25, bge-m3, a reranker and ALLaM-7B 4-bit. Project 2 adds Langfuse and LangSmith tracing and evaluation to it.
Caveat: the Project 1 code is syntax-checked only, not run with the models. Expect to fix small things. Add skills to your CV only after you run it and have your own results.

# Project 1: Arabic hybrid RAG

Create each file below at the shown path.

### `README.md`

````
# Arabic Hybrid RAG (BM25 + bge-m3 + reranker + ALLaM-7B 4-bit)

Arabic question answering over your own documents.

Pipeline: normalize Arabic -> chunk -> BM25 and bge-m3 dense retrieval -> RRF fusion -> bge-reranker-v2-m3 -> abstain if the top score is below a threshold -> ALLaM-7B (4-bit NF4) answers with [n] citations.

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

## Results
Fill in after you run it (do not copy numbers from anywhere else):

| Method | Recall@5 | MRR |
|---|---|---|
| BM25 | | |
| bge-m3 dense | | |
| Hybrid (RRF) | | |
| Hybrid + rerank | | |

Abstention accuracy: 
````

### `requirements.txt`

```
sentence-transformers>=3.0
rank-bm25
transformers>=4.44
accelerate
bitsandbytes
torch
fastapi
uvicorn
numpy
pyarrow
```

### `.gitignore`

```
data/index/
__pycache__/
```

### `src/config.py`

```python
EMBED_MODEL = "BAAI/bge-m3"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
LLM_MODEL = "ALLaM-AI/ALLaM-7B-Instruct-preview"  # check the model card for the current name/license
DOCS_DIR = "data/docs"
INDEX_DIR = "data/index"
CHUNK_WORDS = 120
CHUNK_OVERLAP = 30
TOP_K_RETRIEVE = 20   # per retriever, before fusion
TOP_K_RERANK = 5      # kept after reranking
RRF_K = 60
ABSTAIN_THRESHOLD = 0.35  # tune on your validation set (reranker score after sigmoid)
```

### `src/ingest.py`

```python
"""Chunk .txt docs, build BM25 tokens and bge-m3 embeddings, save index."""
import json, os, re, glob
import numpy as np
from sentence_transformers import SentenceTransformer
from config import *

AR_DIACRITICS = re.compile(r"[\u064B-\u0652\u0640]")

def normalize(t):
    t = AR_DIACRITICS.sub("", t)
    t = re.sub("[إأآا]", "ا", t)
    t = t.replace("ى", "ي").replace("ة", "ه")
    return t

def tokenize(t):
    return re.findall(r"\w+", normalize(t).lower())

def chunk(text):
    words = text.split()
    step = CHUNK_WORDS - CHUNK_OVERLAP
    return [" ".join(words[i:i + CHUNK_WORDS]) for i in range(0, max(len(words), 1), step)]

def main():
    chunks = []
    for path in sorted(glob.glob(f"{DOCS_DIR}/*.txt")):
        text = open(path, encoding="utf-8").read()
        for i, c in enumerate(chunk(text)):
            chunks.append({"id": f"{os.path.basename(path)}#{i}", "source": os.path.basename(path), "text": c})
    os.makedirs(INDEX_DIR, exist_ok=True)
    model = SentenceTransformer(EMBED_MODEL)
    emb = model.encode([c["text"] for c in chunks], normalize_embeddings=True, batch_size=16, show_progress_bar=True)
    np.save(f"{INDEX_DIR}/emb.npy", emb)
    json.dump(chunks, open(f"{INDEX_DIR}/chunks.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"Indexed {len(chunks)} chunks")

if __name__ == "__main__":
    main()
```

### `src/retrieve.py`

```python
"""Hybrid retrieval: BM25 + bge-m3 dense, fused with RRF, then cross-encoder rerank."""
import json
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from config import *
from ingest import tokenize

class HybridRetriever:
    def __init__(self):
        self.chunks = json.load(open(f"{INDEX_DIR}/chunks.json", encoding="utf-8"))
        self.emb = np.load(f"{INDEX_DIR}/emb.npy")
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.reranker = CrossEncoder(RERANK_MODEL)

    def bm25_rank(self, q, k):
        s = self.bm25.get_scores(tokenize(q))
        return list(np.argsort(-s)[:k])

    def dense_rank(self, q, k):
        qe = self.embedder.encode([q], normalize_embeddings=True)[0]
        return list(np.argsort(-(self.emb @ qe))[:k])

    def fuse(self, *rankings):
        scores = {}
        for r in rankings:
            for pos, idx in enumerate(r):
                scores[idx] = scores.get(idx, 0) + 1 / (RRF_K + pos + 1)
        return [i for i, _ in sorted(scores.items(), key=lambda x: -x[1])]

    def search(self, q, mode="hybrid_rerank"):
        """mode: bm25 | dense | hybrid | hybrid_rerank (used for ablation in evaluate.py)"""
        if mode == "bm25":
            ids = self.bm25_rank(q, TOP_K_RERANK)
            return [(self.chunks[i], None) for i in ids]
        if mode == "dense":
            ids = self.dense_rank(q, TOP_K_RERANK)
            return [(self.chunks[i], None) for i in ids]
        fused = self.fuse(self.bm25_rank(q, TOP_K_RETRIEVE), self.dense_rank(q, TOP_K_RETRIEVE))
        if mode == "hybrid":
            return [(self.chunks[i], None) for i in fused[:TOP_K_RERANK]]
        cand = fused[:TOP_K_RETRIEVE]
        raw = self.reranker.predict([(q, self.chunks[i]["text"]) for i in cand])
        probs = 1 / (1 + np.exp(-np.array(raw)))
        order = np.argsort(-probs)[:TOP_K_RERANK]
        return [(self.chunks[cand[o]], float(probs[o])) for o in order]
```

### `src/generate.py`

```python
"""ALLaM-7B in 4-bit (bitsandbytes NF4) with an abstention gate."""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from config import *

ABSTAIN_MSG = "لا أستطيع الإجابة من المصادر المتاحة."

class Generator:
    def __init__(self):
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.float16)
        self.tok = AutoTokenizer.from_pretrained(LLM_MODEL)
        self.model = AutoModelForCausalLM.from_pretrained(LLM_MODEL, quantization_config=q, device_map="auto")

    def answer(self, question, hits):
        # abstain when the best reranked passage is not relevant enough
        if not hits or hits[0][1] is None or hits[0][1] < ABSTAIN_THRESHOLD:
            return {"answer": ABSTAIN_MSG, "abstained": True, "sources": []}
        ctx = "\n\n".join(f"[{i+1}] {c['text']}" for i, (c, _) in enumerate(hits))
        messages = [
            {"role": "system", "content": "أجب فقط من المقاطع المرفقة وأشر للمصدر بين أقواس مثل [1]. إذا لم تجد الإجابة قل إنك لا تعرف."},
            {"role": "user", "content": f"المقاطع:\n{ctx}\n\nالسؤال: {question}"},
        ]
        ids = self.tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(self.model.device)
        out = self.model.generate(ids, max_new_tokens=300, do_sample=False)
        text = self.tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
        return {"answer": text.strip(), "abstained": False,
                "sources": [{"id": c["id"], "score": s} for c, s in hits]}
```

### `src/app.py`

```python
from fastapi import FastAPI
from pydantic import BaseModel
from retrieve import HybridRetriever
from generate import Generator

app = FastAPI(title="Arabic Hybrid RAG")
retriever, generator = HybridRetriever(), Generator()

class Q(BaseModel):
    question: str

@app.post("/ask")
def ask(q: Q):
    return generator.answer(q.question, retriever.search(q.question))
# run: uvicorn app:app --app-dir src --port 8000
```

### `src/evaluate.py`

```python
"""Ablation: Recall@k and MRR for bm25 / dense / hybrid / hybrid_rerank.
Eval file: data/eval.jsonl, one JSON per line: {"question": "...", "relevant_ids": ["file.txt#0"]}
Also reports abstention accuracy for lines with "answerable": false (relevant_ids = []).
"""
import json, sys
from retrieve import HybridRetriever
from config import ABSTAIN_THRESHOLD

def main(path="data/eval.jsonl", k=5):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    r = HybridRetriever()
    ans = [x for x in rows if x.get("answerable", True)]
    for mode in ["bm25", "dense", "hybrid", "hybrid_rerank"]:
        hit = rr = 0
        for x in ans:
            ids = [c["id"] for c, _ in r.search(x["question"], mode)][:k]
            rel = [i for i, d in enumerate(ids) if d in x["relevant_ids"]]
            hit += bool(rel)
            rr += 1 / (rel[0] + 1) if rel else 0
        print(f"{mode:14s} Recall@{k}={hit/len(ans):.3f}  MRR={rr/len(ans):.3f}  (n={len(ans)})")
    un = [x for x in rows if not x.get("answerable", True)]
    if un:
        ok = sum(1 for x in un if (lambda h: not h or h[0][1] < ABSTAIN_THRESHOLD)(r.search(x["question"])))
        print(f"abstention accuracy on unanswerable: {ok/len(un):.3f} (n={len(un)})")

if __name__ == "__main__":
    main(*sys.argv[1:2])
```

### `data/eval.jsonl`

```
{"question": "مثال: ما هي مدة الإرجاع؟", "relevant_ids": ["policy.txt#0"]}
{"question": "مثال سؤال خارج المصادر", "relevant_ids": [], "answerable": false}
```

### `data/docs/README.txt`

```
ضع هنا ملفات .txt عربية (سياسات، أسئلة شائعة، مقالات). يفضل 30 ملفا على الأقل. ثم اكتب 40 سؤالا في data/eval.jsonl.
```

---

# Project 2: Add LLM observability (Langfuse + LangSmith) to Project 1

Goal: learn tracing, evaluation datasets, scoring and monitoring by instrumenting the RAG pipeline from Project 1. Do Project 1 first (it must run). Free tiers only. Check each site's pricing page for current free limits.

Rule for your CV and GitHub: add these skills only after you run each step and see the traces in the dashboards. Write only what you actually did.

## Concepts (read first, 15 min)
- Trace: one full request (question in, answer out). Span: one step inside it (BM25, dense, rerank, generate).
- Dataset: a fixed list of questions with expected answers or relevant doc ids.
- Experiment/eval run: run the pipeline over the dataset and attach scores, so you can compare versions.
- Score: a number or label attached to a trace (e.g. retrieval hit, abstained, latency, user thumbs).

## Step 0: accounts (free)
1. Langfuse: sign up at langfuse.com (cloud, free Hobby plan), create a project, copy the public key, secret key and host URL.
2. LangSmith: sign up at smith.langchain.com (free Developer plan), create an API key.
3. Put keys in a `.env` file. Never commit it. Add `.env` to `.gitignore`.

```
# .env
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_...
LANGSMITH_PROJECT=arabic-hybrid-rag
```
Add to requirements: `langfuse`, `langsmith`, `python-dotenv`. Load with `from dotenv import load_dotenv; load_dotenv()` at the top of `src/app.py` and `src/evaluate.py`.

(The SDKs change between versions. If a call below fails, check the current docs at langfuse.com/docs and docs.smith.langchain.com and adjust. That debugging is part of the learning.)

## Step 1: Langfuse tracing
Create `src/tracing.py`:
```python
from langfuse import observe, get_client
```
Decorate each pipeline step so it shows up as a span in one trace. In `retrieve.py`:
```python
from langfuse import observe

class HybridRetriever:
    @observe(name="bm25")
    def bm25_rank(self, q, k): ...
    @observe(name="dense")
    def dense_rank(self, q, k): ...
    @observe(name="search")
    def search(self, q, mode="hybrid_rerank"): ...
```
In `generate.py` decorate `answer` with `@observe(name="generate")`. In `app.py`:
```python
from langfuse import observe, get_client

@app.post("/ask")
@observe(name="ask")
def ask(q: Q):
    res = generator.answer(q.question, retriever.search(q.question))
    get_client().update_current_trace(input=q.question, output=res["answer"],
                                      metadata={"abstained": res["abstained"]})
    return res
```
Run the API, ask 10 questions, open the Langfuse Traces page. Check: you see one trace per question with nested spans and latencies. Write down which step is slowest.

## Step 2: Langfuse scores and dataset
1. Turn `data/eval.jsonl` into a Langfuse dataset:
```python
from langfuse import get_client
import json
lf = get_client()
lf.create_dataset(name="arabic-rag-eval")
for line in open("data/eval.jsonl", encoding="utf-8"):
    x = json.loads(line)
    lf.create_dataset_item(dataset_name="arabic-rag-eval", input=x["question"],
                           expected_output={"relevant_ids": x["relevant_ids"],
                                            "answerable": x.get("answerable", True)})
```
2. Run the pipeline over the dataset and score each run: `retrieval_hit` (1 if a relevant id is in the top 5), `abstained_correctly` (1 if answerable=false and the pipeline abstained). Use the dataset experiment/run feature in the Langfuse docs ("Datasets" and "Experiments") and attach scores with `score_current_trace(name=..., value=...)` or the documented equivalent.
3. Compare two runs in the UI: change `ABSTAIN_THRESHOLD` (0.2 vs 0.5) and see how the scores move.

## Step 3: LangSmith tracing
Same pipeline, second tool. Add `@traceable` from LangSmith to the same functions (keep Langfuse too, or toggle one at a time):
```python
from langsmith import traceable

@traceable(name="rerank_search", run_type="retriever")
def search(...): ...

@traceable(name="generate", run_type="llm")
def answer(...): ...
```
With `LANGSMITH_TRACING=true` the traces appear in the LangSmith project `arabic-hybrid-rag`. Compare how the same request looks in both tools.

## Step 4: LangSmith evaluation
Create `src/eval_langsmith.py` (a ready copy is also in src/):
```python
from dotenv import load_dotenv; load_dotenv()
import json
from langsmith import Client
from langsmith.evaluation import evaluate
from retrieve import HybridRetriever

client = Client()
name = "arabic-rag-eval"
if not client.has_dataset(dataset_name=name):
    ds = client.create_dataset(name)
    rows = [json.loads(l) for l in open("data/eval.jsonl", encoding="utf-8") if l.strip()]
    client.create_examples(
        inputs=[{"question": r["question"]} for r in rows],
        outputs=[{"relevant_ids": r["relevant_ids"]} for r in rows],
        dataset_id=ds.id)

r = HybridRetriever()

def target(inputs):
    hits = r.search(inputs["question"])
    return {"ids": [c["id"] for c, _ in hits]}

def retrieval_hit(run, example):
    rel = example.outputs["relevant_ids"]
    if not rel:
        return {"key": "retrieval_hit", "score": None}
    return {"key": "retrieval_hit", "score": int(any(i in rel for i in run.outputs["ids"]))}

evaluate(target, data=name, evaluators=[retrieval_hit], experiment_prefix="hybrid-rerank")
```
Run it for each mode (bm25, dense, hybrid, hybrid_rerank) by changing the mode in `target`, with a different `experiment_prefix` each time. Open the Experiments tab and compare them side by side. This is the same ablation as `evaluate.py`, now tracked.

## Step 5: Monitoring (small)
- In Langfuse, open the Dashboard: latency per span, traces per day.
- Add a tag or metadata for `abstained`, then filter traces where it is true and read why.
- Pick 5 bad traces, write a one-line cause each (retrieval miss, wrong rerank, hallucinated answer).

## Step 6: Write-up for GitHub (after you finish)
Add a short "Observability" section to the README: what you traced, one screenshot of a trace from each tool, the experiment comparison table with your real numbers, and 3 lessons. Then, and only then, add to the CV: "Instrumented a RAG pipeline with Langfuse and LangSmith (tracing, datasets, experiment comparison)".

## Done checklist
- [ ] Project 1 runs, results table filled with your numbers
- [ ] Traces visible in Langfuse with nested spans
- [ ] Dataset + scored runs in Langfuse, two thresholds compared
- [ ] Traces visible in LangSmith
- [ ] LangSmith experiments for the 4 modes compared
- [ ] README section + screenshots
