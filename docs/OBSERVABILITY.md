# Observability with Langfuse (optional)

One trace per question: which passages were retrieved, what the model was asked, what it answered, and how long each stage took. Tracing is optional and off by default, so a normal run is unchanged and stays offline.

## What the code does

| Where | What it does |
|---|---|
| `src/tracing.py` | Reads `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY`. With both set it hands out `langfuse.observe` decorators and the update helpers; with either one missing it returns each function untouched and never imports langfuse. |
| `src/retrieve.py` | `HybridRetriever.search` is one `retrieve` span: the question, the mode, and every returned passage with its chunk id, source document, reranker score and text. |
| `src/generate.py` | `Generator.answer` is one `generate` generation: the model id, the full chat prompt, the answer, the token usage, and the abstention decision with its threshold. |
| `src/ask.py` | Wraps the CLI run in an `ask` span carrying the question, and flushes before exit. |
| `src/app.py` | Nothing extra: the API calls the same two methods, so `POST /ask` is traced as well. |

## Enable it

```bash
pip install -r requirements-observability.txt
cp .env.example .env       # fill in LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY, never commit it
PYTHONPATH=src python src/ask.py "ما المستويان الأساسيان للتعلم في تعلم الآلة؟"
```

Keys come from your Langfuse project: Settings, then API Keys, then Create new API keys. `src/tracing.py` loads `.env` itself when `python-dotenv` is installed, so exporting the two variables also works.

## What appears in a trace

- **`retrieve`**, a span: the question and retrieval mode, then the five reranked passages with their chunk ids, source documents, reranker scores and full text, plus the corpus size and the top-k settings.
- **`generate`**, a generation: the exact prompt the model saw (system instruction, the five numbered passages, the question), the answer, the model id, input and output token counts, and whether the abstention gate opened or closed and at what score.
- **Latency** on both, so the slow stage is visible without instrumenting anything else. On CPU the retrieve span dominates; on a T4 the generate span does.
- A question the corpus cannot answer is traced too, with the gate closing and the refusal recorded as the output.

## The default run stays offline

`tracing.enabled()` is true only when both keys are set. With either one missing:

- nothing is imported from `langfuse`,
- every decorator returns the function itself, so `search` and `answer` run the same code as before,
- `update_span`, `update_generation` and `flush` return immediately.

The only cost is one `os.environ` lookup per decorated call. Nothing is buffered and no request is made, which keeps the README's promise that a default run does not send your documents anywhere.

If the keys are set but the `langfuse` package is missing, the import fails with a message telling you to run `pip install -r requirements-observability.txt`, rather than silently dropping your traces.

## Capture a trace on a free Colab T4

The `generate` span needs a machine that can load ALLaM-7B, so a free Colab T4 is the place to produce one. In a fresh Colab notebook:

```python
!git clone https://github.com/elsayedelmandoh/arabic-hybrid-rag
%cd arabic-hybrid-rag
!pip -q install -r requirements.txt -r requirements-observability.txt

import os
os.environ["LANGFUSE_PUBLIC_KEY"] = "pk-lf-..."
os.environ["LANGFUSE_SECRET_KEY"] = "sk-lf-..."

!PYTHONPATH=src python src/ingest.py

import sys
sys.path.insert(0, "src")
from retrieve import HybridRetriever
from generate import Generator
from tracing import flush

question = "ما المستويان الأساسيان للتعلم في تعلم الآلة؟"
retriever, generator = HybridRetriever(), Generator()
hits = retriever.search(question)
print(generator.answer(question, hits)["answer"])
flush()
```

Then open your Langfuse project, go to Tracing, and open the trace: `generate` sits under the root span with `retrieve` beside it. The list view shows one row per question with its total latency.
