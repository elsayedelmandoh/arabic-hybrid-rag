from fastapi import FastAPI
from pydantic import BaseModel
from retrieve import HybridRetriever
from generate import Generator
from tracing import observe

app = FastAPI(title="Arabic Hybrid RAG")
retriever, generator = HybridRetriever(), Generator()

class Q(BaseModel):
    question: str

# one span around the whole request, so retrieve and generate nest inside a single trace
@app.post("/ask")
@observe(name="ask")
def ask(q: Q):
    return generator.answer(q.question, retriever.search(q.question))
# run: uvicorn app:app --app-dir src --port 8000
