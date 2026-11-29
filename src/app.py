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
