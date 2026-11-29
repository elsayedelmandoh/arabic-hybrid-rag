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
