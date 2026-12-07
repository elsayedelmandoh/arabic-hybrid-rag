"""ALLaM-7B in 4-bit (bitsandbytes NF4) with an abstention gate."""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from config import *
from tracing import observe, update_generation

ABSTAIN_MSG = "لا أستطيع الإجابة من المصادر المتاحة."

class Generator:
    def __init__(self):
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.float16)
        self.tok = AutoTokenizer.from_pretrained(LLM_MODEL)
        self.model = AutoModelForCausalLM.from_pretrained(
            LLM_MODEL, quantization_config=q, device_map="auto", torch_dtype=torch.float16)

    @observe(name="generate", as_type="generation")
    def answer(self, question, hits):
        best = hits[0][1] if hits and hits[0][1] is not None else 0.0
        # abstain when the best reranked passage is not relevant enough
        if not hits or hits[0][1] is None or hits[0][1] < ABSTAIN_THRESHOLD:
            update_generation(
                model=LLM_MODEL,
                input={"question": question, "passages": len(hits), "best_reranker_score": best},
                output=ABSTAIN_MSG,
                metadata={"abstained": True, "abstain_threshold": ABSTAIN_THRESHOLD},
            )
            return {"answer": ABSTAIN_MSG, "abstained": True, "sources": []}
        ctx = "\n\n".join(f"[{i+1}] {c['text']}" for i, (c, _) in enumerate(hits))
        messages = [
            {"role": "system", "content": "أجب فقط من المقاطع المرفقة وأشر للمصدر بين أقواس مثل [1]. إذا لم تجد الإجابة قل إنك لا تعرف."},
            {"role": "user", "content": f"المقاطع:\n{ctx}\n\nالسؤال: {question}"},
        ]
        ids = self.tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(self.model.device)
        out = self.model.generate(ids, max_new_tokens=300, do_sample=False)
        text = self.tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
        update_generation(
            model=LLM_MODEL,
            input=messages,
            output=text.strip(),
            usage_details={
                "input": int(ids.shape[1]),
                "output": int(out.shape[1] - ids.shape[1]),
            },
            metadata={
                "abstained": False,
                "best_reranker_score": best,
                "abstain_threshold": ABSTAIN_THRESHOLD,
                "max_new_tokens": 300,
                "do_sample": False,
            },
        )
        return {"answer": text.strip(), "abstained": False,
                "sources": [{"id": c["id"], "score": s} for c, s in hits]}
