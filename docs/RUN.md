# ابدأ Arabic RAG — خطوة بخطوة

المشروع: `elsayedelmandoh/arabic-hybrid-rag`. الكود موجود وجاهز، بس محتاج 4 تعديلات صغيرة + الداتا والأسئلة.

## قبل ما تبدأ

- **محتاج GPU.** اللابتوب مش هيعرف يشغّل ALLaM-7B. استخدم Colab المجاني (T4، 16 جيجا) — كفاية للـ4-bit.
- **مفيش أي مفتاح مدفوع.** ALLaM-7B-Instruct-preview ترخيصه Apache-2.0 ومش gated (مش محتاج توافق ولا HF token). bge-m3 وbge-reranker-v2-m3 مفتوحين. Langfuse وLangSmith ليهم free tier (Phase 2، بعدين).
- الريبو بقى public، فتقدر تعمل clone جوه Colab من غير token: `!git clone https://github.com/elsayedelmandoh/arabic-hybrid-rag.git`. أو نزّل ZIP من صفحة الريبو وارفعه.

## 0) حضّر Colab والكود (10 دقايق)

1. افتح `github.com/elsayedelmandoh/arabic-hybrid-rag` → Code → Download ZIP.
2. Colab جديد → Runtime → Change runtime type → **T4 GPU** → Save. (لو الجلسة مجابتش T4، استنى الكوتة تفتح وجرّب تاني.)
3. خلية 1:

```python
!nvidia-smi -L
from google.colab import files
files.upload()            # اختار arabic-hybrid-rag-main.zip
!unzip -q -o arabic-hybrid-rag-main.zip
%cd arabic-hybrid-rag-main
!ls
```

4. خلية 2 — كاش الموديلات على Drive، عشان الـ9 جيجا ميتحملوش كل جلسة:

```python
from google.colab import drive
drive.mount('/content/drive')
import os
os.environ['HF_HOME'] = '/content/drive/MyDrive/hf'
```

5. خلية 3:

```python
!pip -q install -r requirements.txt
```

## 1) عدّل 4 حاجات في الكود (10 دقايق)

افتح الملف من شجرة الملفات على الشمال، عدّل، و Ctrl+S.

**(أ) `src/config.py`** — اسم موديل ALLaM الصح (المنظمة اتنقلت من `ALLaM-AI` لـ `humain-ai`):

```python
# قبل
LLM_MODEL = "ALLaM-AI/ALLaM-7B-Instruct-preview"  # check the model card for the current name/license
# بعد
LLM_MODEL = "humain-ai/ALLaM-7B-Instruct-preview"
```

**(ب) `src/ingest.py`** — 3 تعديلات: استبعاد README من الفهرسة، وتحويل الأرقام العربية.

```python
# بعد السطر AR_DIACRITICS = ... ضيف:
AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

# جوه def normalize(t): بعد أول سطر، ضيف:
    t = t.translate(AR_DIGITS)

# جوه main()، جوه for path in ... ضيف أول سطرين:
    for path in sorted(glob.glob(f"{DOCS_DIR}/*.txt")):
        if os.path.basename(path).lower().startswith("readme"):
            continue
        text = open(path, encoding="utf-8").read()
```

سبب التعديل: `data/docs/README.txt` بيتفهرس كمستند وبيطلع في النتايج (جرّبتها وحصلت فعلًا)، و"١٤" كانت مش بتتطابق مع "14".

**(ج) `src/generate.py`** — T4 مش بيحب bfloat16، و`config.json` بتاع ALLaM معرّف bfloat16:

```python
# قبل
self.model = AutoModelForCausalLM.from_pretrained(LLM_MODEL, quantization_config=q, device_map="auto")
# بعد
self.model = AutoModelForCausalLM.from_pretrained(
    LLM_MODEL, quantization_config=q, device_map="auto", torch_dtype=torch.float16)
```

**(د) `src/evaluate.py`** — خليها تقبل اسم الملف بدل `file.txt#0`، عشان لو غيّرت `CHUNK_WORDS` الأرقام متبقاش غلط:

```python
# قبل
            rel = [i for i, d in enumerate(ids) if d in x["relevant_ids"]]
# بعد
            want = set(x["relevant_ids"])
            want_src = {w.split("#")[0] for w in want}
            rel = [i for i, d in enumerate(ids) if d in want or d.split("#")[0] in want_src]
```

## 2) نزّل 30 مقال عربي (5 دقايق)

خلية جديدة — بتحط الملف في `data/docs`:

```python
%%writefile make_docs.py
"""Fetch Arabic Wikipedia articles into data/docs/*.txt (free, no key)."""
import json, os, re, sys, time, urllib.parse, urllib.request

TITLES = [
    "القاهرة", "الإسكندرية", "الأهرامات", "نهر النيل", "الدلتا",
    "الصحراء الغربية", "سيناء", "البحر الأحمر", "أسوان", "الأقصر",
    "المتحف المصري", "اللغة العربية", "الخط العربي", "الأدب العربي", "نجيب محفوظ",
    "طه حسين", "أحمد شوقي", "الموسيقى العربية", "السينما المصرية", "التعليم في مصر",
    "الاقتصاد المصري", "قناة السويس", "الزراعة في مصر", "السياحة في مصر", "الطاقة الشمسية",
    "الذكاء الاصطناعي", "تعلم الآلة", "معالجة اللغة الطبيعية", "الحوسبة السحابية", "علم البيانات",
]
OUT, API = "data/docs", "https://ar.wikipedia.org/w/api.php"

def fetch(title):
    q = urllib.parse.urlencode({"action": "query", "prop": "extracts", "explaintext": 1,
                                "format": "json", "redirects": 1, "titles": title})
    req = urllib.request.Request(API + "?" + q, headers={"User-Agent": "arabic-hybrid-rag/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read().decode("utf-8"))
    page = next(iter(data["query"]["pages"].values()))
    return page.get("extract", "")

def main(limit=len(TITLES)):
    os.makedirs(OUT, exist_ok=True)
    made = 0
    for title in TITLES[:limit]:
        text = re.sub(r"\n{3,}", "\n\n", fetch(title)).strip()[:8000]
        if len(text) < 800:
            print("skip (too short):", title); continue
        name = re.sub(r"[^\w\u0600-\u06FF-]+", "_", title)[:40]
        with open(os.path.join(OUT, "%02d_%s.txt" % (made + 1, name)), "w", encoding="utf-8") as f:
            f.write(text)
        made += 1
        print("saved %02d_%s.txt (%d chars)" % (made, name, len(text)))
        time.sleep(0.3)
    print("total files:", made)

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else len(TITLES))
```

خلية تانية:

```python
!python make_docs.py
!ls data/docs | head -5
```

المطلوب: 30 ملف. كل ملف 8000 حرف ≈ 15 chunk، يعني الفهرس هيبقى حوالي 450 chunk.

## 3) ابنِ الفهرس (5 دقايق)

```python
!PYTHONPATH=src python src/ingest.py
```

المتوقع: `Indexed ~450 chunks` + `data/index/emb.npy` شكله (450, 1024).

## 4) اكتب 40 سؤال (60–90 دقيقة) — ده الشغل الحقيقي

افتح `data/eval.jsonl` وامسح السطرين اللي فيه. اكتب 40 سطر، كل سطر JSON لوحده:

- **30 سؤال جوابه موجود في الدوكس** — والصق اسم الملف مش `#0`:
  `{"question": "في أي سنة اتأسست جامعة القاهرة؟", "relevant_ids": ["01_القاهرة.txt"]}`
- **10 أسئلة مش موجودة في الدوكس** (عشان تقيس الـabstention):
  `{"question": "كام سعر تذكرة القطار للإسكندرية؟", "relevant_ids": [], "answerable": false}`

قواعد: اكتب السؤال بصيغتك مش بنفس جملة المقال، خلّي الأسئلة متنوعة (أرقام، تواريخ، أسماء، مقارنات)، وكل ملف من الـ30 ياخد سؤال على الأقل.

## 5) قِس (10 دقايق)

```python
!PYTHONPATH=src python src/evaluate.py
```

المتوقع: جدول بأربع طرق + سطر abstention:

```
bm25           Recall@5=...  MRR=...  (n=30)
dense          Recall@5=...  MRR=...  (n=30)
hybrid         Recall@5=...  MRR=...  (n=30)
hybrid_rerank  Recall@5=...  MRR=...  (n=30)
abstention accuracy on unanswerable: ... (n=10)
```

لو `hybrid_rerank` مش أحسن من bm25 و dense في الـMRR، فيه مشكلة: يا أسئلتك مش مربوطة بالملفات صح، يا الدوكس مش فيها الجواب.

## 6) شغّل ALLaM (20 دقيقة)

خلية جديدة — `ask_cli.py` (مفيش في الريبو، بيخليك تسأل من غير سيرفر):

```python
%%writefile src/ask_cli.py
"""PYTHONPATH=src python src/ask_cli.py "سؤالك" """
import sys
from retrieve import HybridRetriever
from generate import Generator

if __name__ == "__main__":
    qs = sys.argv[1:] or ["ما هي مدة الإرجاع؟"]
    r, g = HybridRetriever(), Generator()
    for q in qs:
        out = g.answer(q, r.search(q))
        print("Q:", q)
        print("A:", out["answer"])
        print("abstained:", out["abstained"], "| sources:", [s["id"] for s in out["sources"]])
        print("-" * 60)
```

```python
!PYTHONPATH=src python src/ask_cli.py "في أي سنة اتأسست جامعة القاهرة؟" "كام سعر تذكرة القطار للإسكندرية؟"
```

الأول لازم يجاوب ومعه `[1]`، والتاني لازم يـabstain. لو السؤال التاني جاوب، ارفع `ABSTAIN_THRESHOLD` في `config.py` من 0.35 لـ0.5 وجرّب تاني.

## 7) الـAPI (10 دقايق)

```python
!PYTHONPATH=src nohup uvicorn app:app --app-dir src --port 8000 > /tmp/api.log 2>&1 &
```

```python
!sleep 90; curl -s -X POST localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question":"في أي سنة اتأسست جامعة القاهرة؟"}'
```

## 8) بعد ما تخلص

1. املا جدول Results في README بأرقامك.
2. ارفع التعديلات على GitHub (branch جديد، مش main).
3. ساعتها بس تضيف المهارات على الـCV — بأرقامك إنت.

## الوقت الكلي

| الخطوة | الوقت |
|---|---|
| Colab + رفع الكود + pip | 10 د |
| التعديلات الأربعة | 10 د |
| 30 مقال | 5 د |
| الفهرسة | 5 د |
| 40 سؤال | 60–90 د |
| التقييم | 10 د |
| ALLaM + أسئلة | 20 د |
| الـAPI | 10 د |
| **الإجمالي** | **~2.5 ساعة** (غير وقت تحميل الموديلات أول مرة ~10 د) |

## اللي كان ناقص/مكسور في الريبو

1. `data/docs/README.txt` بيتفهرس كمستند — اتأكدت إنه بيطلع في نتايج البحث. (اتصلح في 1-ب)
2. `evaluate.py` بتقارن بـchunk ids، فأي تغيير في `CHUNK_WORDS` (وده مطلوب في `docs/SKILLS.md`) بيخلي الأرقام غلط. (اتصلح في 1-د)
3. `normalize` مش بتحوّل الأرقام العربية (١٤) للاتينية (14). (اتصلح في 1-ب)
4. اسم موديل ALLaM اتغيّر لـ`humain-ai/...`، و`config.json` معرّف bfloat16 وT4 مش بيحبه. (اتصلح في 1-أ و1-ج)
5. `data/docs` فاضية من المقالات، و`data/eval.jsonl` فيها سطرين placeholder. (الخطوتين 2 و4)
6. مفيش طريقة تجرّب التوليد من غير سيرفر. (اتصلح في 6)

اللي مش متأكد منه: تحميل الموديلات الحقيقية على T4 — الكود كله اتجرب فعليًا (فهرسة، BM25، dense، RRF، rerank، abstain، تقييم) بمحرك embeddings تجريبي مكان bge-m3، عشان مفيش GPU هنا. أول تشغيل حقيقي هو اللي هيأكد التحميل.
