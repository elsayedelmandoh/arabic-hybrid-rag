"""Chunk .txt docs, build BM25 tokens and bge-m3 embeddings, save index."""
import json, os, re, glob
import numpy as np
from sentence_transformers import SentenceTransformer
from config import *

AR_DIACRITICS = re.compile(r"[\u064B-\u0652\u0640]")
AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

def normalize(t):
    t = AR_DIACRITICS.sub("", t)
    t = t.translate(AR_DIGITS)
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
        if os.path.basename(path).lower().startswith("readme"):
            continue  # the format note is not a document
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
