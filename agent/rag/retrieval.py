# agent/rag/retrieval.py
import os
import re
from typing import List, Dict
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

DOCS_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "docs")

def _read_docs():
    docs = []
    for fname in sorted(os.listdir(DOCS_PATH)):
        if fname.endswith(".md"):
            path = os.path.join(DOCS_PATH, fname)
            with open(path, "r", encoding="utf-8") as f:
                text = f.read().strip()
            docs.append((fname, text))
    return docs

def chunk_text(text: str, max_len=500):
    # naive paragraph split
    paras = [p.strip() for p in re.split(r'\n{2,}', text) if p.strip()]
    # also break long paragraphs
    chunks = []
    for p in paras:
        if len(p) <= max_len:
            chunks.append(p)
        else:
            for i in range(0, len(p), max_len):
                chunks.append(p[i:i+max_len])
    return chunks

class Retriever:
    def __init__(self):
        self.chunk_ids = []
        self.texts = []
        self.meta = []
        docs = _read_docs()
        for fname, text in docs:
            chunks = chunk_text(text)
            for i, c in enumerate(chunks):
                cid = f"{fname.replace('.md','')}::chunk{i}"
                self.chunk_ids.append(cid)
                self.texts.append(c)
                self.meta.append({"source": fname})
        self.vectorizer = TfidfVectorizer().fit(self.texts)
        self.tfs = self.vectorizer.transform(self.texts)

    def retrieve(self, query: str, top_k=3) -> List[Dict]:
        qv = self.vectorizer.transform([query])
        scores = (self.tfs @ qv.T).toarray().reshape(-1)
        # normalize and argsort
        idx = np.argsort(scores)[::-1][:top_k]
        results = []
        for i in idx:
            if scores[i] <= 0:
                break
            results.append({
                "chunk_id": self.chunk_ids[i],
                "text": self.texts[i],
                "score": float(scores[i])
            })
        return results

if __name__ == "__main__":
    r = Retriever()
    print(r.retrieve("Beverages return days"))
