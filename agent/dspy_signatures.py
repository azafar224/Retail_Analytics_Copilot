# agent/dspy_signatures.py
"""
Light DSPy-style signatures and a tiny BootstrapFewShot router trainer.
This file provides:
- Router: simple classifier (keywords + few-shot bootstrap).
- NLtoSQL: wrapper for prompting LLM (the actual prompt lives in graph_hybrid).
- Synthesizer: formats typed answers from rows.
"""

from typing import Any, Dict, List, Tuple
import re
from collections import defaultdict
import random

class Router:
    def __init__(self, rules=None):
        # rules: mapping label -> set(keywords)
        self.rules = rules or {
            "rag": {"policy", "return", "policy", "return window", "return window days"},
            "sql": {"top", "top3", "top 3", "revenue", "all-time", "all time", "top products"},
            "hybrid": {"during", "summer", "winter", "aov", "average order value", "gross margin", "revenue from"}
        }

    def predict(self, question: str) -> str:
        q = question.lower()
        scores = {}
        for label, kws in self.rules.items():
            scores[label] = sum(1 for k in kws if k in q)
        # fallback heuristics
        choice = max(scores.items(), key=lambda x: x[1])[0]
        # if nothing matched, default hybrid
        if all(v == 0 for v in scores.values()):
            return "hybrid"
        return choice

    def evaluate(self, dataset: List[Tuple[str,str]]):
        # dataset: list of (question, gold_label)
        correct = 0
        for q, gold in dataset:
            pred = self.predict(q)
            if pred == gold:
                correct += 1
        return correct / len(dataset) if dataset else 0.0

    def bootstrap_few_shot(self, examples: List[Tuple[str,str]], n_keywords=3):
        """
        Very small bootstrap: extract frequent words per label and add to rules.
        Returns delta in accuracy (before->after).
        """
        before = self.evaluate(examples)
        # collect token frequencies per label
        freqs = defaultdict(lambda: defaultdict(int))
        for q, label in examples:
            toks = re.findall(r"[a-zA-Z0-9]+", q.lower())
            for t in set(toks):
                freqs[label][t] += 1
        # pick top tokens per label, exclude stop-ish words
        stop = {"the","in","of","and","a","to","during","what","which","is","was","for","by","on","1997","return"}
        for label, freq in freqs.items():
            sorted_tokens = sorted(freq.items(), key=lambda x: x[1], reverse=True)
            tokens = [t for t,cnt in sorted_tokens if t not in stop][:n_keywords]
            # add to rules
            self.rules.setdefault(label, set()).update(tokens)
        after = self.evaluate(examples)
        return before, after
