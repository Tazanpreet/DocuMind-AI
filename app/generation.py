"""Generative layer with grounded citations.

Modes:
  * "llm"        -> local Ollama (free). Set OLLAMA_MODEL (e.g. llama3.2, qwen2.5) and run `ollama serve`.
  * "extractive" -> zero-dependency fallback: picks the best-matching sentences and cites them.
Both return answers with [1], [2] markers that map to source chunks.
"""
from __future__ import annotations
import os
import re

import requests

from .nlp import split_sentences, tokenize

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "")

PROMPT = """You are DocuMind AI, an enterprise document assistant.
Answer the question using ONLY the numbered context passages. Cite every claim with [n] markers.
If the context does not contain the answer, reply exactly: "I could not find this in the uploaded documents."

Context:
{context}

Question: {question}
Answer:"""


def llm_available() -> bool:
    if not OLLAMA_MODEL:
        return False
    try:
        return requests.get(f"{OLLAMA_URL}/api/tags", timeout=1.5).ok
    except Exception:
        return False


def _llm_answer(question: str, hits) -> str:
    ctx = "\n\n".join(f"[{i}] ({c.doc_name}, p.{c.page}) {c.text}" for i, (c, *_r) in enumerate(hits, 1))
    r = requests.post(f"{OLLAMA_URL}/api/generate", timeout=120, json={
        "model": OLLAMA_MODEL, "prompt": PROMPT.format(context=ctx, question=question),
        "stream": False, "options": {"temperature": 0.1}})
    r.raise_for_status()
    return r.json()["response"].strip()


def _extractive_answer(question: str, hits, max_sentences: int = 3) -> str:
    q = set(tokenize(question))
    cands = []
    for i, (c, *_r) in enumerate(hits, 1):
        for s in split_sentences(c.text):
            toks = set(tokenize(s))
            if not toks:
                continue
            overlap = len(q & toks)
            if overlap:
                cands.append((overlap / (len(q) ** 0.5 * len(toks) ** 0.25), i, s))
    if not cands:
        return "I could not find this in the uploaded documents."
    cands.sort(key=lambda x: -x[0])
    picked, seen = [], set()
    for _, i, s in cands:
        key = s.lower()
        if key in seen:
            continue
        seen.add(key)
        picked.append((i, s))
        if len(picked) == max_sentences:
            break
    return " ".join(f"{s} [{i}]" for i, s in picked)


def answer(question: str, hits) -> dict:
    if not hits:
        return {"answer": "I could not find this in the uploaded documents.", "mode": "none", "citations": []}
    mode = "extractive"
    text = None
    if llm_available():
        try:
            text, mode = _llm_answer(question, hits), "llm"
        except Exception:
            text = None
    if text is None:
        text = _extractive_answer(question, hits)
    used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 0 < int(n) <= len(hits)})
    citations = [{
        "ref": i, "doc": hits[i - 1][0].doc_name, "page": hits[i - 1][0].page,
        "snippet": hits[i - 1][0].text[:400], "score": round(hits[i - 1][1], 4),
    } for i in used]
    grounded = bool(citations) and "could not find" not in text.lower()
    return {"answer": text, "mode": mode, "citations": citations, "grounded": grounded}
