"""Offline stand-ins for OpenAI so the pipeline can be tested without an API key."""

import hashlib
import re

import numpy as np

DIM = 64


def fake_embed(texts):
    """Deterministic bag-of-words hashing embedding."""
    out = []
    for t in texts:
        v = np.zeros(DIM, dtype=np.float32)
        for w in re.findall(r"[a-z0-9]+", t.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
        n = np.linalg.norm(v)
        out.append((v / n if n else v).tolist())
    return out


class FakeSemanticRetriever:
    """Mimics src.retrieval.retriever.Retriever.search using fake_embed."""

    def __init__(self, index_path, metadata):
        import faiss
        self.index = faiss.read_index(str(index_path))
        self.metadata = metadata

    def search(self, query, top_k=5):
        q = np.asarray(fake_embed([query]), dtype=np.float32)
        top_k = min(top_k, self.index.ntotal)
        scores, idx = self.index.search(q, top_k)
        results = []
        for s, i in zip(scores[0], idx[0]):
            if i == -1:
                continue
            m = self.metadata[i]
            results.append({"score": float(s), "chunk_id": m["chunk_id"], "chunk_type": m["chunk_type"],
                            "pages": m["pages"], "content": m["content"], "document": m.get("document"),
                            "source": m.get("source"), "position": int(i)})
        return results


class FakeGenerator:
    def __init__(self, answer="The total invoice amount is 1,500 (page 1). Contact billing@corp.com."):
        self.answer = answer
        self.prompts = []

    def generate_answer(self, prompt):
        self.prompts.append(prompt)
        return self.answer

    def stream_answer(self, prompt):
        self.prompts.append(prompt)
        for word in self.answer.split(" "):
            yield word + " "


class FakeJudge:
    def __init__(self, overall=9.0):
        self.overall = overall
        self.calls = 0

    def evaluate(self, question, context, answer):
        from src.answering.llm_judge import JudgeResult
        self.calls += 1
        verdict = "pass" if self.overall >= 6 else "fail"
        return JudgeResult(scores={"groundedness": self.overall}, overall=self.overall, verdict=verdict)

    def feedback_instruction(self, result):
        return "\nretry"


# ---- targets for the sandbox tests (must be importable by a child process) ----
def echo(**kwargs):
    return kwargs


def reject(message="bad file"):
    raise ValueError(message)


def crash():
    raise KeyError("internal detail that must not leak")


def sleepy(seconds=30):
    import time
    time.sleep(seconds)
