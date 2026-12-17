"""
Semantic Chunk Generator
========================
Groups semantic meanings into retrieval-ready chunks.

Topic detection uses GPT-4o zero-shot classification, which works on any
document without hardcoded keyword lists.  A local fallback (TF-IDF keyword
ranking) is used if the OpenAI call fails, so the pipeline never hard-crashes.

Chunking strategy
-----------------
Items are grouped first by detected topic, then split whenever a chunk would
exceed `max_chunk_size` characters.  This keeps semantically related content
together while bounding chunk length for the embedding model.
"""

import json
import uuid
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)


# ---------------------------------------------------------------------------
# Zero-shot topic classifier (GPT-4o)
# ---------------------------------------------------------------------------

_TOPIC_CACHE: dict[str, str] = {}

_CLIENT: OpenAI | None = None


def _client() -> OpenAI:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = OpenAI()
    return _CLIENT


def _topic_model() -> str:
    from src.utils.config import cfg
    return cfg("models.llm.topic_model", "gpt-4o-mini")


def _classify_topic_tfidf(text: str, candidate_topics: list[str]) -> str:
    """
    Lightweight local fallback: count keyword hits per topic using simple
    word-frequency matching.  Works on any candidate_topics list.
    """
    text_lower = text.lower()
    words = set(text_lower.split())
    scores: dict[str, int] = {}
    for topic in candidate_topics:
        topic_words = set(topic.lower().replace("_", " ").split())
        scores[topic] = sum(1 for w in topic_words if w in words)
    best = max(scores, key=lambda t: scores[t])
    return best if scores[best] > 0 else candidate_topics[-1]


def _normalise_label(label: str, candidate_topics: list[str]) -> str:
    """Match a model-returned label to the closest candidate (case-insensitive)."""
    label = label.strip().strip('"').lower()
    for t in candidate_topics:
        if t.lower() == label:
            return t
    return candidate_topics[-1]


_CLASSIFY_BATCH = 40      # items per LLM call — small batches answer fast and rarely mis-count
_CLASSIFY_WORKERS = 8     # batches sent concurrently
_LLM_TIMEOUT_SEC = 60     # per call; the SDK default (600 s x 3 attempts) could stall indexing for half an hour
_LLM_MAX_RETRIES = 1


def _bounded_client():
    """OpenAI client with a short timeout so one slow call can't hold up a whole upload."""
    return _client().with_options(timeout=_LLM_TIMEOUT_SEC, max_retries=_LLM_MAX_RETRIES)


def classify_topics_batch(texts: list[str], candidate_topics: list[str]) -> list[str]:
    """
    Classify texts with one gpt-4o-mini call per batch of 40 items, sending up
    to 8 batches concurrently.  Order is preserved; a failed batch falls back to
    the local keyword classifier, so the result always has one label per text.
    """
    batches = [texts[i:i + _CLASSIFY_BATCH] for i in range(0, len(texts), _CLASSIFY_BATCH)]
    if len(batches) <= 1:
        return _classify_one_batch(texts, candidate_topics)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=min(_CLASSIFY_WORKERS, len(batches))) as pool:
        results = list(pool.map(lambda b: _classify_one_batch(b, candidate_topics), batches))
    return [label for batch in results for label in batch]


def _classify_one_batch(texts: list[str], candidate_topics: list[str]) -> list[str]:
    """
    Sends a single prompt with a numbered list of texts and asks for a JSON
    array of topic labels.  Falls back to per-item TF-IDF if the API call
    fails or the response is malformed.

    Returns a list of topic strings in the same order as `texts`.
    """
    if not texts:
        return []

    topics_str  = ", ".join(f'"{t}"' for t in candidate_topics)
    items_block = "\n".join(
        f'{i}. {text[:300].strip()}' for i, text in enumerate(texts)
    )

    prompt = (
        f"Classify each numbered text into exactly one of these topics: {topics_str}.\n"
        f"Return a JSON object with key \"labels\" containing an array of topic strings "
        f"in the same order as the input (one label per item, no extras).\n\n"
        f"{items_block}"
    )

    try:
        response = _bounded_client().chat.completions.create(
            model=_topic_model(),
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            response_format={"type": "json_object"},
            # ~10 tokens per label + JSON wrapper; caps runaway/padded JSON-mode output
            max_tokens=64 + 12 * len(texts),
        )
        data   = json.loads(response.choices[0].message.content)
        labels = data.get("labels", [])
        if len(labels) == len(texts):
            return [_normalise_label(l, candidate_topics) for l in labels]
        # Length mismatch — fall through to TF-IDF
    except Exception:
        pass

    # Fallback: classify each item locally
    return [_classify_topic_tfidf(t, candidate_topics) for t in texts]


def detect_topic(text: str, candidate_topics: list[str]) -> str:
    """Single-item classify (used as a cache-aware wrapper in the loop)."""
    key = text[:200]
    if key in _TOPIC_CACHE:
        return _TOPIC_CACHE[key]
    topic = _classify_topic_tfidf(text, candidate_topics)
    _TOPIC_CACHE[key] = topic
    return topic


# ---------------------------------------------------------------------------
# Auto-discover topics from the document (optional helper)
# ---------------------------------------------------------------------------

def infer_topics_from_document(meanings: list[dict], n_topics: int = 6) -> list[str]:
    """
    Ask GPT-4o to suggest topic labels for the document based on a sample of
    its content.  Falls back to generic labels if the call fails.
    """
    # Sample evenly across the whole document, not only its first page
    step = max(1, len(meanings) // 30)
    sample_texts = "\n---\n".join(
        item["meaning"][:200] for item in meanings[::step][:30]
    )
    prompt = (
        f"You are analyzing a document.  "
        f"Based on the following text samples, suggest {n_topics} short, distinct "
        f"topic labels (snake_case, e.g. 'pricing', 'eligibility_rules') that "
        f"cover the main themes.  Always include 'general' as the last label.  "
        f"Return a JSON object {{\"topics\": [...]}}.\n\n"
        f"Samples:\n{sample_texts}"
    )
    try:
        response = _bounded_client().chat.completions.create(
            model=_topic_model(),
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            response_format={"type": "json_object"},
            max_tokens=300,
        )
        data = json.loads(response.choices[0].message.content)
        # Accept a top-level list or a dict with any key containing a list
        if isinstance(data, list):
            topics = [str(t) for t in data]
        else:
            for v in data.values():
                if isinstance(v, list):
                    topics = [str(t) for t in v]
                    break
            else:
                raise ValueError("No list found in response")
        return topics[:n_topics]
    except Exception:
        return [
            "product_overview",
            "long_term_care",
            "death_benefit",
            "costs_and_fees",
            "riders_and_options",
            "general",
        ]


# ---------------------------------------------------------------------------
# Main chunk generator
# ---------------------------------------------------------------------------

class SemanticChunkGenerator:

    def __init__(self, max_chunk_size: int = 1500, auto_topics: bool = True):
        """
        Parameters
        ----------
        max_chunk_size : int
            Maximum characters per chunk.
        auto_topics : bool
            If True, ask GPT-4o to infer topic labels from the document before
            classifying individual items.  Set False to skip the inference call
            and use the default fallback topic list.
        """
        self.max_chunk_size = max_chunk_size
        self.auto_topics = auto_topics

    def generate_chunks(self, semantic_file, output_file):

        semantic_file = Path(semantic_file)
        output_file   = Path(output_file)

        if not semantic_file.exists():
            raise FileNotFoundError(f"{semantic_file} not found")

        with open(semantic_file, "r", encoding="utf-8") as f:
            meanings = json.load(f)

        chunks = self.chunk_items(meanings)

        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(chunks, f, indent=4, ensure_ascii=False)

        print(f"  Created {len(chunks)} semantic chunks → {output_file}")
        return chunks

    def _presplit(self, meanings: list[dict]) -> list[dict]:
        """Split any single item longer than max_chunk_size at sentence boundaries."""
        out = []
        for item in meanings:
            text = item.get("meaning", "") or ""
            if len(text) <= self.max_chunk_size:
                out.append(item)
                continue
            buf = ""
            for sentence in text.replace("\n", " \n").split(". "):
                piece = sentence if sentence.endswith(".") else sentence + ". "
                if buf and len(buf) + len(piece) > self.max_chunk_size:
                    out.append({**item, "meaning": buf.strip()})
                    buf = ""
                while len(piece) > self.max_chunk_size:          # a single huge "sentence"
                    out.append({**item, "meaning": piece[: self.max_chunk_size]})
                    piece = piece[self.max_chunk_size:]
                buf += piece
            if buf.strip():
                out.append({**item, "meaning": buf.strip()})
        return out

    def chunk_items(self, meanings: list[dict]) -> list[dict]:
        """Chunk a list of {"page", "source", "meaning", ["document"]} items (no file I/O)."""
        meanings = [m for m in self._presplit(meanings) if (m.get("meaning") or "").strip()]
        if not meanings:
            return []

        # ── Step 1: discover topic labels ───────────────────────
        if self.auto_topics:
            print("  Inferring document topics via GPT-4o...")
            candidate_topics = infer_topics_from_document(meanings)
            print(f"  Topics: {candidate_topics}")
        else:
            candidate_topics = [
                "product_overview",
                "long_term_care",
                "death_benefit",
                "costs_and_fees",
                "riders_and_options",
                "general",
            ]

        # ── Step 2: classify ALL items in ONE API call ───────────
        print(f"  Classifying {len(meanings)} items (parallel batches of {_CLASSIFY_BATCH})...")
        texts  = [item["meaning"] for item in meanings]
        labels = classify_topics_batch(texts, candidate_topics)

        topic_groups: dict[str, list[dict]] = {}
        for item, topic in zip(meanings, labels):
            topic_groups.setdefault(topic, []).append(item)

        dist = {t: len(v) for t, v in topic_groups.items()}
        print(f"  Topic distribution: {dist}")

        # ── Step 3: split into max-size chunks ───────────────────
        from src.chunking.strategies import line_pages

        chunks = []

        def _emit(topic, text, members):
            sources = Counter(m.get("source", "paragraph") for m in members)
            chunks.append({
                "chunk_id":   str(uuid.uuid4()),
                "chunk_type": topic,
                "pages":      sorted({m["page"] for m in members if m.get("page") is not None}),
                "line_pages": line_pages(text, members),
                "content":    text.strip(),
                "document":   members[0].get("document"),
                "source":     sources.most_common(1)[0][0],
            })

        for topic, items in topic_groups.items():
            current_text = ""
            members: list[dict] = []

            for item in items:
                meaning = item["meaning"]
                if current_text and (len(current_text) + len(meaning) > self.max_chunk_size):
                    _emit(topic, current_text, members)
                    current_text, members = "", []
                current_text += meaning + "\n"
                members.append(item)

            if current_text:
                _emit(topic, current_text, members)

        return chunks


if __name__ == "__main__":

    generator = SemanticChunkGenerator(auto_topics=True)

    generator.generate_chunks(
        semantic_file="data/intermediate/semantic_meanings.json",
        output_file="data/final_output/document_chunks.json",
    )
