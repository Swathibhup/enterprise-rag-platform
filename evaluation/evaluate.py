"""
RAG Evaluation Script
=====================
Runs every question in test_dataset.json through the full query pipeline
and scores answers across 11 metrics grouped into 6 categories.

METRIC GROUPS
-------------
Group A — LLM Judge (GPT-4o scores 0-10)
  1. answer_correctness   — Factually correct vs ground truth?
  2. answer_relevance     — Directly addresses the question?
  3. faithfulness         — Every claim backed by retrieved context?
  4. completeness         — Covers all key points in ground truth?
  5. citation_accuracy    — Cited pages match relevant pages?

Group B — Retrieval Quality (computed, no LLM call)
  6. hit_rate             — Did any top-K chunk contain relevant page?
  7. mrr                  — Mean Reciprocal Rank of first relevant chunk

Group C — Answer Similarity (computed via embeddings)
  8. semantic_similarity  — Cosine similarity of answer vs ground truth embeddings

Group D — Hallucination Detection (GPT-4o)
  9. hallucination_rate   — % of answer sentences not grounded in context

Group E — Numerical Accuracy (regex, no LLM call)
  10. numerical_accuracy  — Numbers in ground truth found correctly in answer

Group F — System Metrics (measured)
  11. latency_seconds     — Wall-clock time per query
      tokens_used         — Prompt + completion tokens consumed
      estimated_cost_usd  — Estimated OpenAI API cost

Usage
-----
    python evaluation/evaluate.py
    python evaluation/evaluate.py --questions Q01 Q03 Q07
    python evaluation/evaluate.py --output results/run2.json
    python evaluation/evaluate.py --skip-reranker   # faster, no CrossEncoder
"""

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from openai import OpenAI


class _LazyClient:
    """Create the OpenAI client on first use, so importing this module (e.g. from the unit tests)
    needs no API key, reads no .env and makes no network calls."""
    _client = None

    def __getattr__(self, name):
        if _LazyClient._client is None:
            _LazyClient._client = OpenAI()
        return getattr(_LazyClient._client, name)


client = _LazyClient()

# OpenAI pricing (per 1M tokens, as of mid-2025)
MINI_INPUT_COST_PER_1M   = 0.15   # gpt-4o-mini
MINI_OUTPUT_COST_PER_1M  = 0.60   # gpt-4o-mini
EMBED_COST_PER_1M        = 0.02   # text-embedding-3-small


# ==============================================================================
# GROUP A+D — MERGED LLM JUDGE + HALLUCINATION  (single gpt-4o-mini call)
# ==============================================================================

COMBINED_PROMPT = """
You are an expert RAG evaluation judge AND a hallucination detector.

Question        : {question}
Ground Truth    : {ground_truth}
Retrieved Context (truncated to 3000 chars):
{context}
Generated Answer: {answer}

TASK 1 — Scoring (0-10 each):
1. answer_correctness : Factually correct vs ground truth?
2. answer_relevance   : Directly addresses the question asked?
3. faithfulness       : Every claim supported by retrieved context?
4. completeness       : Covers all key points in ground truth?
5. citation_accuracy  : Relevant pages={relevant_pages}, Cited pages={cited_pages}. Good overlap?

TASK 2 — Hallucination: For each sentence in the Generated Answer classify it as:
- "supported"   : clearly backed by context
- "unsupported" : claim NOT found in context
- "neutral"     : question restatement or generic disclaimer

Return ONLY valid JSON with this exact shape:
{{
  "answer_correctness": <0-10>,
  "answer_relevance": <0-10>,
  "faithfulness": <0-10>,
  "completeness": <0-10>,
  "citation_accuracy": <0-10>,
  "reasoning": "<one sentence>",
  "supported": <count>,
  "unsupported": <count>,
  "neutral": <count>,
  "unsupported_sentences": ["<sentence1>"]
}}
"""


def score_llm_judge_and_hallucination(question, ground_truth, context, answer,
                                      relevant_pages, cited_pages):
    """Single gpt-4o-mini call that returns both judge scores and hallucination data."""

    prompt = COMBINED_PROMPT.format(
        question=question,
        ground_truth=ground_truth,
        context=context[:3000],
        answer=answer,
        relevant_pages=relevant_pages,
        cited_pages=cited_pages
    )

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a strict RAG evaluator. Respond with JSON only."},
            {"role": "user",   "content": prompt}
        ],
        temperature=0,
        response_format={"type": "json_object"}
    )

    data = json.loads(response.choices[0].message.content)

    usage = response.usage
    cost  = (usage.prompt_tokens   / 1_000_000 * MINI_INPUT_COST_PER_1M +
             usage.completion_tokens / 1_000_000 * MINI_OUTPUT_COST_PER_1M)

    return data, usage.prompt_tokens + usage.completion_tokens, cost


# ==============================================================================
# GROUP B — RETRIEVAL QUALITY
# ==============================================================================

def score_retrieval(retrieved_chunks, relevant_pages):
    """
    Hit Rate  — did any retrieved chunk cover at least one relevant page?
    MRR       — reciprocal rank of the first chunk that covers a relevant page.
    """
    relevant_set = set(relevant_pages)
    hit = False
    rr  = 0.0

    for rank, chunk in enumerate(retrieved_chunks, start=1):
        chunk_pages = set(chunk.get("pages", []))
        if chunk_pages & relevant_set:
            hit = True
            if rr == 0.0:
                rr = 1.0 / rank

    return {
        "hit_rate": 1.0 if hit else 0.0,
        "mrr":      round(rr, 4)
    }


# ==============================================================================
# GROUP C — SEMANTIC SIMILARITY
# ==============================================================================

def embed_text(text: str) -> np.ndarray:
    """Embed a single string using the same model as the FAISS index."""
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text[:8000],
        dimensions=1536,
    )
    vec = np.array(response.data[0].embedding, dtype=np.float32)
    return vec / np.linalg.norm(vec)


def score_semantic_similarity(answer: str, ground_truth: str, retriever=None):
    """
    Cosine similarity between the answer and the ground-truth answer (0-1).

    Earlier versions compared the answer with its nearest chunk in the FAISS index when a
    retriever was passed, which measured "sounds like the document", not "matches the right
    answer" (and broke when the retriever became hybrid). `retriever` is kept only for
    backward compatibility and is ignored.
    """
    v_answer = embed_text(answer)
    v_truth = embed_text(ground_truth)
    sim = float(np.dot(v_answer, v_truth))
    cost = (len(answer.split()) + len(ground_truth.split())) / 1_000_000 * EMBED_COST_PER_1M
    return round(max(sim, 0.0), 4), cost


# (Group D hallucination detection is now merged into score_llm_judge_and_hallucination above)


def hallucination_scores(supported: int, unsupported: int, unsupported_examples: list) -> dict:
    """
    Share of answer sentences not grounded in the context.

    The "not enough information" message is an abstention, not a made-up claim: the judge
    sometimes lists it as unsupported, so it is removed from the count and reported separately.
    """
    from src.answering.citation_builder import _norm, no_answer_message

    refusal = _norm(no_answer_message())
    examples = list(unsupported_examples or [])
    abstentions = [e for e in examples if refusal and refusal in _norm(e)]
    real = [e for e in examples if e not in abstentions]
    unsupported = max(0, int(unsupported) - len(abstentions))
    total = int(supported) + unsupported
    return {
        "hallucination_rate": round(unsupported / total, 4) if total else 0.0,
        "supported_sentences": int(supported),
        "unsupported_sentences": unsupported,
        "unsupported_examples": real,
        "abstentions": len(abstentions),
    }


# ==============================================================================
# GROUP E — NUMERICAL ACCURACY
# ==============================================================================

def extract_numbers(text: str) -> set:
    """Extract numeric facts: $9,167 → 9167, 3.5% → 3.5, 90 → 90.

    Ignores page citations like "(p. 13)" and list markers like "(1)" or "2." at the start of a
    line, which are formatting, not facts (they used to count as wrong numbers).
    """
    from src.answering.citation_builder import strip_page_refs
    clean = strip_page_refs(text)
    clean = re.sub(r"\(\d{1,2}\)", " ", clean)                     # (1) (2) list markers
    clean = re.sub(r"(?m)^\s*\d{1,2}[.)]\s+", " ", clean)            # "1. " / "2) " at line start
    # Remove commas inside numbers, then find all numeric patterns
    clean = clean.replace(",", "")
    tokens = re.findall(r'\d+\.?\d*', clean)
    return set(tokens)


def score_numerical_accuracy(answer: str, ground_truth: str):
    """
    Precision — what % of numbers in the answer are also in ground truth?
    Recall    — what % of numbers in ground truth appear in the answer?
    F1        — harmonic mean.
    """
    nums_gt     = extract_numbers(ground_truth)
    nums_answer = extract_numbers(answer)

    if not nums_gt:
        return {"numerical_precision": None, "numerical_recall": None, "numerical_f1": None}

    if not nums_answer:
        return {"numerical_precision": 0.0, "numerical_recall": 0.0, "numerical_f1": 0.0}

    tp = nums_gt & nums_answer

    precision = round(len(tp) / len(nums_answer), 4) if nums_answer else 0.0
    recall    = round(len(tp) / len(nums_gt),     4) if nums_gt     else 0.0
    f1        = round(2 * precision * recall / (precision + recall), 4) if (precision + recall) > 0 else 0.0

    return {
        "numerical_precision": precision,
        "numerical_recall":    recall,
        "numerical_f1":        f1,
        "numbers_in_ground_truth": sorted(nums_gt),
        "numbers_in_answer":       sorted(nums_answer),
        "correctly_found":         sorted(tp)
    }


# ==============================================================================
# GROUP F — CHUNK COVERAGE (pre-flight check)
# ==============================================================================

def check_chunk_coverage(dataset, all_chunks):
    """
    For each question, check if at least one chunk contains text from the
    relevant pages. Done once before the main loop — no LLM call needed.
    """
    coverage = {}

    for item in dataset:
        qid = item["id"]
        relevant_pages = set(item["relevant_pages"])

        covered = False
        for chunk in all_chunks:
            chunk_pages = set(chunk.get("pages", []))
            if chunk_pages & relevant_pages:
                covered = True
                break

        coverage[qid] = covered

    covered_count = sum(coverage.values())
    print(f"\n  Chunk Coverage: {covered_count}/{len(dataset)} questions have at least one chunk on the relevant page(s)")

    uncovered = [qid for qid, ok in coverage.items() if not ok]
    if uncovered:
        print(f"  WARNING — no chunks found for: {uncovered}")

    return coverage


# ==============================================================================
# QUERY PIPELINE
# ==============================================================================

def run_query_pipeline(question, top_k, retriever, reranker, skip_reranker=False):

    from src.answering.prompt_builder import PromptBuilder
    from src.answering.answer_generator import AnswerGenerator
    from src.answering.citation_builder import select_cited

    # Retrieve
    retrieved = retriever.search(query=question, top_k=top_k * 4)

    # Rerank (optional)
    if skip_reranker:
        reranked = retrieved[:top_k]
    else:
        reranked = reranker.rerank(
            query=question,
            retrieval_results=retrieved,
            top_k=top_k
        )

    # Build prompt
    builder = PromptBuilder(max_context_chars=6000)
    prompt  = builder.build_prompt(user_query=question, retrieval_results=reranked)

    # Generate answer — capture token usage
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are an enterprise document intelligence assistant."},
            {"role": "user",   "content": prompt}
        ],
        temperature=0
    )

    answer        = response.choices[0].message.content
    input_tokens  = response.usage.prompt_tokens
    output_tokens = response.usage.completion_tokens
    gen_cost      = (input_tokens  / 1_000_000 * MINI_INPUT_COST_PER_1M +
                     output_tokens / 1_000_000 * MINI_OUTPUT_COST_PER_1M)

    # Citations: only the pages the answer cites inline, e.g. "(p. 13)"
    # (falls back to every retrieved chunk if the answer cites nothing)
    cited_pages, _, _ = select_cited(answer, reranked)

    context = "\n\n".join(
        f"[Pages {r.get('pages',[])} | {r.get('chunk_type','?')}]\n{r.get('content','')}"
        for r in reranked
    )


    return answer, context, cited_pages, retrieved, reranked, input_tokens + output_tokens, gen_cost


# ==============================================================================
# MAIN EVALUATION LOOP
# ==============================================================================

def evaluate(question_ids=None, output_path=None, top_k=5, skip_reranker=False):

    dataset_path = Path("evaluation/test_dataset.json")
    # metadata.json holds every indexed chunk (all documents), aligned with FAISS
    chunks_path  = Path("data/final_output/metadata.json")

    if not dataset_path.exists():
        print(f"{dataset_path} not found. Copy evaluation/test_dataset.example.json to "
              f"{dataset_path.name} and write ground-truth Q&A pairs for your own indexed document.")
        sys.exit(1)

    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    with open(chunks_path, "r", encoding="utf-8") as f:
        all_chunks = json.load(f)

    if question_ids:
        dataset = [q for q in dataset if q["id"] in question_ids]

    if not dataset:
        print("No questions matched.")
        sys.exit(1)

    print("\n" + "=" * 70)
    print("RAG EVALUATION  —  Extended Metrics")
    print("=" * 70)
    print(f"  Questions     : {len(dataset)}")
    print(f"  top_k         : {top_k}")
    from src.utils.config import cfg
    print(f"  Reranker      : {'disabled' if skip_reranker else 'enabled (' + cfg('models.reranker.model', 'cross-encoder/ms-marco-MiniLM-L-6-v2') + ')'}")
    print(f"  Judge model   : gpt-4o-mini (merged judge+hallucination)")
    print("=" * 70)

    # ── Pre-flight: chunk coverage ───────────────────────────────
    coverage = check_chunk_coverage(dataset, all_chunks)

    # ── Load retriever + reranker once ──────────────────────────
    print("\n  Loading retriever and reranker (once)...")

    # Evaluate the same retriever the application uses (hybrid BM25 + vector, RRF)
    from src.retrieval.hybrid_retriever import HybridRetriever
    from src.retrieval.reranker  import Reranker

    retriever = HybridRetriever(
        index_path="data/final_output/faiss_index.bin",
        metadata_path="data/final_output/metadata.json",
    )
    reranker = Reranker() if not skip_reranker else None

    print("  Ready.\n")

    results      = []
    total_cost   = 0.0
    total_tokens = 0

    all_scores = {
        "answer_correctness":  [],
        "answer_relevance":    [],
        "faithfulness":        [],
        "completeness":        [],
        "citation_accuracy":   [],
        "hit_rate":            [],
        "mrr":                 [],
        "semantic_similarity": [],
        "hallucination_rate":  [],
        "numerical_f1":        [],
        "latency_seconds":     []
    }

    # ── Per-question worker (runs inside a thread) ───────────────
    def _evaluate_one(item: dict, idx: int) -> dict:
        """Pure function: runs full pipeline + scoring for one question.
        Returns a result dict (including per-question token/cost totals)."""

        qid            = item["id"]
        category       = item["category"]
        question       = item["question"]
        ground_truth   = item["ground_truth"]
        relevant_pages = item["relevant_pages"]

        print(f"\n{'─'*70}")
        print(f"[{idx}/{len(dataset)}]  {qid}  |  {category}")
        print(f"  Q: {question}")

        result = {
            "id":             qid,
            "category":       category,
            "question":       question,
            "ground_truth":   ground_truth,
            "relevant_pages": relevant_pages,
            "chunk_covered":  coverage.get(qid, False),
            # filled on success:
            "_q_tokens": 0,
            "_q_cost":   0.0,
        }

        try:
            # ── Pipeline ────────────────────────────────────────
            t_start = time.time()

            answer, context, cited_pages, retrieved, reranked, gen_tokens, gen_cost = \
                run_query_pipeline(question, top_k, retriever, reranker, skip_reranker)

            latency = round(time.time() - t_start, 2)

            result["generated_answer"] = answer
            result["cited_pages"]      = cited_pages
            result["latency_seconds"]  = latency

            print(f"  Answer  : {answer[:120]}...")
            print(f"  Pages   : cited={cited_pages}  expected={relevant_pages}")
            print(f"  Latency : {latency}s")

            # ── Groups A+D: merged judge + hallucination (1 call) ──
            print("  [A+D] Judge + hallucination (gpt-4o-mini)...")
            combined, judge_tokens, judge_cost = score_llm_judge_and_hallucination(
                question, ground_truth, context, answer, relevant_pages, cited_pages
            )

            halluc = hallucination_scores(combined.get("supported", 0), combined.get("unsupported", 0),
                                          combined.get("unsupported_sentences", []))
            print(f"      hallucination_rate={halluc['hallucination_rate']}  "
                  f"({halluc['unsupported_sentences']} unsupported, {halluc['abstentions']} abstention)")

            # ── Group B: Retrieval ───────────────────────────────
            retrieval_scores = score_retrieval(reranked, relevant_pages)
            print(f"  [B] Retrieval  hit_rate={retrieval_scores['hit_rate']}  mrr={retrieval_scores['mrr']}")

            # ── Group C: Semantic Similarity (1 embed call via FAISS) ──
            print("  [C] Semantic similarity...")
            sem_sim, sem_cost = score_semantic_similarity(answer, ground_truth, retriever=retriever)
            print(f"      semantic_similarity={sem_sim}")

            # ── Group E: Numerical Accuracy ──────────────────────
            num_scores = score_numerical_accuracy(answer, ground_truth)
            print(f"  [E] Numerical  precision={num_scores['numerical_precision']}  "
                  f"recall={num_scores['numerical_recall']}  f1={num_scores['numerical_f1']}")

            # ── Group F: System ──────────────────────────────────
            q_tokens = gen_tokens + judge_tokens
            q_cost   = gen_cost + judge_cost + sem_cost
            result["_q_tokens"] = q_tokens
            result["_q_cost"]   = q_cost
            print(f"  [F] System     latency={latency}s  tokens={q_tokens}  cost=${q_cost:.4f}")

            # ── Aggregate all scores ─────────────────────────────
            scores = {
                # Group A
                "answer_correctness":  combined.get("answer_correctness", 0),
                "answer_relevance":    combined.get("answer_relevance",   0),
                "faithfulness":        combined.get("faithfulness",        0),
                "completeness":        combined.get("completeness",        0),
                "citation_accuracy":   combined.get("citation_accuracy",  0),
                "reasoning":           combined.get("reasoning",           ""),
                # Group B
                "hit_rate":            retrieval_scores["hit_rate"],
                "mrr":                 retrieval_scores["mrr"],
                # Group C
                "semantic_similarity": sem_sim,
                # Group D
                "hallucination_rate":  halluc["hallucination_rate"],
                "supported_sentences": halluc["supported_sentences"],
                "unsupported_sentences": halluc["unsupported_sentences"],
                "unsupported_examples":  halluc["unsupported_examples"],
                # Group E
                **num_scores,
                # Group F
                "latency_seconds":    latency,
                "tokens_used":        q_tokens,
                "estimated_cost_usd": round(q_cost, 6)
            }

            # Overall = mean of the 10 primary numeric metrics (excludes system/cost)
            primary = [
                scores["answer_correctness"] / 10,
                scores["answer_relevance"]   / 10,
                scores["faithfulness"]       / 10,
                scores["completeness"]       / 10,
                scores["citation_accuracy"]  / 10,
                scores["hit_rate"],
                scores["mrr"],
                scores["semantic_similarity"],
                1.0 - scores["hallucination_rate"],
                scores["numerical_f1"] if scores["numerical_f1"] is not None else 1.0
            ]
            scores["overall"] = round(sum(primary) / len(primary) * 10, 2)

            result["scores"] = scores

            print(f"\n  SCORES  correctness={scores['answer_correctness']}  "
                  f"relevance={scores['answer_relevance']}  "
                  f"faithfulness={scores['faithfulness']}  "
                  f"completeness={scores['completeness']}  "
                  f"overall={scores['overall']}")
            print(f"  Reasoning: {scores['reasoning']}")

        except Exception as e:
            import traceback
            print(f"  ERROR: {e}")
            traceback.print_exc()
            result["error"] = str(e)

        return result

    # ── Run all questions in parallel (I/O-bound → threads work well) ──
    # max_workers=5 gives ~3-4× speedup while staying inside OpenAI rate limits.
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = {
            pool.submit(_evaluate_one, item, idx): item
            for idx, item in enumerate(dataset, start=1)
        }
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            # accumulate totals from the per-question private fields
            total_tokens += result.pop("_q_tokens", 0)
            total_cost   += result.pop("_q_cost",   0.0)
            if "scores" in result:
                for metric in all_scores:
                    v = result["scores"].get(metric)
                    if v is not None:
                        all_scores[metric].append(v)

    # ── Aggregate summary ────────────────────────────────────────
    summary = {}
    for metric, values in all_scores.items():
        if values:
            summary[metric] = round(sum(values) / len(values), 4)

    # Category breakdown (by overall)
    category_scores = {}
    for r in results:
        if "scores" not in r:
            continue
        cat = r["category"]
        category_scores.setdefault(cat, []).append(r["scores"]["overall"])

    category_summary = {
        cat: round(sum(v) / len(v), 2)
        for cat, v in category_scores.items()
    }

    # ── Print final report ───────────────────────────────────────
    _print_summary(results, summary, category_summary, total_tokens, total_cost, len(dataset))

    # ── Save results ─────────────────────────────────────────────
    output_dir = Path("evaluation/results")
    output_dir.mkdir(parents=True, exist_ok=True)

    if output_path is None:
        timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = str(output_dir / f"eval_{timestamp}.json")

    final_output = {
        "timestamp":        datetime.now().isoformat(),
        "total_questions":  len(dataset),
        "evaluated":        len(results),
        "top_k":            top_k,
        "skip_reranker":    skip_reranker,
        "total_tokens":     total_tokens,
        "total_cost_usd":   round(total_cost, 4),
        "summary":          summary,
        "category_summary": category_summary,
        "results":          results
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=4, ensure_ascii=False)

    print(f"\n  Results saved → {output_path}")
    return final_output


# ==============================================================================
# PRINT SUMMARY
# ==============================================================================

def _print_summary(results, summary, category_summary, total_tokens, total_cost, total_q):

    successful = sum(1 for r in results if "scores" in r)
    failed     = sum(1 for r in results if "error"  in r)

    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)
    print(f"  Questions evaluated : {total_q}  |  Successful : {successful}  |  Failed : {failed}")
    print(f"  Total tokens used   : {total_tokens:,}")
    print(f"  Estimated cost      : ${total_cost:.4f}")
    print()

    sections = [
        ("GROUP A — LLM Judge  (0-10)", [
            ("answer_correctness",  "Answer Correctness "),
            ("answer_relevance",    "Answer Relevance   "),
            ("faithfulness",        "Faithfulness       "),
            ("completeness",        "Completeness       "),
            ("citation_accuracy",   "Citation Accuracy  "),
        ]),
        ("GROUP B — Retrieval  (0-1)", [
            ("hit_rate",            "Hit Rate           "),
            ("mrr",                 "MRR                "),
        ]),
        ("GROUP C — Similarity  (0-1)", [
            ("semantic_similarity", "Semantic Similarity"),
        ]),
        ("GROUP D — Hallucination  (0=good, 1=bad)", [
            ("hallucination_rate",  "Hallucination Rate "),
        ]),
        ("GROUP E — Numerical  (0-1)", [
            ("numerical_f1",        "Numerical F1       "),
        ]),
        ("GROUP F — System", [
            ("latency_seconds",     "Avg Latency (s)    "),
        ]),
    ]

    for section_title, metrics in sections:
        print(f"  {section_title}")
        print("  " + "─" * 55)
        for key, label in metrics:
            val = summary.get(key)
            if val is None:
                continue
            # normalise to 0-1 for the bar
            if key in ("answer_correctness", "answer_relevance",
                       "faithfulness", "completeness", "citation_accuracy"):
                norm = val / 10
            elif key == "hallucination_rate":
                norm = 1.0 - val   # invert: lower is better
            elif key == "latency_seconds":
                norm = None
            else:
                norm = min(val, 1.0)

            if norm is not None:
                bar  = "█" * int(norm * 10) + "░" * (10 - int(norm * 10))
                flag = " ✓" if norm >= 0.7 else (" !" if norm >= 0.5 else " ✗")
                print(f"    {label}  {bar}  {val:.3f}{flag}")
            else:
                print(f"    {label}  {val:.2f}s")
        print()

    print("  SCORES BY CATEGORY")
    print("  " + "─" * 55)
    for cat, score in sorted(category_summary.items(), key=lambda x: -x[1]):
        norm = score / 10
        bar  = "█" * int(norm * 10) + "░" * (10 - int(norm * 10))
        flag = " ✓" if score >= 7 else (" !" if score >= 5 else " ✗")
        print(f"    {cat:<28}  {bar}  {score:.2f}{flag}")

    print()
    weak = [r for r in results if "scores" in r and r["scores"].get("overall", 10) < 5]
    if weak:
        print(f"  WEAK ANSWERS (overall < 5):")
        for r in weak:
            print(f"    {r['id']}  overall={r['scores']['overall']}  — {r['question'][:60]}")
            if r["scores"].get("unsupported_examples"):
                print(f"    Hallucinated: {r['scores']['unsupported_examples'][0][:80]}")
    print("=" * 70)


# ==============================================================================
# ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    # Script-only setup (kept out of import time): run from the repo root and load the local .env.
    os.chdir(ROOT)
    from dotenv import load_dotenv
    load_dotenv(override=True)

    parser = argparse.ArgumentParser(
        description="Evaluate the RAG pipeline — extended 11-metric suite"
    )
    parser.add_argument("--questions",     nargs="+", help="Run specific IDs e.g. Q01 Q05")
    parser.add_argument("--output",        type=str,  default=None)
    parser.add_argument("--top-k",         type=int,  default=5)
    parser.add_argument("--skip-reranker", action="store_true",
                        help="Skip CrossEncoder reranker (faster, uses only FAISS scores)")

    args = parser.parse_args()

    evaluate(
        question_ids=args.questions,
        output_path=args.output,
        top_k=args.top_k,
        skip_reranker=args.skip_reranker
    )
