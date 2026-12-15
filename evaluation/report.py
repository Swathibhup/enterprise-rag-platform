"""
Evaluation Report Viewer
========================
Reads a saved evaluation JSON and prints a detailed, human-readable report.

Usage
-----
    python evaluation/report.py                           # latest result
    python evaluation/report.py --file results/run2.json  # specific file
"""

import argparse
import json
from pathlib import Path


def load_latest():
    results_dir = Path("evaluation/results")
    files = sorted(results_dir.glob("eval_*.json"))
    if not files:
        print("No evaluation results found. Run evaluate.py first.")
        exit(1)
    return files[-1]


def bar(value, scale=1.0, width=10, invert=False):
    """Return a unicode bar (0-width blocks) for a normalised value."""
    if value is None:
        return "─" * width + "  N/A"
    norm = min(max(value / scale, 0.0), 1.0)
    if invert:
        norm = 1.0 - norm
    filled = int(norm * width)
    b = "█" * filled + "░" * (width - filled)
    flag = " ✓" if norm >= 0.7 else (" !" if norm >= 0.5 else " ✗")
    return f"{b}  {value:.3f}{flag}"


def print_report(data: dict):

    summary          = data.get("summary", {})
    category_summary = data.get("category_summary", {})
    results          = data.get("results", [])

    print("\n" + "=" * 72)
    print("RAG EVALUATION REPORT  —  Extended Metrics")
    print("=" * 72)
    print(f"  Timestamp    : {data.get('timestamp', 'N/A')}")
    print(f"  Questions    : {data.get('total_questions', 0)}")
    print(f"  Evaluated    : {data.get('evaluated', 0)}")
    print(f"  top_k        : {data.get('top_k', 5)}")
    print(f"  Total tokens : {data.get('total_tokens', 0):,}")
    print(f"  Total cost   : ${data.get('total_cost_usd', 0):.4f}")
    print()

    # ── Group A: LLM Judge ──────────────────────────────────────
    print("  GROUP A — LLM Judge  (0-10)")
    print("  " + "─" * 60)
    for key, label in [
        ("answer_correctness", "Answer Correctness"),
        ("answer_relevance",   "Answer Relevance  "),
        ("faithfulness",       "Faithfulness      "),
        ("completeness",       "Completeness      "),
        ("citation_accuracy",  "Citation Accuracy "),
    ]:
        v = summary.get(key)
        print(f"    {label}  {bar(v, scale=10)}")
    print()

    # ── Group B: Retrieval ──────────────────────────────────────
    print("  GROUP B — Retrieval Quality  (0-1)")
    print("  " + "─" * 60)
    for key, label in [
        ("hit_rate", "Hit Rate@K"),
        ("mrr",      "MRR       "),
    ]:
        v = summary.get(key)
        print(f"    {label}  {bar(v)}")
    print()

    # ── Group C: Semantic Similarity ────────────────────────────
    print("  GROUP C — Answer Similarity  (0-1)")
    print("  " + "─" * 60)
    v = summary.get("semantic_similarity")
    print(f"    Semantic Similarity  {bar(v)}")
    print()

    # ── Group D: Hallucination ──────────────────────────────────
    print("  GROUP D — Hallucination  (0=good, 1=bad)")
    print("  " + "─" * 60)
    v = summary.get("hallucination_rate")
    print(f"    Hallucination Rate   {bar(v, invert=True)}")
    print()

    # ── Group E: Numerical ──────────────────────────────────────
    print("  GROUP E — Numerical Accuracy  (0-1)")
    print("  " + "─" * 60)
    for key, label in [
        ("numerical_precision", "Precision"),
        ("numerical_recall",    "Recall   "),
        ("numerical_f1",        "F1 Score "),
    ]:
        v = summary.get(key)
        print(f"    {label}  {bar(v)}")
    print()

    # ── Group F: System ─────────────────────────────────────────
    print("  GROUP F — System Metrics")
    print("  " + "─" * 60)
    lat = summary.get("latency_seconds")
    if lat is not None:
        print(f"    Avg Latency    {lat:.2f}s per question")
    print()

    # ── Category breakdown ──────────────────────────────────────
    print("  SCORES BY CATEGORY  (overall 0-10)")
    print("  " + "─" * 60)
    for cat, score in sorted(category_summary.items(), key=lambda x: -x[1]):
        print(f"    {cat:<28}  {bar(score, scale=10)}")
    print()

    # ── Per-question table ──────────────────────────────────────
    print("  PER-QUESTION RESULTS")
    print("  " + "─" * 72)
    print(f"  {'ID':<5}  {'Category':<22}  {'Corr':>5}  {'Rel':>5}  {'Faith':>6}"
          f"  {'HR':>4}  {'Sem':>5}  {'Hall':>5}  {'Num':>5}  {'Ovrl':>5}")
    print("  " + "─" * 72)

    for r in results:
        if "error" in r:
            print(f"  {r['id']:<5}  {r['category']:<22}  ERROR: {r['error'][:30]}")
            continue

        s    = r.get("scores", {})
        flag = "✓" if s.get("overall", 0) >= 7 else ("!" if s.get("overall", 0) >= 5 else "✗")

        num_f1 = s.get("numerical_f1")
        num_str = f"{num_f1:5.2f}" if num_f1 is not None else "  N/A"
        hall = s.get("hallucination_rate", 0.0)

        print(
            f"  {r['id']:<5}  {r['category']:<22}  "
            f"{s.get('answer_correctness',0):5.1f}  "
            f"{s.get('answer_relevance',0):5.1f}  "
            f"{s.get('faithfulness',0):6.1f}  "
            f"{s.get('hit_rate',0):4.1f}  "
            f"{s.get('semantic_similarity',0):5.3f}  "
            f"{hall:5.3f}  "
            f"{num_str}  "
            f"{s.get('overall',0):5.2f} {flag}"
        )

    print("  " + "─" * 72)

    # ── Hallucination detail ─────────────────────────────────────
    hallucs = [
        r for r in results
        if "scores" in r and r["scores"].get("unsupported_sentences", 0) > 0
    ]
    if hallucs:
        print(f"\n  HALLUCINATION DETAIL")
        print("  " + "─" * 60)
        for r in hallucs:
            s = r["scores"]
            print(f"\n  {r['id']}  ({s['unsupported_sentences']} unsupported sentences)")
            for ex in s.get("unsupported_examples", [])[:2]:
                print(f"    ✗ {ex[:90]}")

    # ── Weak answers ─────────────────────────────────────────────
    weak = [r for r in results if "scores" in r and r["scores"].get("overall", 10) < 5]
    if weak:
        print(f"\n  WEAK ANSWERS  (overall < 5.0) — {len(weak)}")
        print("  " + "─" * 60)
        for r in weak:
            s = r["scores"]
            print(f"\n  {r['id']} — {r['question']}")
            print(f"  Overall : {s['overall']:.2f}   Reasoning : {s.get('reasoning','N/A')}")
            print(f"  Answer  : {r['generated_answer'][:200]}...")

    # ── Strong answers ───────────────────────────────────────────
    strong = [r for r in results if "scores" in r and r["scores"].get("overall", 0) >= 8]
    if strong:
        print(f"\n  STRONG ANSWERS  (overall ≥ 8.0) — {len(strong)}")
        print("  " + "─" * 60)
        for r in strong:
            print(f"  {r['id']} ({r['scores']['overall']:.2f}) — {r['question']}")

    # ── Recommendations ──────────────────────────────────────────
    print("\n  RECOMMENDATIONS")
    print("  " + "─" * 60)

    recs = []

    if (summary.get("hallucination_rate") or 0) > 0.2:
        recs.append("Hallucination rate > 20 % — tighten system prompt or lower temperature.")

    if (summary.get("hit_rate") or 1) < 0.8:
        recs.append("Hit rate < 80 % — increase top_k or improve embedding quality.")

    if (summary.get("semantic_similarity") or 1) < 0.7:
        recs.append("Semantic similarity is low — answers drift from ground truth; "
                    "check chunking or max_context_chars in PromptBuilder.")

    if (summary.get("faithfulness") or 10) < 7:
        recs.append("Faithfulness < 7 — model is adding unverified claims; "
                    "strengthen the 'only use context' instruction in the system prompt.")

    if (summary.get("citation_accuracy") or 10) < 7:
        recs.append("Citation accuracy < 7 — relevant pages are not being retrieved. "
                    "Try increasing top_k or refining chunk metadata page tracking.")

    if (summary.get("completeness") or 10) < 7:
        recs.append("Completeness is low — try increasing max_context_chars or top_k.")

    if (summary.get("numerical_f1") or 1) < 0.7:
        recs.append("Numerical F1 < 0.7 — numbers from the document are being missed or "
                    "wrong; consider a table-aware extraction step.")

    if not recs:
        recs.append("All metrics are healthy. Consider testing with harder questions "
                    "or a different document section.")

    for i, rec in enumerate(recs, 1):
        print(f"  {i}. {rec}")

    print("\n" + "=" * 72)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Print a human-readable RAG evaluation report"
    )
    parser.add_argument(
        "--file", type=str, default=None,
        help="Path to evaluation JSON file (default: latest result)"
    )
    args = parser.parse_args()

    result_path = Path(args.file) if args.file else load_latest()

    print(f"Loading: {result_path}")

    with open(result_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print_report(data)
