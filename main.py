# CLI entry point
#
#   python main.py index --file "data/sample.pdf"
#   python main.py index --file data/invoices.csv --strategy recursive
#   python main.py query --question "What are the long term care benefits?"
#   python main.py query --question "Explain the premium" --style layman --mode hybrid
#   python main.py documents

import argparse #aka command line argument
import sys # defining the system variable
import time
from contextlib import contextmanager
from dataclasses import dataclass, field # automatically creates init, repr,eq
from pathlib import Path # to specify the path

from dotenv import load_dotenv

load_dotenv(override=True)


# ============================================================
# TOKEN + COST TRACKER
# ============================================================

# Prices per 1 million tokens (USD, mid-2025)
_PRICES = {
    "gpt-4o":            {"input": 2.50,  "output": 10.00},
    "gpt-4o-2024-08-06": {"input": 2.50,  "output": 10.00},
    "gpt-4o-mini":       {"input": 0.15,  "output": 0.60},
    "text-embedding-3-small": {"input": 0.02, "output": 0.0},
    "text-embedding-3-large": {"input": 0.13, "output": 0.0},
}



def _price(model: str, kind: str) -> float: #Type hinting
    for key in _PRICES:
        if key in model:
            return _PRICES[key].get(kind, 0.0)
    return 0.0


@dataclass
class _CallRecord:
    model:         str
    input_tokens:  int
    output_tokens: int
    cost_usd:      float
    call_type:     str   # "chat" | "embed"


@dataclass
class _StageRecord:
    label:   str
    elapsed: float


@dataclass
class TokenTracker:
    """
    Context manager that monkey-patches the OpenAI SDK to intercept every
    chat.completions.create and embeddings.create call made anywhere in the
    process, accumulates token counts, and prints a cost + latency breakdown on exit.
    """
    _records:       list  = field(default_factory=list)
    _stage_records: list  = field(default_factory=list)
    _t_start:       float = field(default_factory=time.time)
    _orig_chat:  object = None
    _orig_embed: object = None

    def __enter__(self):
        self._t_start = time.time()
        self._records = []

        import openai.resources.chat.completions as _cc
        import openai.resources.embeddings as _em

        orig_chat  = _cc.Completions.create
        orig_embed = _em.Embeddings.create
        tracker    = self

# this is for output
        def _chat_create(self_client, *args, **kwargs):
            resp = orig_chat(self_client, *args, **kwargs)
            if getattr(resp, "usage", None):
                model = kwargs.get("model", getattr(resp, "model", "unknown"))
                inp   = resp.usage.prompt_tokens
                out   = resp.usage.completion_tokens
                cost  = (inp / 1e6 * _price(model, "input") +
                         out / 1e6 * _price(model, "output"))
                tracker._records.append(_CallRecord(model, inp, out, cost, "chat"))
            return resp



# this is for input
        def _embed_create(self_client, *args, **kwargs):
            resp = orig_embed(self_client, *args, **kwargs)
            if getattr(resp, "usage", None):
                model = kwargs.get("model", "embedding")
                inp   = resp.usage.total_tokens
                cost  = inp / 1e6 * _price(model, "input")
                tracker._records.append(_CallRecord(model, inp, 0, cost, "embed"))
            return resp

        _cc.Completions.create  = _chat_create
        _em.Embeddings.create   = _embed_create
        self._orig_chat  = orig_chat
        self._orig_embed = orig_embed
        return self

    def __exit__(self, *_):
        import openai.resources.chat.completions as _cc
        import openai.resources.embeddings as _em
        _cc.Completions.create = self._orig_chat
        _em.Embeddings.create  = self._orig_embed

    # ── Aggregation helpers ──────────────────────────────────

    @property
    def total_input_tokens(self) -> int:
        return sum(r.input_tokens for r in self._records)

    @property
    def total_output_tokens(self) -> int:
        return sum(r.output_tokens for r in self._records)

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_output_tokens

    @property
    def total_cost(self) -> float:
        return sum(r.cost_usd for r in self._records)

    @property
    def elapsed(self) -> float:
        return time.time() - self._t_start

    # ── Stage timer ──────────────────────────────────────────

    @contextmanager
    def stage(self, label: str):
        """Time a named pipeline stage and record it for the summary."""
        t = time.time()
        yield
        self._stage_records.append(_StageRecord(label, round(time.time() - t, 2)))

    # ── Pretty-print ─────────────────────────────────────────

    def print_summary(self, title: str = "API USAGE SUMMARY"):
        W = 72
        print("\n" + "=" * W)
        print(f"  {title}")
        print("=" * W)

        total_elapsed = self.elapsed

        # ── Stage latency breakdown ───────────────────────────
        if self._stage_records:
            print(f"\n  STAGE LATENCY BREAKDOWN")
            print("  " + "─" * (W - 2))
            max_t = max(s.elapsed for s in self._stage_records) or 1.0
            for s in self._stage_records:
                bar_len  = int(s.elapsed / max_t * 20)
                bar      = "█" * bar_len + "░" * (20 - bar_len)
                pct      = s.elapsed / total_elapsed * 100
                print(f"  {s.label:<38}  {bar}  {s.elapsed:>6.2f}s  ({pct:>4.1f}%)")
            print("  " + "─" * (W - 2))
            api_overhead = total_elapsed - sum(s.elapsed for s in self._stage_records)
            print(f"  {'Other (load / overhead)':<38}  {'':22}  {api_overhead:>6.2f}s")
            print(f"  {'Total wall-clock':<38}  {'':22}  {total_elapsed:>6.2f}s")
            print()

        # ── Per-model API cost breakdown ──────────────────────
        from collections import defaultdict
        by_model: dict[str, dict] = defaultdict(lambda: {"calls": 0, "input": 0, "output": 0, "cost": 0.0})
        for r in self._records:
            bm = by_model[r.model]
            bm["calls"]  += 1
            bm["input"]  += r.input_tokens
            bm["output"] += r.output_tokens
            bm["cost"]   += r.cost_usd

        print(f"  API COST BREAKDOWN")
        print("  " + "─" * (W - 2))
        print(f"  {'Model':<32} {'Calls':>5}  {'Input tok':>10}  {'Output tok':>10}  {'Cost (USD)':>11}")
        print("  " + "─" * (W - 2))
        for model, d in sorted(by_model.items()):
            print(f"  {model:<32} {d['calls']:>5}  {d['input']:>10,}  {d['output']:>10,}  ${d['cost']:>10.6f}")

        print("  " + "─" * (W - 2))
        print(f"  {'TOTAL':<32} {len(self._records):>5}  "
              f"{self.total_input_tokens:>10,}  "
              f"{self.total_output_tokens:>10,}  "
              f"${self.total_cost:>10.6f}")
        print()

        # ── Token type breakdown ──────────────────────────────
        chat_in  = sum(r.input_tokens  for r in self._records if r.call_type == "chat")
        chat_out = sum(r.output_tokens for r in self._records if r.call_type == "chat")
        emb_tok  = sum(r.input_tokens  for r in self._records if r.call_type == "embed")

        print(f"  TOKEN BREAKDOWN")
        print("  " + "─" * (W - 2))
        print(f"    Chat  —  prompt tokens    : {chat_in:>10,}")
        print(f"    Chat  —  completion tokens : {chat_out:>10,}")
        print(f"    Embed —  total tokens      : {emb_tok:>10,}")
        print(f"    Grand total                : {self.total_tokens:>10,}")
        print()
        print(f"  Estimated total cost  :  ${self.total_cost:.6f}  (≈ ${self.total_cost:.4f})")
        print("=" * W)



# ============================================================
# INDEXING PIPELINE  (Steps 6 – 10)
# ============================================================

def run_indexing(file_path: str, force: bool = False, strategy: str | None = None):
    """
    Index any supported file (PDF, CSV, Excel, Parquet, JSON, XML, HTML, TXT,
    DOCX, images, audio, video).  Unchanged files are skipped (MD5 registry);
    new / changed files are added to the existing index incrementally.
    """
    from src.pipeline.indexing_pipeline import index_file

    path = Path(file_path)
    if not path.exists():
        print(f"ERROR: file not found: {path}")
        sys.exit(1)

    print("\n" + "=" * 70)
    print("INDEXING PIPELINE")
    print("=" * 70)
    print(f"Document : {path.name}")

    tracker = TokenTracker()
    with tracker:
        report = index_file(path, force=force, strategy=strategy, stage=tracker.stage)

    if report["status"] == "skipped":
        print("  (use --force to re-index)\n")
        return report

    print("\n" + "=" * 70)
    print("INDEXING COMPLETE")
    print(f"  Category         : {report['category']}")
    print(f"  Pages / sections : {report['pages']}")
    print(f"  Tables           : {report['tables']}")
    print(f"  Figures          : {report['figures']}")
    print(f"  Charts           : {report['charts']}")
    print(f"  Chunk strategy   : {report['strategy']}")
    print(f"  Chunks created   : {report['chunks']}")
    print(f"  Index update     : {report['index']['mode']}  "
          f"({report['index']['total_vectors']} vectors in FAISS)")
    print("=" * 70)

    tracker.print_summary("INDEXING — API USAGE & COST")
    return report


# ============================================================
# QUERY PIPELINE  (Steps 11 – 19)
# ============================================================

def run_query(question: str, top_k: int = 5, mode: str | None = None, style: str | None = None,
              no_judge: bool = False, document: str | None = None, page: int | None = None):

    from src.answering.response_formatter import ResponseFormatter
    from src.pipeline.query_pipeline import QueryPipeline

    print("\n" + "=" * 70)
    print("QUERY PIPELINE")
    print("=" * 70)
    print(f"Question : {question}")

    pipeline = QueryPipeline()
    if not pipeline.index_ready:
        print("\nERROR: FAISS index not found."
              "\nRun indexing first:  python main.py index --file <path>")
        sys.exit(1)

    filters = {"document": document, "page": page}

    tracker = TokenTracker()
    with tracker:
        result = pipeline.run(question, top_k=top_k, mode=mode, filters=filters, style=style,
                              use_judge=False if no_judge else None, stage=tracker.stage)

    if result.blocked:
        print("\n  BLOCKED by input guardrail:", result.guardrails["input"]["reason"])
        print("\n" + result.answer)
        return result

    citations = [{"chunk_id": s["chunk_id"], "pages": s["pages"],
                  "source": f"{s['source_type']} — {s.get('document') or ''}".strip(" —")}
                 for s in result.sources]
    formatter = ResponseFormatter()
    final_response = formatter.format_response(result.answer, citations)
    formatter.save_response(final_response, "data/answers/final_response.txt")

    print("\n" + "=" * 70)
    print(final_response)
    print("=" * 70)

    pii_in = result.guardrails.get("input", {}).get("pii_masked")
    pii_out = (result.guardrails.get("output") or {}).get("pii_masked")
    if pii_in:
        print(f"  Input PII masked  : {pii_in}")
    if pii_out:
        print(f"  Output PII masked : {pii_out}")
    if result.judge:
        j = result.judge
        print(f"  LLM judge         : {j['verdict']} (overall {j['overall']}/10, attempts {j['attempts']})")
        if j.get("issues"):
            print(f"  Judge notes       : {'; '.join(j['issues'])}")
    print(f"  Retrieval mode    : {result.retrieval_mode}")
    print(f"  Latency           : {result.latency_ms:.0f} ms")

    tracker.print_summary("QUERY — API USAGE & COST")
    return result


# ============================================================
# ENTRY POINT
# ============================================================

def main():

    parser = argparse.ArgumentParser(description="RAG Pipeline for Document & Data Intelligence")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ---- index command ----
    index_parser = subparsers.add_parser("index", help="Process a file and add it to the FAISS index")
    src = index_parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--file", help="Path to any supported file (pdf, csv, xlsx, json, txt, png, mp3, mp4, ...)")
    src.add_argument("--pdf", help="Path to a PDF file (kept for backwards compatibility)")
    index_parser.add_argument("--force", action="store_true", help="Re-index even if the file is unchanged")
    index_parser.add_argument("--strategy", choices=["fixed", "recursive", "semantic", "graph"],
                              help="Chunking strategy (default from configs/pipeline.yaml)")

    # ---- query command ----
    query_parser = subparsers.add_parser("query", help="Ask a question about the indexed documents")
    query_parser.add_argument("--question", required=True, help="The question to ask")
    query_parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to use (default: 5)")
    query_parser.add_argument("--mode", choices=["keyword", "semantic", "hybrid"],
                              help="Retrieval strategy (default: hybrid)")
    query_parser.add_argument("--style", choices=["default", "layman"], help="Answer style")
    query_parser.add_argument("--document", help="Only search this document (metadata filter)")
    query_parser.add_argument("--page", type=int, help="Only search this page (metadata filter)")
    query_parser.add_argument("--no-judge", action="store_true", help="Skip the LLM-as-a-judge check")

    # ---- documents command ----
    subparsers.add_parser("documents", help="List indexed documents")

    args = parser.parse_args()

    if args.command == "index":
        run_indexing(args.file or args.pdf, force=args.force, strategy=args.strategy)

    elif args.command == "query":
        run_query(args.question, args.top_k, mode=args.mode, style=args.style,
                  no_judge=args.no_judge, document=args.document, page=args.page)

    elif args.command == "documents":
        from src.retrieval.index_manager import IndexManager
        docs = IndexManager().documents()
        if not docs:
            print("No documents indexed yet.")
        for name, info in docs.items():
            print(f"- {name}: {info.get('chunks')} chunks, indexed {info.get('indexed_at', 'n/a')}")


if __name__ == "__main__":
    main()
