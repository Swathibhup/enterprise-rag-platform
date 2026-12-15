"""
Indexing pipeline — one entry point for every file type (Steps 6-10)
====================================================================

    index_file("data/invoices.xlsx")

  6  Data collection     PDF -> 7-stage extraction | other types -> loaders
  7  Quality & cleaning  TextCleaner (+ DataFrameCleaner inside the loaders)
  8  Storage formats     data/processed/<doc>/ text.json + text.toon,
                         images.json, tables/*.json|.toon, quality_report.json
  9  Chunking            fixed | recursive | semantic | graph
 10  Embedding + index   OpenAI embeddings -> FAISS, normal / incremental
  +  Dashboard           data/dashboards/<doc>.json for the web UI
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

from src.utils.config import cfg, resolve_path
from src.utils.helpers import file_md5, load_json, safe_stem, save_json


@contextmanager
def _no_stage(_label: str):
    yield


def dashboard_path(document: str) -> Path:
    return resolve_path("pipeline.paths.dashboards", "data/dashboards") / f"{safe_stem(document)}.json"


def processed_dir(document: str) -> Path:
    return resolve_path("pipeline.paths.processed", "data/processed") / safe_stem(document)


# The PDF extraction stages write to shared folders (overwritten per PDF);
# this marker records which document they currently belong to.
_PDF_OWNER_MARKER = Path("data/intermediate/_document.txt")
_PDF_SHARED_DIRS = [Path("data/intermediate"), Path("data/extracted_tables"),
                    Path("data/extracted_figures"), Path("data/extracted_charts")]
_QUERY_ARTIFACTS = [Path("data/prompts/latest_prompt.txt"), Path("data/answers/latest_answer.txt"),
                    Path("data/answers/final_response.txt")]


def purge_derived_data(document: str) -> list[str]:
    """
    Remove every derived copy of a document except the vectors (IndexManager.remove
    handles those): dashboard, JSON/TOON outputs, PDF intermediates, the latest
    chunk dump, and the last saved prompt / answers (which may quote it).
    Returns the paths that were removed.
    """
    import shutil

    removed: list[str] = []

    def _rm(p: Path):
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
            removed.append(str(p))
        elif p.exists():
            p.unlink(missing_ok=True)
            removed.append(str(p))

    _rm(dashboard_path(document))
    _rm(processed_dir(document))

    if _PDF_OWNER_MARKER.exists() and _PDF_OWNER_MARKER.read_text(encoding="utf-8").strip() == document:
        for d in _PDF_SHARED_DIRS:
            _rm(d)

    latest_chunks = resolve_path("pipeline.paths.final_output", "data/final_output") / "document_chunks.json"
    chunks = load_json(latest_chunks, []) or []
    if chunks and all(c.get("document") in (document, None) for c in chunks):
        _rm(latest_chunks)

    # Last prompt / answers can contain retrieved text from any document
    for p in _QUERY_ARTIFACTS:
        _rm(p)
    return removed


def mask_pii_in_content(elements: list[dict], tables: list[dict]) -> tuple[list[dict], list[dict], dict]:
    """Replace emails, phone numbers, ID numbers, cards, keys ... with [TYPE] placeholders."""
    from src.guardrails.pii import detect_and_mask

    counts: dict[str, int] = {}

    def _mask(text):
        if not isinstance(text, str) or not text:
            return text
        res = detect_and_mask(text)
        for k, v in res.found.items():
            counts[k] = counts.get(k, 0) + v
        return res.text

    for e in elements:
        for key in ("meaning", "text", "content"):
            if key in e:
                e[key] = _mask(e[key])
    for t in tables:
        t["headers"] = [_mask(h) for h in t.get("headers") or []]
        t["rows"] = [[_mask(c) for c in row] for row in t.get("rows") or []]
        for key in ("meaning", "text", "caption"):
            if key in t:
                t[key] = _mask(t[key])
    return elements, tables, counts


def index_file_isolated(path: str, display_name: str, force: bool = False, owner: dict | None = None) -> dict:
    """Entry point for the sandboxed worker process (log output stays in the worker)."""
    return index_file(path, display_name=display_name, force=force, owner=owner)


def _default_embed(texts: list[str]) -> list[list[float]]:
    from src.retrieval.embedding_generator import EmbeddingGenerator
    return EmbeddingGenerator(model_name=cfg("models.embedding.model", "text-embedding-3-small")) \
        .generate_embeddings_batch(texts)


def save_structured_outputs(document: str, elements: list[dict], tables: list[dict],
                            images: list[dict], quality: dict) -> Path:
    """Step 8 — JSON (key/value) + TOON (token-efficient) copies of what was extracted."""
    from src.utils.toon import compare_token_usage, save_toon

    out = processed_dir(document)
    save_json_on = cfg("pipeline.storage.save_json", True)
    save_toon_on = cfg("pipeline.storage.save_toon", True)

    text_records = [{"page": e.get("page"), "source": e.get("source"), "text": e.get("meaning")}
                    for e in elements]
    if save_json_on:
        save_json(text_records, out / "text.json")
        save_json(images, out / "images.json")
        for t in tables:
            save_json(t, out / "tables" / f"{safe_stem(str(t.get('table_id', 'table')))}.json")
    if save_toon_on:
        save_toon({"text": text_records}, out / "text.toon")
        if images:
            save_toon({"images": images}, out / "images.toon")
        for t in tables:
            rows = [dict(zip(t.get("headers") or [f"c{i}" for i in range(len(r))], r))
                    for r in t.get("rows", []) if len(r) == len(t.get("headers") or r)]
            save_toon({"table_id": t.get("table_id"), "page": t.get("page"), "rows": rows},
                      out / "tables" / f"{safe_stem(str(t.get('table_id', 'table')))}.toon")

    quality = {**quality, "token_usage_json_vs_toon": compare_token_usage({"text": text_records[:500]})}
    save_json(quality, out / "quality_report.json")
    return out


def index_file(
    path: str | Path,
    display_name: str | None = None,
    force: bool = False,
    strategy: str | None = None,
    stage: Callable = _no_stage,
    log: Callable = print,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    manager=None,
    owner: dict | None = None,
) -> dict:
    from src.data_quality.cleaner import TextCleaner
    from src.ingestion.loaders import SUPPORTED_EXT, data_category, load_file
    from src.retrieval.index_manager import IndexManager

    t0 = time.time()
    path = Path(path)
    document = display_name or path.name
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXT:
        raise ValueError(f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXT))}")

    manager = manager or IndexManager()
    file_hash = file_md5(path)
    category = data_category(path)

    if not force and manager.is_up_to_date(document, file_hash):
        log(f"\n  Skipping indexing — '{document}' unchanged (MD5 {file_hash[:8]}...)")
        return {"status": "skipped", "document": document, "category": category,
                "dashboard": load_json(dashboard_path(document))}

    # ---------------- Step 6: data collection ----------------
    stats: dict = {}
    tables: list[dict] = []
    images: list[dict] = []
    dataframes: dict = {}
    loader_quality: dict = {}

    if category == "pdf":
        from src.pipeline.pdf_pipeline import run_pdf_extraction
        elements, stats = run_pdf_extraction(path, stage=stage, log=log)
        extras = stats.pop("_extras", {})
        tables, images = extras.get("tables", []), extras.get("images", [])
        _PDF_OWNER_MARKER.parent.mkdir(parents=True, exist_ok=True)
        _PDF_OWNER_MARKER.write_text(document, encoding="utf-8")
        for e in elements:
            e["document"] = document
    else:
        log(f"\n[Collect] Loading {category} file ({ext})...")
        with stage("Data collection"):
            loaded = load_file(path, display_name=document)
        elements, tables, images = loaded.elements, loaded.tables, loaded.images
        dataframes, loader_quality = loaded.dataframes, loaded.quality
        stats = {"pages": max((e.get("page") or 1 for e in elements), default=0), "kind": loaded.kind}
    log(f"  Collected {len(elements)} elements")

    # ---------------- Step 7: quality + cleaning ----------------
    log("\n[Quality] Checking data quality and cleaning...")
    with stage("Data quality + cleaning"):
        elements, text_quality = TextCleaner().clean(elements)
    quality = {"text": text_quality, **({"tables": loader_quality} if loader_quality else {})}
    log(f"  Kept {text_quality['output']}/{text_quality['input']} elements "
        f"({text_quality['kept_pct']}%)")

    # ---------------- Security: PII minimisation (finding 7) ----------------
    # Mask personal data BEFORE anything is written to disk, embedded or sent
    # to an LLM (semantic chunking, embeddings, answer prompts).
    if cfg("security.privacy.mask_pii_before_llm", True):
        with stage("PII masking"):
            elements, tables, pii_counts = mask_pii_in_content(elements, tables)
        quality["pii_masked"] = pii_counts
        if pii_counts:
            log(f"  Masked personal data: {pii_counts}")

    # ---------------- Step 8: JSON / TOON storage ----------------
    with stage("Save JSON + TOON"):
        out_dir = save_structured_outputs(document, elements, tables, images, quality)
    log(f"  Saved JSON + TOON outputs -> {out_dir}")

    # ---------------- Step 9: chunking ----------------
    if strategy is None:
        strategy = cfg("pipeline.chunking.structured_strategy", "recursive") if dataframes \
            else cfg("pipeline.chunking.strategy", "semantic")
    log(f"\n[Chunking] Strategy: {strategy}")
    with stage(f"Chunking ({strategy})"):
        from src.chunking.strategies import chunk_elements
        chunks = chunk_elements(elements, strategy=strategy)
    for c in chunks:
        c["document"] = document

    # ---------------- Security: indirect prompt injection (finding 4) ----------------
    if cfg("security.documents.neutralize_injections", True):
        from src.security.injection import neutralize
        flagged = 0
        for c in chunks:
            c["content"], flags = neutralize(c.get("content", ""))
            if flags:
                c["injection_flags"] = flags
                flagged += 1
        quality["injection_chunks_neutralized"] = flagged
        if flagged:
            log(f"  WARNING: removed instruction-like text from {flagged} chunk(s)")

    save_json(chunks, out_dir / "chunks.json")
    save_json(chunks, resolve_path("pipeline.paths.final_output", "data/final_output") / "document_chunks.json")
    log(f"  Created {len(chunks)} chunks")

    if not chunks:
        raise ValueError(f"No indexable content found in '{document}'.")

    # ---------------- Step 10: embeddings + vector index ----------------
    log(f"\n[Embedding] {len(chunks)} chunks -> {cfg('models.embedding.model', 'text-embedding-3-small')}")
    with stage("Embedding generation"):
        embeddings = (embed_fn or _default_embed)([c["content"] for c in chunks])
    with stage("Vector index (FAISS)"):
        index_stats = manager.upsert(document, file_hash, chunks, embeddings,
                                     info={"category": category, "pages": stats.get("pages"),
                                           "strategy": strategy, **(owner or {})})
    log(f"  Index: {index_stats['mode']} -> {index_stats['total_vectors']} vectors total")

    # ---------------- Dashboard ----------------
    with stage("Dashboard"):
        from src.dashboard.profiler import profile_dataframe, profile_document
        if dataframes:
            views = [profile_dataframe(df, loader_quality.get(sheet, {}), sheet)
                     for sheet, df in dataframes.items()]
        else:
            views = [profile_document(elements, chunks, stats, text_quality)]
        dashboard = {"document": document, "category": category, "views": views}
        save_json(dashboard, dashboard_path(document))

    return {
        "status": "indexed",
        "document": document,
        "category": category,
        "strategy": strategy,
        "pages": int(stats.get("pages") or 0),
        "chunks": len(chunks),
        "figures": int(stats.get("figures", len(images))),
        "charts": int(stats.get("charts", 0)),
        "tables": len(tables),
        "index": index_stats,
        "quality": quality,
        "elapsed_sec": round(time.time() - t0, 2),
        "dashboard": dashboard,
    }
