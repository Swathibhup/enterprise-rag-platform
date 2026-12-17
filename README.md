# Document Intelligence RAG Pipeline

[![tests](https://github.com/Swathibhup/enterprise-rag-platform/actions/workflows/tests.yml/badge.svg)](https://github.com/Swathibhup/enterprise-rag-platform/actions/workflows/tests.yml)

A production-grade Retrieval-Augmented Generation (RAG) system that ingests PDFs and multi-format business documents and answers natural language questions with cited, grounded answers.

**Highlights:** hybrid retrieval (FAISS + BM25 + CrossEncoder reranking) · table, figure and chart understanding (Table Transformer, GPT-4o vision, Whisper) · LLM-as-a-judge with guardrails and a red-team suite · 11-metric evaluation · FastAPI with auth, rate limits and audit logs · AWS CloudFormation deployment · 107 offline pytest tests (171 cases) run in GitHub Actions CI.

---

## Table of Contents

1. [What This Project Does](#what-this-project-does)
2. [High-Level Architecture](#high-level-architecture)
3. [Project Structure](#project-structure)
4. [Pipeline Walkthrough — Indexing (Stages 1–10)](#pipeline-walkthrough--indexing-stages-110)
5. [Pipeline Walkthrough — Query (Stages 11–16)](#pipeline-walkthrough--query-stages-1116)
6. [FastAPI Backend](#fastapi-backend)
7. [Evaluation Suite](#evaluation-suite)
8. [Key Design Decisions](#key-design-decisions)
9. [Cost & Latency Tracking](#cost--latency-tracking)
10. [Setup & Usage](#setup--usage)

---

## What This Project Does

You upload **any data file** — PDF, CSV, Excel, Parquet, JSON, XML, HTML, TXT, DOCX, images, audio or video. It extracts and cleans the content, **builds a dashboard automatically**, indexes it in a vector database, and answers any question you ask — safely (guardrails), verified (LLM judge), and citing exactly which document and page the answer came from.

Planning documents (problem statement, feasibility, architecture, tech stack, SLA, SOW): [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md).

---

## Workflow coverage (steps 1–23)

| # | Step | Where |
|---|------|-------|
| 1–5 | Problem, feasibility, PoC (architecture + tech stack), SLA, SOW | [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md) |
| 6 | Data collection — structured / semi-structured / unstructured | `src/ingestion/loaders.py`, `src/pipeline/pdf_pipeline.py` |
| 7 | Quality checks + cleaning | `src/data_quality/cleaner.py` → `data/processed/<doc>/quality_report.json` |
| 8 | JSON + TOON storage (text, images, tables folder) | `src/utils/toon.py`, `src/pipeline/indexing_pipeline.py` → `data/processed/<doc>/` |
| 9 | Chunking — fixed, recursive (overlap), semantic, graph; token-overflow guard | `src/chunking/strategies.py`, `src/utils/tokens.py` |
| 10 | Embeddings + FAISS, normal vs incremental indexing | `src/retrieval/index_manager.py` |
| 11 | User question | CLI / API / web UI |
| 12 | Input guardrail — block malicious, mask PII | `src/guardrails/input_guard.py`, `pii.py` |
| 13 | Query ↔ document similarity | `src/retrieval/retriever.py` |
| 14 | Metadata filter → keyword / semantic / **hybrid** → top-k → reranker | `src/retrieval/hybrid_retriever.py`, `bm25.py`, `metadata_filter.py`, `reranker.py` |
| 15 | Augmentation — model names + prompt templates (default / layman, text / TOON) | `configs/*.yaml`, `src/answering/prompt_builder.py` |
| 16 | Output guardrail — PII + tonality | `src/guardrails/output_guard.py` |
| 17 | Answer with citations | `src/answering/citation_builder.py` |
| 18–19 | LLM-as-a-judge, regenerate → best final answer | `src/answering/llm_judge.py`, `src/pipeline/query_pipeline.py` |
| 20 | Evaluate the RAG app | `evaluation/evaluate.py` |
| 21 | API + web application + dashboard | `backend/app.py`, `frontend/index.html`, `src/dashboard/profiler.py` |
| 22 | pytest + Postman | `tests/`, `tests/postman_collection.json` |
| 23 | Docker | `Dockerfile`, `docker-compose.yml` |

---

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         INPUT                                   │
│                      PDF Document                               │
└────────────────────────────┬────────────────────────────────────┘
                             │
                    ┌────────▼─────────┐
                    │ INDEXING PIPELINE │  (run once, cached by MD5)
                    │   Stages 1 – 10  │
                    └────────┬─────────┘
                             │
          ┌──────────────────▼──────────────────┐
          │           VECTOR STORE               │
          │  FAISS IndexFlatIP  +  metadata.json │
          └──────────────────┬──────────────────┘
                             │
                    ┌────────▼─────────┐
                    │  QUERY PIPELINE  │  (per question)
                    │  Stages 11 – 16  │
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
                    │   FINAL ANSWER   │
                    │  + page citations│
                    └──────────────────┘
```

---

## Project Structure

```
project/
│
├── main.py                          # CLI entry point (index + query)
│
├── backend/
│   └── app.py                       # FastAPI server with SSE streaming
│
├── src/
│   ├── page_classifier/
│   │   └── classifier.py            # Stage 1  — classifies each page type
│   │
│   ├── layout_detector/
│   │   ├── detector.py              # Stage 2  — detects text/table/figure regions
│   │   └── schemas.py               # Layout dataclasses
│   │
│   ├── table_detector/
│   │   ├── table_transformer.py     # Stage 3a — bordered table detection
│   │   ├── borderless_detector.py   # Stage 3b — borderless table detection
│   │   └── table_parser.py          # Table content extraction
│   │
│   ├── figure_detector/
│   │   ├── figure_cropper.py        # Stage 4a — crops figure images from pages
│   │   └── figure_extractor.py      # Figure region extraction helper
│   │
│   ├── figure_understanding/
│   │   ├── image_captioning.py      # Stage 4b — GPT-4o vision (async concurrent)
│   │   └── semantic_summary.py      # Stage 5  — passes caption through as-is
│   │
│   ├── chart_understanding/
│   │   ├── chart_detector.py        # Stage 6a — detects chart regions
│   │   └── chart_interpreter.py     # Stage 6b — interprets chart content
│   │
│   ├── semantic_layer/
│   │   ├── meaning_generator.py     # Stage 7  — merges all sources into meanings
│   │   ├── chunk_generator.py       # Stage 8  — LLM topic inference + chunking
│   │   └── metadata_builder.py      # Attaches page/type metadata to chunks
│   │
│   ├── retrieval/
│   │   ├── embedding_generator.py   # Stage 9  — batch embeddings (OpenAI)
│   │   ├── vector_store.py          # Stage 10 — builds & saves FAISS index
│   │   ├── retriever.py             # Stage 11 — FAISS search
│   │   ├── reranker.py              # Stage 12 — CrossEncoder reranking
│   │   └── metadata_filter.py       # Stage 13 — chunk stats / filtering
│   │
│   ├── answering/
│   │   ├── prompt_builder.py        # Stage 14 — builds LLM prompt from context
│   │   ├── answer_generator.py      # Stage 15 — gpt-4o-mini answer + streaming
│   │   ├── citation_builder.py      # Stage 16 — extracts page citations
│   │   └── response_formatter.py    # Stage 16 — formats final response
│   │
│   ├── ocr_engine/                  # OCR fallback engines (Docling, PaddleOCR, Surya)
│   ├── merger/                      # Unified merger for multi-source content
│   └── utils/                       # Config, logging, helpers
│
├── evaluation/
│   ├── evaluate.py                  # 11-metric evaluation suite (parallel)
│   ├── report.py                    # Prints evaluation report from results JSON
│   ├── red_team.py / attack_cases.yaml  # Guardrail red-team corpus
│   └── test_dataset.example.json    # Format for your ground-truth Q&A pairs
│
├── data/                            # All intermediate + final outputs (git-ignored)
│   ├── intermediate/                # Per-stage JSON outputs
│   ├── extracted_tables/
│   ├── extracted_figures/
│   ├── extracted_charts/
│   ├── final_output/                # FAISS index, metadata, chunks, embeddings
│   ├── prompts/
│   └── answers/
│
└── pyproject.toml                   # Dependencies (uv)
```

---

## Pipeline Walkthrough — Indexing (Stages 1–10)

This runs once per document and is **skipped automatically** if the PDF has not changed (MD5 hash guard).

---

### Stage 1 — Page Classification
**File:** `src/page_classifier/classifier.py`

Reads the PDF and classifies every page into a type (text-heavy, table-heavy, figure-heavy, cover, etc.). This lets downstream stages apply the right extraction strategy per page instead of treating all pages the same.

```
PDF → [PageClassifier] → page_classification.json
```

---

### Stage 2 — Layout Detection
**File:** `src/layout_detector/detector.py`

Runs a layout analysis model over each page to detect bounding boxes for every element: paragraphs, headings, tables, figures, captions, headers/footers. The result is a structured representation of where each piece of content lives on each page.

```
PDF → [LayoutDetector] → layout_detection.json
                          (pages → elements → {type, bbox, text})
```

---

### Stage 3 — Table Detection (Parallel)
**Files:** `src/table_detector/table_transformer.py` + `borderless_detector.py`

Two detectors run **in parallel** (ThreadPoolExecutor):

| Sub-stage | What it detects |
|-----------|----------------|
| **3a** `TableTransformerDetector` | Bordered tables with visible grid lines |
| **3b** `BorderlessTableDetector` | Column-aligned text that forms implicit tables |

```
PDF → [3a + 3b in parallel] → tables.json + borderless_tables.json
```

---

### Stage 4a — Figure Cropping
**File:** `src/figure_detector/figure_cropper.py`

Uses the layout bounding boxes from Stage 2 to crop each detected figure region out of the PDF pages and save them as image files (PNG). These images are used in Stage 4b for vision captioning.

```
PDF + layout_detection.json → [FigureCropper] → data/extracted_figures/*.png
                                                  figures.json
```

---

### Stage 4b + 6a — Figure Captioning & Chart Detection (Parallel)
**Files:** `src/figure_understanding/image_captioning.py` + `src/chart_understanding/chart_detector.py`

Two independent tasks run **in parallel** (ThreadPoolExecutor):

**4b — Image Captioning** (`ImageCaptioning`)
- Sends every figure to **GPT-4o vision** concurrently using `AsyncOpenAI` + `asyncio.gather`
- Chooses `"high"` detail for images >= 300×300 px (charts with data labels), `"low"` for icons
- 10 figures that would take 10–20s sequentially complete in ~1–2s total

**6a — Chart Detection** (`ChartDetector`)
- Scans layout output to identify chart/graph regions specifically
- Saves cropped chart images for interpretation in Stage 6b

```
figures.json ──────→ [ImageCaptioning async] → image_captions.json  ┐ parallel
PDF + layout ──────→ [ChartDetector]         → charts.json          ┘
```

---

### Stage 5 — Figure Semantic Summary
**File:** `src/figure_understanding/semantic_summary.py`

Passes the GPT-4o captions through as the semantic representation of each figure. Since GPT-4o vision already produces rich, document-aware descriptions, no further summarization is needed.

```
image_captions.json → [SemanticSummary] → figure_semantics.json
```

---

### Stage 6b — Chart Interpretation
**File:** `src/chart_understanding/chart_interpreter.py`

Interprets each detected chart — extracts what the chart is showing, its axes, trends, and key data points. Produces a text description that can be embedded and retrieved like any other chunk.

```
charts.json → [ChartInterpreter] → chart_meanings.json
```

---

### Stage 7 — Meaning Generation
**File:** `src/semantic_layer/meaning_generator.py`

Merges all content sources — layout text, figure semantics, chart meanings — into a single unified list of "semantic meanings". Each item has a page number, content type, and cleaned text. This is the single source of truth that feeds chunking.

```
layout_detection.json  ┐
figure_semantics.json  ├→ [MeaningGenerator] → semantic_meanings.json
chart_meanings.json    ┘
```

---

### Stage 8 — Semantic Chunking
**File:** `src/semantic_layer/chunk_generator.py`

Three-step process:

1. **Topic inference** — one `gpt-4o-mini` call on a sample of the document infers topic labels (e.g. `death_benefit`, `long_term_care`, `costs_and_fees`)
2. **Batch classification** — one `gpt-4o-mini` call classifies ALL semantic meanings into topics simultaneously (N sequential calls → 1 call)
3. **Chunking** — items are grouped by topic then split into chunks capped at 1500 characters

```
semantic_meanings.json → [1 LLM call: infer topics]
                       → [1 LLM call: classify all items]
                       → document_chunks.json
```

---

### Stage 9 — Embedding Generation
**File:** `src/retrieval/embedding_generator.py`

Sends all chunks to OpenAI `text-embedding-3-small` in a **single batch API call** (not one call per chunk). Returns 1536-dimensional vectors. All embeddings are L2-normalized for cosine similarity via dot product.

```
document_chunks.json → [one batch embed call] → chunk_embeddings.json
                         text-embedding-3-small (1536-dim)
```

---

### Stage 10 — FAISS Vector Store
**File:** `src/retrieval/vector_store.py`

Loads all embeddings into a `faiss.IndexFlatIP` (exact inner-product search = cosine similarity on normalized vectors). Saves the index to disk alongside a `metadata.json` that maps vector positions back to chunk content and page numbers.

```
chunk_embeddings.json → [FAISSVectorStore] → faiss_index.bin
                                           → metadata.json
```

---

## Pipeline Walkthrough — Query (Stages 11–16)

Runs on every question. The retriever and reranker are loaded **once** at startup and reused across questions.

---

### Stage 11 — FAISS Retrieval
**File:** `src/retrieval/retriever.py`

Embeds the user question with `text-embedding-3-small`, then searches the FAISS index for the top `top_k × 4` most similar chunks (over-retrieves to give the reranker enough candidates).

```
question → [embed] → query vector → [FAISS search] → top-20 candidate chunks
```

---

### Stage 12 — CrossEncoder Reranking
**File:** `src/retrieval/reranker.py`

Re-scores each candidate chunk against the query using `cross-encoder/ms-marco-MiniLM-L-6-v2` (80MB, CPU-friendly). This model reads query + chunk together (unlike bi-encoder FAISS which encodes them separately), giving much more accurate relevance scores.

**Confidence fast path:** if the top FAISS score >= 0.85, the CrossEncoder is skipped entirely and FAISS order is used — saving ~500ms on high-confidence queries.

```
top-20 chunks → [CrossEncoder scores] → sorted top-5 chunks
                (skipped if FAISS score >= 0.85)
```

---

### Stage 13 — Metadata Filter
**File:** `src/retrieval/metadata_filter.py`

Inspects the reranked chunks and reports stats (chunk types present, page spread). Used for diagnostics and optional post-retrieval filtering.

---

### Stage 14 — Prompt Building
**File:** `src/answering/prompt_builder.py`

Assembles the LLM prompt by concatenating the top chunks into a context block (capped at 6000 chars) along with the user question and system instructions. Saves the prompt to disk for inspection.

```
top-5 chunks + question → [PromptBuilder] → prompt string (<=6000 char context)
```

---

### Stage 15 — Answer Generation
**File:** `src/answering/answer_generator.py`

Sends the prompt to `gpt-4o-mini` with `temperature=0`. Supports both:
- **Streaming** (`stream_answer()`) — yields text deltas for real-time display
- **Batch** (`generate_answer()`) — returns complete answer at once

```
prompt → [gpt-4o-mini] → answer text (streamed or batch)
```

---

### Stage 16 — Citation Building + Response Formatting
**Files:** `src/answering/citation_builder.py` + `response_formatter.py`

Extracts the page numbers from the reranked chunks and formats them as citations. Appends citations to the answer to produce the final response.

```
reranked chunks → [CitationBuilder] → [{pages, chunk_type}]
answer + citations → [ResponseFormatter] → final_response.txt
```

---

## FastAPI Backend

**File:** `backend/app.py`

Exposes the query pipeline as an HTTP API with two modes:

| Endpoint | Mode | Description |
|----------|------|-------------|
| `POST /query` | Batch | Returns complete answer as JSON |
| `POST /query/stream` | SSE streaming | Streams answer tokens via Server-Sent Events |
| `POST /index` | Indexing | Triggers re-indexing of a new PDF |

**Performance features:**
- Retriever + Reranker loaded **once** at startup via `lifespan()` context manager
- Query result cache keyed on `(question, top_k)` — identical questions never hit the LLM twice
- Cache cleared automatically when `/index` runs

### Security

All settings live in [configs/security.yaml](configs/security.yaml); secrets live in `.env`.

| Control | How it works |
|---------|--------------|
| API keys | Send `X-API-Key: <key>` or `Authorization: Bearer <key>`. Keys come from `ADMIN_API_KEYS` / `API_KEYS` in `.env` (`name:key`, comma-separated, at least 16 characters). With no keys set, only `localhost` may connect. In the web UI, paste the key into the **API key** box. |
| Roles and isolation | Users see documents they uploaded plus admin uploads; admins see everything. Only the uploader or an admin can delete. Cached answers are per caller. |
| Rate limits | Per caller: requests/min, questions/min, a daily question budget and uploads/hour. One indexing job at a time. |
| Audit log | `logs/audit.jsonl` records logins, uploads, deletes, queries, blocks and rate limits, with hashes instead of raw question text. |
| Upload checks | Content must match the extension. Zip-bomb, PDF page and image pixel limits apply. Files are scanned with ClamAV when it is installed (`malware_scan: required` to enforce). Parsing runs in a separate, killable process. |
| Document prompt injection | Instruction-like text in documents is removed at indexing and again at query time. Tiny or off-page PDF text is dropped. Chunks are fenced as untrusted `<source>` data in the prompt. |
| Privacy | Personal data in documents is masked before embedding, storage or any LLM call. Prompts aren't written to disk unless `save_prompts: true`. |
| Guardrails | Questions are de-obfuscated first (leetspeak, zero-width characters, base64). Patterns cover 8 languages. OpenAI moderation checks questions and answers. Red-team corpus: `uv run python evaluation/red_team.py`. |
| Supply chain | Hugging Face models are pinned to exact commits. `requirements.txt` is pinned with hashes (source list in `requirements.in`). The Docker base image is pinned by digest. Chart.js is bundled with an SRI hash. The index is checked against a SHA-256 manifest, signed with HMAC via `INDEX_SIGNING_KEY`. |
| Container | Port bound to `127.0.0.1`, read-only filesystem, all capabilities dropped, `no-new-privileges`, memory and process limits. |

---

## Evaluation Suite

**File:** `evaluation/evaluate.py`

Runs ground-truth questions through the full pipeline and scores answers across 11 metrics. Questions are evaluated **in parallel** (ThreadPoolExecutor, 5 workers) for ~3–4× speedup.

**Latest results** (15 questions over a 20-page insurance product brochure, top-k 5 with reranking, `gpt-4o-mini`
answers and judge; the brochure and its Q&A set are not included in this repo for copyright reasons).
"Baseline" is the June 2026 run; fix 1 adds answer-based citations and stricter grounding; fix 2 re-indexes
the text that was missing from the index and tags every line with its exact page (both below).

| Metric | Baseline | Fix 1: citations | Fix 2: retrieval |
|---|---|---|---|
| Hit rate / MRR (relevant page retrieved in top 5) | 0.87 / 0.87 | 0.87 / 0.87 | **1.00** / 0.89 |
| Hallucination rate (answer sentences not supported by the context) | 17.8% | 7.2% | **4.3%** |
| Citation accuracy (judge, 0-10) | 5.3 | 7.1 | **9.4** |
| Pages cited per answer (relevant pages: 1-3) | 12.2 | 1.4 | **1.2** |
| Answers citing exactly the relevant pages | 0 / 15 | 6 / 15 | **10 / 15** |
| Answers citing at least one relevant page | 13 / 15 | 11 / 15 | **14 / 15** |
| Answer correctness / faithfulness / completeness (0-10) | 8.6 / 8.5 / 8.2 | 8.9 / 8.9 / 8.7 | **9.7 / 9.7 / 9.6** |
| Answer relevance (0-10) | 9.7 | 9.3 | **9.9** |
| Numerical F1 (corrected metric, applied to all runs) | 0.43 | 0.73 | **0.87** |
| Avg latency / cost per 15-question run | 4.2 s / ~$0.008 | 5.2 s / ~$0.008 | 6.4 s / ~$0.008 |

Each column is a single run on 15 questions, so differences of one answer (~0.5 point, ~3% hallucination) are noise.

**Fix 1: citations**
- *Cause:* every retrieved chunk was cited, and semantic chunks group sentences by topic across the whole
  document (one chunk spanned pages 1-20), so answers cited 9-14 pages. The prompt only said "do not hallucinate".
- *Fix:* each source line is tagged with its page (`[p. 13]`); the model must end every sentence with `(p. N)` and may
  not add background knowledge, definitions or acronym expansions; code keeps only cited pages that were actually in
  the retrieved context, and a "not enough information" answer cites nothing.
- *Trade-off:* far more precise citations, but a few answers cite a summary page instead of the detail page, so
  "cites at least one relevant page" dropped from 13 (by citing nearly everything) to 11.

**Fix 2: retrieval misses** (a "what is the product?" question and a "which options does it offer?" question)
- *Cause:* the answers were not in the index at all. The index had been built by an earlier pipeline version that
  kept only `paragraph` elements, so every heading and boxed callout (`title`, `figure_caption`, `table` layout
  elements: about 6,150 characters, 20% of the body text) was dropped, including the product's own definition
  and the boxed heading that introduces its list of options. Re-indexing with the current pipeline restored them.
- *Second bug, exposed by the re-index:* the PII masker treated a table's header row of ages
  ("Age 50 55 60 65 70 75") as a phone number and replaced it with `[PHONE]`, so the model read the wrong column.
  Rows of 1-2 digit numbers are now kept (real phone formats such as `01 23 45 67 89` are still masked).
- *Exact pages:* chunks now store `line_pages`, the page of every line, through every chunking strategy, token-limit
  splits, the index and both retrievers, so prompts tag each line with its real page even when a chunk spans pages.
- *Chunking:* recursive (reading-order) chunking scored the same within noise (hallucination 3.3%, correctness 9.9,
  citation accuracy 8.0); semantic stays the default for its better citations.

**Evaluation fixes made along the way** (so the numbers mean what they say)
- Semantic similarity compared the answer with its nearest *index chunk*, not the ground truth; it now uses the
  ground truth (new score 0.81, not comparable with the old 0.72).
- Numerical F1 counted page citations and list markers ("(p. 13)", "(1)") as wrong numbers; they are now ignored.
- The "not enough information" message is an abstention, not a hallucination; it is reported separately.
- `evaluate.py` no longer reads `.env` or creates an API client at import time, so its scoring code is unit-tested in CI.

**Still open:** two answers add one unsupported detail each (Q06, Q07); the eval set is 15 questions on a single
document, so treat the numbers as directional.

To evaluate on your own document, copy `evaluation/test_dataset.example.json` to `evaluation/test_dataset.json` (git-ignored) and write Q&A pairs with the pages that contain each answer.

| Group | Metric | How measured |
|-------|--------|-------------|
| A | Answer Correctness | GPT-4o-mini judge (0–10) |
| A | Answer Relevance | GPT-4o-mini judge (0–10) |
| A | Faithfulness | GPT-4o-mini judge (0–10) |
| A | Completeness | GPT-4o-mini judge (0–10) |
| A | Citation Accuracy | GPT-4o-mini judge (0–10) |
| B | Hit Rate | Did any retrieved chunk cover the right page? |
| B | MRR | Mean Reciprocal Rank of first relevant chunk |
| C | Semantic Similarity | Cosine similarity via FAISS (1 embed call) |
| D | Hallucination Rate | % answer sentences not grounded in context |
| E | Numerical F1 | Numbers in ground truth found in answer |
| F | Latency / Cost | Wall-clock time + OpenAI token cost per question |

Groups A and D are merged into **one** `gpt-4o-mini` call per question (not two), saving 15 API calls per full eval run.

Run evaluation:
```bash
python evaluation/evaluate.py
python evaluation/evaluate.py --questions Q01 Q03   # specific questions only
python evaluation/evaluate.py --skip-reranker       # faster, FAISS order only
python evaluation/report.py                         # print last saved results
```

---

## Key Design Decisions

| Decision | Why |
|----------|-----|
| `IndexFlatIP` (exact search) | Only ~20 chunks — IVF approximate search adds complexity with no benefit |
| `text-embedding-3-small` at 1536-dim | 5x cheaper than `text-embedding-3-large`, same quality at this doc size |
| `gpt-4o-mini` for generation & judge | 17x cheaper than `gpt-4o`, sufficient for structured insurance Q&A |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | 80MB vs 560MB for BAAI, ~5x faster on CPU, similar accuracy |
| Batch topic classification (1 LLM call) | N chunks → 1 API call instead of N sequential calls |
| Async figure captioning | 10 figures in ~1–2s instead of 10–20s sequential |
| MD5 hash guard on PDF | Skips entire 10-stage indexing pipeline if document unchanged |
| Confidence threshold (0.85) | Skips CrossEncoder when FAISS already highly confident, saves ~500ms |
| Over-retrieve then rerank (top-20 → top-5) | Bi-encoder (FAISS) is fast but imprecise; cross-encoder is precise but slow — combine both |

---

## Cost & Latency Tracking

Every run of `main.py index` or `main.py query` prints a full breakdown at the end:

```
========================================================================
  QUERY — API USAGE & COST
========================================================================

  STAGE LATENCY BREAKDOWN
  ──────────────────────────────────────────────────────────────────────
  S11 FAISS Retrieval (embed + search)    ████░░░░░░░░░░░░░░░░    0.82s  (11.2%)
  S12 CrossEncoder Reranking              █████████░░░░░░░░░░░    2.41s  (32.8%)
  S13 Metadata Filter                     ░░░░░░░░░░░░░░░░░░░░    0.01s   (0.1%)
  S14 Prompt Building                     ░░░░░░░░░░░░░░░░░░░░    0.00s   (0.0%)
  S15 Answer Generation (LLM)             ████████████████████    3.90s  (53.1%)
  S16 Citation + Format                   ░░░░░░░░░░░░░░░░░░░░    0.01s   (0.1%)
  ──────────────────────────────────────────────────────────────────────
  Other (load / overhead)                                          0.20s
  Total wall-clock                                                 7.35s

  API COST BREAKDOWN
  ──────────────────────────────────────────────────────────────────────
  Model                            Calls   Input tok  Output tok   Cost (USD)
  ──────────────────────────────────────────────────────────────────────
  gpt-4o-mini                          1       2,341         187  $  0.000463
  text-embedding-3-small               1         142           0  $  0.000003
  ──────────────────────────────────────────────────────────────────────
  TOTAL                                2       2,483         187  $  0.000466

  TOKEN BREAKDOWN
  ──────────────────────────────────────────────────────────────────────
    Chat  —  prompt tokens    :      2,341
    Chat  —  completion tokens:        187
    Embed —  total tokens     :        142
    Grand total               :      2,670

  Estimated total cost  :  $0.000466  (≈ $0.0005)
========================================================================
```

---

## Setup & Usage

### Install dependencies
```bash
# requires Python 3.11+
pip install uv
uv sync
```

### Configure secrets
```bash
cp .env.example .env      # Windows: copy .env.example .env
# then set OPENAI_API_KEY (and optionally API keys / INDEX_SIGNING_KEY) in .env
```
`.env` is git-ignored. Never commit real keys.

### Add a document
Put your own file in `data/` (for example `data/sample.pdf`). Source documents in `data/` are git-ignored.

### Index a file (any supported type)
```bash
python main.py index --file "data/sample.pdf"
python main.py index --file data/invoices.xlsx --strategy recursive   # fixed | recursive | semantic | graph
python main.py index --file meeting.mp3 --force                       # re-index even if unchanged
python main.py documents                                              # list what is indexed
```
Each new file is added to the existing index (incremental); unchanged files are skipped.

### Ask a question
```bash
python main.py query --question "What are the long term care benefits?"
python main.py query --question "What does the death benefit cover?" --top-k 7 --style layman
python main.py query --question "Total amount for INV-002?" --mode keyword --document invoices.xlsx
```

### Run the web app + API
```bash
uvicorn backend.app:app --host 127.0.0.1 --port 8000
# http://localhost:8000/        → upload → dashboard → chat
# http://localhost:8000/docs    → OpenAPI docs
# POST /upload, GET /documents, GET /dashboard/{name}, POST /query, POST /query/stream
```

### Run the tests
```bash
uv sync --group dev        # or: pip install -r requirements-dev.txt
pytest
```
The tests use offline fakes for OpenAI, so no API key is needed. GitHub Actions runs the same suite on every push and pull request
(`.github/workflows/tests.yml`): hash-checked install, no secrets, no model downloads. `tests/postman_collection.json` covers the same endpoints for manual / Newman runs.

### Run in Docker
```bash
docker compose up --build
# open http://localhost:8000
```

### Configuration
All model names, prompts and pipeline knobs (chunking strategy, retrieval mode, guardrails, judge threshold, TOON context) live in `configs/models.yaml`, `configs/pipeline.yaml` and `configs/prompts.yaml`.

### Run evaluation
```bash
python evaluation/evaluate.py
```
