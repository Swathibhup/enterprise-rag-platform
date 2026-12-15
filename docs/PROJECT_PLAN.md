# Project Plan — Data Intelligence RAG Application

Covers workflow steps 1–5 (problem, feasibility, proof of concept, SLA, SOW).
Steps 6–23 are implemented in code; see the step map in the [README](../README.md#workflow-coverage-steps-123).

---

## 1. Problem statement

Teams keep information in many formats — PDFs and brochures, Excel and CSV exports,
JSON/XML feeds, scanned images, meeting recordings and videos. Getting an answer
("What is the total invoice amount for March?", "What does the long-term-care rider
pay?") means opening the right file, finding the right page and reading it.

**Goal:** a user uploads **any** data file and the application

1. extracts and cleans its content (text, numbers, tables, images, audio, video),
2. **builds a dashboard** automatically (KPIs, distributions, top categories, trends),
3. lets the user **ask questions in plain language** and returns a grounded answer
   **with citations** (document + page), safely (guardrails) and verified (LLM judge).

**Users:** business analysts, operations / finance staff, support agents, insurance
advisors — non-technical people who need answers from their own documents.

**Success criteria**

| Metric | Target |
|---|---|
| Answer correctness (LLM-judge, eval set) | ≥ 8 / 10 |
| Faithfulness / groundedness | ≥ 8.5 / 10, hallucination rate ≤ 5 % |
| Retrieval hit rate @5 | ≥ 90 % |
| First token latency (streaming) | < 1 s p95 |
| Malicious prompts blocked | ≥ 95 % of the red-team set |
| PII leaked in answers | 0 |

---

## 2. Feasibility analysis — is this solvable with AI?

| Question | Assessment |
|---|---|
| Is the knowledge in the data? | Yes — answers are contained in the user's files; no world knowledge needed. Retrieval-Augmented Generation (RAG) fits exactly. |
| Can AI read every format? | Text/PDF: PyMuPDF text layer. Tables: Table Transformer + text-layer cells, borderless heuristics, pandas for CSV/Excel/Parquet. Images & charts: GPT-4o vision (caption + OCR). Audio/video: Whisper transcription + key-frame captions. |
| Can it answer reliably? | Yes, when answers are grounded in retrieved chunks, citations are mandatory and an LLM judge cross-checks; "not in the document" is an allowed answer. |
| Is it safe? | Input guardrail blocks prompt injection / jailbreak / injection attacks and masks PII before any LLM call; output guardrail masks PII and checks tone. |
| Cost | ~USD 0.0005 per question (gpt-4o-mini + text-embedding-3-small); indexing a 20-page PDF ≈ USD 0.02–0.05 (vision captions dominate). |
| Where AI is weak | Exact aggregations over very large tables (millions of rows) — mitigated by a per-dataset statistical summary chunk; a text-to-SQL/pandas agent is the follow-up. Handwritten or very low-quality scans. |
| Data / privacy | Data stays in the deployment (local FAISS). Only chunk text and the question (PII-masked) are sent to the LLM API. |

**Verdict: feasible.** All building blocks are mature; the risk is quality, which is
controlled with evaluation (Step 20) and the LLM judge (Step 18).

---

## 3. Proof of concept

### Architecture

```mermaid
flowchart LR
    subgraph Ingest["Indexing (Steps 6-10)"]
        U[Upload: PDF / CSV / Excel / Parquet / JSON / XML / HTML / TXT / DOCX / image / audio / video]
        U --> X{Type?}
        X -- PDF --> P[Page classify → layout → tables → figures → charts<br/>GPT-4o vision captions]
        X -- structured --> S[pandas load + DataFrameCleaner]
        X -- semi-structured --> J[flatten JSON / XML / HTML]
        X -- image / audio / video --> M[GPT-4o vision OCR · Whisper · ffmpeg frames]
        P & S & J & M --> C[Quality check + cleaning]
        C --> F[Save JSON + TOON<br/>text · images · tables]
        F --> K[Chunking<br/>fixed · recursive · semantic · graph]
        K --> E[Embeddings<br/>text-embedding-3-small]
        E --> V[(FAISS index<br/>incremental)]
        C --> D[Dashboard spec]
    end

    subgraph Query["Answering (Steps 11-19)"]
        Q[User question] --> G1[Input guardrail<br/>block malicious · mask PII]
        G1 --> R[Metadata filter → hybrid retrieval<br/>BM25 + vector, RRF]
        V --> R
        R --> RR[CrossEncoder reranker top-k]
        RR --> PB[Prompt template<br/>default / layman · text / TOON]
        PB --> L[LLM gpt-4o-mini]
        L --> G2[Output guardrail<br/>PII · tone]
        G2 --> JD[LLM-as-a-judge<br/>regenerate if it fails]
        JD --> A[Answer + citations]
    end

    D --> UI[Web app: dashboard + chat]
    A --> UI
    API[FastAPI + SSE] --- UI
```

### Tech stack

| Layer | Choice | Why |
|---|---|---|
| Language | Python 3.12 | ML ecosystem |
| PDF parsing | PyMuPDF (`fitz`) | fast text layer + rendering |
| Tables | Microsoft Table Transformer, borderless heuristic, pandas | bordered + borderless + structured |
| Vision / OCR | GPT-4o vision, BLIP (charts) | captions with numbers & labels |
| Speech | OpenAI Whisper (`whisper-1`), ffmpeg | audio + video soundtrack |
| Chunking | custom fixed / recursive / graph, LLM-topic semantic | configurable per data type |
| Embeddings | `text-embedding-3-small` (1536-d) | cheap, strong |
| Vector DB | FAISS `IndexFlatIP` (free) — pgvector / Pinecone / Weaviate pluggable | exact cosine search, local |
| Keyword search | BM25 (pure Python) | exact IDs, numbers |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | precision on CPU |
| LLM | `gpt-4o-mini` (answer + judge) | quality / cost |
| Guardrails | regex PII + Luhn, injection patterns, optional OpenAI moderation | low latency, no extra model |
| API | FastAPI + Server-Sent Events | async, streaming, OpenAPI docs |
| UI | static HTML + Chart.js | zero build step |
| Testing | pytest, FastAPI TestClient, Postman collection | Step 22 |
| Packaging | Docker + docker-compose | Step 23 |
| Config | YAML (`configs/`) | models, prompts, pipeline knobs |

---

## 4. Service Level Agreement (SLA)

| Item | Commitment |
|---|---|
| **Availability** | 99.5 % monthly for the API (≈ 3.6 h downtime / month), business-hours support Mon–Fri 09:00–18:00 IST. Health endpoint `GET /health`, container `HEALTHCHECK` with auto-restart. |
| **Response time** | **< 1 s** p95 for: retrieval + rerank, cached answers, first streamed token (`/query/stream`), dashboard and document endpoints. Full non-streamed answer ≤ 4 s p95 (≤ 7 s with LLM-judge re-generation). Every response carries an `X-Response-Time-ms` header for monitoring. |
| **Indexing time** | Structured files ≤ 1 min per 5 000 rows; PDFs ≤ 5 min per 50 pages; audio ≈ 0.3× real time. |
| **Incident resolution** | P1 (service down / data leak): response 30 min, resolution 4 h · P2 (wrong answers at scale, indexing failing): response 2 h, resolution 1 business day · P3 (single bad answer, UI issue): response 1 business day, resolution 5 business days. |
| **Quality** | Monthly evaluation run (`evaluation/evaluate.py`); answer correctness ≥ 8/10 and hallucination rate ≤ 5 % or a remediation plan within 5 business days. |
| **Exclusions** | Outages of the OpenAI API, customer network, files over the 200 MB upload limit, unsupported formats. |

> Note on "< 1 second": an LLM cannot write a full paragraph in under one second, so the
> 1-second target is met by streaming (first token) and caching; full answers are bounded separately.

---

## 5. Statement of Work (SOW)

### Milestones

| # | Milestone | Duration | Exit criteria |
|---|---|---|---|
| M1 | Discovery & feasibility | Week 1 | Problem statement, feasibility, sample data, success metrics signed off |
| M2 | Proof of concept | Weeks 2–3 | PDF → FAISS → cited answers on the sample brochure; architecture + tech stack approved |
| M3 | Multi-format ingestion & data quality | Weeks 4–5 | CSV/Excel/Parquet/JSON/XML/HTML/TXT/DOCX/image/audio/video load, cleaning reports, JSON + TOON outputs |
| M4 | Retrieval & answering | Weeks 6–7 | 4 chunking strategies, incremental index, hybrid retrieval + rerank, prompt styles |
| M5 | Safety & verification | Week 8 | Input/output guardrails, LLM judge with regeneration, red-team set blocked |
| M6 | Evaluation | Week 9 | 11-metric evaluation report meets targets |
| M7 | API, web app & dashboard | Weeks 10–11 | FastAPI + streaming, upload → dashboard → chat UI |
| M8 | Testing & containerisation | Week 12 | pytest suite green, Postman collection, Docker image, deployment guide |
| M9 | UAT & hand-over | Week 13 | User acceptance, SLA monitoring live, knowledge transfer |

### Deliverables

1. Source code repository (this project) with configuration in `configs/`.
2. Indexing pipeline for all listed data types, with quality reports and JSON/TOON outputs.
3. Query pipeline with guardrails, hybrid retrieval, reranking, LLM judge and citations.
4. REST API (`backend/app.py`) with OpenAPI docs at `/docs`, and SSE streaming.
5. Web application (`frontend/index.html`) — upload, auto-dashboard, chat.
6. Evaluation suite + report (`evaluation/`).
7. Automated tests (`tests/`, pytest) and Postman collection (`tests/postman_collection.json`).
8. Docker image + `docker-compose.yml`.
9. Documentation: this plan, README (setup, architecture, step map), SLA.

### Out of scope (candidate change requests)

Text-to-SQL agent for large-table aggregations, user authentication / multi-tenant isolation,
managed vector DB migration (pgvector / Pinecone), mobile app.
