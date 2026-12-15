"""
Document & Data Intelligence API  (Step 21)
===========================================

  GET    /                         web app (upload -> dashboard -> chat)
  GET    /health                   liveness + index status
  POST   /upload                   upload ANY supported file -> index -> dashboard
  POST   /index                    same as /upload (kept for backwards compatibility)
  GET    /documents                indexed documents (the ones you may see)
  DELETE /documents/{name}         remove a document from the index
  GET    /dashboard/{name}         dashboard spec for a document
  POST   /query                    answer as JSON (guardrails + hybrid retrieval + judge)
  POST   /query/stream             answer as Server-Sent Events (first token < 1 s)

Security (configs/security.yaml):
  * API keys          X-API-Key or Authorization: Bearer   (API_KEYS / ADMIN_API_KEYS in .env)
                      no keys configured -> only this machine may call the API
  * Rate limits       per caller + daily query budget; one indexing job at a time
  * Audit log         logs/audit.jsonl (no raw questions or document text)
  * Uploads           content-signature, zip-bomb, PDF/image limits, ClamAV, isolated parser process
  * Tenancy           users see their own uploads + admin uploads; caches are per caller

Run:  uvicorn backend.app:app --host 127.0.0.1 --port 8000
Docs: http://localhost:8000/docs
"""

import json
import os
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator, Optional

# ── make the project root importable ──────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from dotenv import load_dotenv
load_dotenv(override=True)

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from src.security.audit import audit, text_fingerprint
from src.security.auth import LOCAL_ADMIN, Principal, authenticate
from src.security.rate_limit import limiter
from src.utils.config import cfg
from src.utils.helpers import load_json

FRONTEND = ROOT / "frontend" / "index.html"
CHART_JS = ROOT / "frontend" / "vendor" / "chart.umd.min.js"
UPLOAD_DIR = ROOT / cfg("pipeline.paths.uploads", "data/uploads")

# ==============================================================================
# SINGLETONS — loaded once at startup, reused across all requests
# ==============================================================================

_pipeline = None
# In-memory answer cache, keyed per caller (never shared between users).
# With REDIS_URL set the cache lives in Redis instead, shared by every container.
_query_cache: dict = {}
CACHE_TTL_SEC = 3600


def async_indexing() -> bool:
    return os.getenv("ASYNC_INDEXING", "").lower() in ("1", "true", "yes")


def cache_get(key: str) -> dict | None:
    from src.cloud.redis_client import get_redis

    r = get_redis()
    if r is not None:
        try:
            raw = r.get(f"rag:answer:{key}")
            return json.loads(raw) if raw else None
        except Exception:
            return None
    return _query_cache.get(key)


def cache_set(key: str, data: dict) -> None:
    from src.cloud.redis_client import get_redis

    r = get_redis()
    if r is not None:
        try:
            r.set(f"rag:answer:{key}", json.dumps(data, default=str), ex=CACHE_TTL_SEC)
        except Exception:
            pass
        return
    _query_cache[key] = data


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        from src.pipeline.query_pipeline import QueryPipeline
        _pipeline = QueryPipeline()
    return _pipeline


def get_index_manager():
    from src.retrieval.index_manager import IndexManager
    return IndexManager()


def index_uploaded_file(path: Path, display_name: str, force: bool = False, owner: dict | None = None):
    """Parse + index in a separate, killable process (security finding 8)."""
    if cfg("security.uploads.isolate_parsing", True):
        from src.security.sandbox import run_isolated
        return run_isolated("src.pipeline.indexing_pipeline:index_file_isolated",
                            {"path": str(path), "display_name": display_name, "force": force, "owner": owner},
                            timeout=float(cfg("security.uploads.parse_timeout_sec", 1800)))
    from src.pipeline.indexing_pipeline import index_file
    return index_file(path, display_name=display_name, force=force, owner=owner)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load heavy models once when the server starts."""
    from src.security.auth import auth_enabled

    print(f"  [startup] Authentication: "
          f"{'API keys required' if auth_enabled() else 'no keys set — only localhost may connect'}")
    pipeline = get_pipeline()
    if pipeline.index_ready:
        print("  [startup] Loading retriever + reranker...")
        try:
            pipeline.warm_up()
            print("  [startup] Ready.")
        except Exception as exc:  # never block startup on a model download
            print(f"  [startup] Warm-up failed ({type(exc).__name__}); models will load on first query.")
    else:
        print("  [startup] No index found — upload a file via POST /upload first.")
    yield


app = FastAPI(
    title="Document & Data Intelligence API",
    description="Upload any data, get a dashboard, and ask questions with cited answers.",
    version="2.1.0",
    lifespan=lifespan,
)

# The web UI is served from this same origin, so it needs no CORS at all.
# Only origins listed in CORS_ORIGINS (comma-separated) may call the API from
# a browser — never "*", which would let any website drive a local server.
_cors_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip() and o.strip() != "*"]
if _cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "X-API-Key", "Authorization"],
    )

_CSP = ("default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
_DOCS_PATHS = ("/docs", "/redoc", "/openapi.json")


def _client_ip(request: Request) -> str | None:
    return request.client.host if request.client else None


def _too_many(retry_after: float, what: str) -> JSONResponse:
    return JSONResponse(status_code=429, content={"detail": f"Rate limit reached ({what}). Try again later."},
                        headers={"Retry-After": str(int(retry_after))})


@app.middleware("http")
async def security_middleware(request: Request, call_next):
    """Authentication, per-caller rate limit, security headers and SLA timing."""
    start = time.perf_counter()
    path = request.url.path
    ip = _client_ip(request)
    public = path in set(cfg("security.auth.public_paths", ["/", "/health", "/vendor/chart.umd.min.js"]))

    principal = authenticate(request.headers, ip)
    if principal is None and not public and request.method != "OPTIONS":
        audit("auth_failed", ip=ip, method=request.method, path=path,
              key_presented=bool(request.headers.get("x-api-key") or request.headers.get("authorization")))
        response = JSONResponse(status_code=401, content={"detail": "A valid API key is required."},
                                headers={"WWW-Authenticate": 'Bearer realm="rag-api"'})
    else:
        request.state.principal = principal
        retry = limiter.check(principal.id if principal else f"ip:{ip}", "request")
        if retry:
            audit("rate_limited", principal, ip, bucket="request", path=path)
            response = _too_many(retry, "requests per minute")
        else:
            response = await call_next(request)

    response.headers["X-Response-Time-ms"] = f"{(time.perf_counter() - start) * 1000:.1f}"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    if not path.startswith(_DOCS_PATHS):          # Swagger UI loads its own CDN assets
        response.headers["Content-Security-Policy"] = _CSP
    if path not in ("/", "/vendor/chart.umd.min.js"):
        response.headers["Cache-Control"] = "no-store"
    return response


# ==============================================================================
# REQUEST / RESPONSE SCHEMAS
# ==============================================================================

class QueryFilters(BaseModel):
    document: Optional[str | list[str]] = None
    page: Optional[int | list[int]] = None
    chunk_type: Optional[str] = None
    source: Optional[str] = None
    keyword: Optional[str] = Field(None, max_length=200)


class QueryRequest(BaseModel):
    question: str = Field(..., max_length=4000)
    top_k: int = Field(5, ge=1, le=20)
    mode: Optional[str] = Field(None, pattern="^(keyword|semantic|hybrid)$")
    style: Optional[str] = Field(None, pattern="^(default|layman)$")
    filters: Optional[QueryFilters] = None
    judge: Optional[bool] = None


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list
    chunks_used: int
    blocked: bool = False
    guardrails: dict = {}
    judge: Optional[dict] = None
    retrieval_mode: Optional[str] = None
    latency_ms: float = 0.0
    stages_ms: dict = {}
    cached: bool = False


class IndexResponse(BaseModel):
    status: str
    document: str
    category: Optional[str] = None
    pages: int = 0
    chunks: int = 0
    figures: int = 0
    charts: int = 0
    tables: int = 0
    strategy: Optional[str] = None
    index: Optional[dict] = None
    quality: Optional[dict] = None
    elapsed_sec: Optional[float] = None
    dashboard: Optional[dict] = None


class HealthResponse(BaseModel):
    status: str
    index_ready: bool
    document: Optional[str]
    documents: list[str] = []
    auth_required: bool = False


# ==============================================================================
# HELPERS
# ==============================================================================

def index_is_ready() -> bool:
    return get_pipeline().index_ready


def _principal(request: Request) -> Principal:
    return getattr(request.state, "principal", None) or LOCAL_ADMIN


def _cache_key(body: QueryRequest, principal: Principal) -> str:
    import hashlib

    raw = json.dumps({
        "p": principal.id,
        "v": get_pipeline().index_stamp() if hasattr(get_pipeline(), "index_stamp") else None,  # new index -> new key
        "q": body.question.strip().lower(), "k": body.top_k, "m": body.mode, "s": body.style,
        "f": body.filters.model_dump(exclude_none=True) if body.filters else None, "j": body.judge,
    }, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


_log = None


def _internal_error(where: str, exc: Exception) -> str:
    """Log the full exception server-side; give the client only an opaque reference."""
    global _log
    if _log is None:
        from src.utils.logger import get_logger
        _log = get_logger("api")
    ref = uuid.uuid4().hex[:8]
    _log.exception("%s failed [ref %s]: %s", where, ref, exc)
    return f"{where} failed due to an internal error (reference {ref}). Check the server logs."


def visible_documents(principal: Principal) -> dict:
    """Tenancy (finding 12): users see their own uploads plus admin / legacy uploads."""
    docs = get_index_manager().documents() if index_is_ready() else {}
    if principal.is_admin or not cfg("security.tenancy.isolate_user_documents", True):
        return docs
    return {name: d for name, d in docs.items()
            if d.get("owner") in (None, principal.id) or d.get("owner_role") == "admin"}


def _scoped_filters(body: QueryRequest, principal: Principal) -> tuple[dict | None, bool]:
    """
    Merge the caller's filters with the documents they may see.
    Returns (filters, has_access); has_access False means nothing is searchable.
    """
    filters = body.filters.model_dump(exclude_none=True) if body.filters else {}
    if principal.is_admin or not cfg("security.tenancy.isolate_user_documents", True):
        return filters or None, True
    allowed = list(visible_documents(principal))
    requested = filters.get("document")
    if requested:
        wanted = {str(d).lower() for d in (requested if isinstance(requested, list) else [requested])}
        allowed = [d for d in allowed if d.lower() in wanted]
    if not allowed:
        return None, False
    filters["document"] = allowed
    return filters, True


def _no_access_answer(body: QueryRequest) -> QueryResponse:
    return QueryResponse(question=body.question, sources=[], chunks_used=0,
                         answer=cfg("prompts.no_answer_message", "The document does not contain enough information."))


def _query_preflight(request: Request, body: QueryRequest) -> Principal:
    principal = _principal(request)
    if not index_is_ready():
        raise HTTPException(status_code=400, detail="No document has been indexed yet. Call POST /upload first.")
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    for bucket, label in (("query", "questions per minute"), ("query_day", "daily question budget")):
        retry = limiter.check(principal.id, bucket)
        if retry:
            audit("rate_limited", principal, _client_ip(request), bucket=bucket)
            raise HTTPException(status_code=429, detail=f"Rate limit reached ({label}). Try again later.",
                                headers={"Retry-After": str(int(retry))})
    return principal


def _audit_query(principal, ip, body: QueryRequest, data: dict, cached: bool = False) -> None:
    guard = (data.get("guardrails") or {})
    audit("query", principal, ip,
          question=text_fingerprint(body.question),
          blocked=data.get("blocked", False),
          input_categories=(guard.get("input") or {}).get("categories"),
          pii_in_question=(guard.get("input") or {}).get("pii_masked"),
          output_moderation=(guard.get("output") or {}).get("moderation"),
          documents=sorted({s.get("document") for s in data.get("sources", []) if s.get("document")}),
          chunks=[s.get("chunk_id") for s in data.get("sources", [])],
          judge=(data.get("judge") or {}).get("verdict"),
          latency_ms=data.get("latency_ms"), cached=cached)


# ==============================================================================
# ROUTES
# ==============================================================================

@app.get("/", include_in_schema=False)
def web_app():
    if not FRONTEND.exists():
        raise HTTPException(status_code=404, detail="frontend/index.html not found")
    return FileResponse(FRONTEND)


@app.get("/vendor/chart.umd.min.js", include_in_schema=False)
def chart_js():
    if not CHART_JS.exists():
        raise HTTPException(status_code=404, detail="Chart.js not bundled")
    return FileResponse(CHART_JS, media_type="application/javascript")


@app.get("/health", response_model=HealthResponse)
def health(request: Request):
    from src.security.auth import auth_enabled

    principal = getattr(request.state, "principal", None)
    docs = list(visible_documents(principal)) if principal else []   # names only for authenticated callers
    return HealthResponse(status="ok", index_ready=index_is_ready(),
                          document=docs[-1] if docs else None, documents=docs, auth_required=auth_enabled())


# ------------------------------------------------------------------------------
# Upload + index (any supported file type)
# ------------------------------------------------------------------------------

async def _handle_upload(request: Request, file: UploadFile, force: bool) -> IndexResponse:
    from src.ingestion.loaders import SUPPORTED_EXT
    from src.security.sandbox import IsolatedTimeout
    from src.security.upload_scan import UploadRejected, validate_upload

    principal, ip = _principal(request), _client_ip(request)
    retry = limiter.check(principal.id, "upload")
    if retry:
        audit("rate_limited", principal, ip, bucket="upload")
        raise HTTPException(status_code=429, detail="Upload limit reached. Try again later.",
                            headers={"Retry-After": str(int(retry))})

    filename = Path(file.filename or "").name          # strip any client path
    ext = Path(filename).suffix.lower()
    if not filename or ext not in SUPPORTED_EXT:
        audit("upload_rejected", principal, ip, filename=filename[:200], reason="unsupported_type")
        raise HTTPException(status_code=400,
                            detail=f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXT))}")

    existing = get_index_manager().documents().get(filename) if index_is_ready() else None
    if existing and not principal.is_admin and existing.get("owner") not in (None, principal.id):
        audit("upload_rejected", principal, ip, filename=filename, reason="name_owned_by_another_user")
        raise HTTPException(status_code=403, detail="A document with this name belongs to another user.")

    max_bytes = int(cfg("pipeline.ingestion.max_upload_mb", 200)) * 1024 * 1024
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}"

    size = 0
    with open(tmp_path, "wb") as f:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > max_bytes:
                f.close()
                tmp_path.unlink(missing_ok=True)
                audit("upload_rejected", principal, ip, filename=filename, reason="too_large")
                raise HTTPException(status_code=413, detail=f"File larger than {max_bytes // 2**20} MB.")
            f.write(chunk)

    try:
        scan = await run_in_threadpool(validate_upload, tmp_path, ext)
    except UploadRejected as e:
        tmp_path.unlink(missing_ok=True)
        audit("upload_rejected", principal, ip, filename=filename, bytes=size, reason=str(e))
        raise HTTPException(status_code=400, detail=str(e))

    owner = {"owner": principal.id, "owner_role": principal.role}

    if async_indexing():
        # Behind CloudFront a request may last at most 60 s, but indexing a large
        # PDF takes minutes: return a job id now, index in the background.
        from src.cloud.jobs import job_store

        job = job_store().create(filename, principal.id)
        threading.Thread(target=_run_index_job, daemon=True,
                         args=(job["id"], tmp_path, filename, force, owner, principal, ip, size, scan)).start()
        audit("upload_queued", principal, ip, filename=filename, bytes=size, job_id=job["id"])
        return JSONResponse(status_code=202, content={"status": "queued", "job_id": job["id"], "document": filename})

    from src.cloud.jobs import IndexingLock

    lock = IndexingLock()
    if not lock.acquire(timeout=0):
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=429, detail="Another document is being indexed. Try again shortly.",
                            headers={"Retry-After": "30"})
    try:
        try:
            report = await run_in_threadpool(_index_and_archive, tmp_path, filename, force, owner)
        except IsolatedTimeout as e:
            audit("upload_failed", principal, ip, filename=filename, reason="timeout")
            raise HTTPException(status_code=504, detail=str(e))
        except ValueError as e:
            # Raised by our own validation (unsupported type, no indexable content) — safe to show
            audit("upload_rejected", principal, ip, filename=filename, reason=str(e)[:200])
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            audit("upload_failed", principal, ip, filename=filename, reason=type(e).__name__)
            raise HTTPException(status_code=500, detail=_internal_error("Indexing", e))
    finally:
        lock.release()
        tmp_path.unlink(missing_ok=True)

    _after_index(report, principal, ip, filename, size, scan)
    return IndexResponse(**{k: v for k, v in report.items() if k in IndexResponse.model_fields})


def _index_and_archive(path: Path, filename: str, force: bool, owner: dict) -> dict:
    report = index_uploaded_file(path, filename, force, owner)
    if report.get("status") == "indexed":
        from src.cloud.storage import archive_upload
        try:
            report["archived_to"] = archive_upload(path, filename, owner.get("owner"))
        except Exception as e:     # the document is indexed; a failed archive copy is logged, not fatal
            _internal_error("Archiving upload to S3", e)
    return report


def _after_index(report: dict, principal, ip, filename: str, size: int, scan: dict) -> None:
    audit("upload_indexed", principal, ip, filename=filename, bytes=size, status=report.get("status"),
          chunks=report.get("chunks"), malware_scan=scan.get("malware_scan"),
          archived=bool(report.get("archived_to")),
          pii_masked=(report.get("quality") or {}).get("pii_masked"),
          injection_chunks_neutralized=(report.get("quality") or {}).get("injection_chunks_neutralized"))
    _query_cache.clear()
    get_pipeline().reload_index()


def _run_index_job(job_id, tmp_path, filename, force, owner, principal, ip, size, scan) -> None:
    from src.cloud.jobs import IndexingLock, job_store
    from src.security.sandbox import IsolatedTimeout

    store = job_store()
    lock = IndexingLock(token=job_id)    # lock value = job id -> lets /jobs detect interrupted jobs
    try:
        if not lock.acquire(timeout=float(cfg("security.uploads.parse_timeout_sec", 1800))):
            store.update(job_id, "failed", "Timed out waiting for another document to finish indexing.")
            return
        try:
            store.update(job_id, "running")
            report = _index_and_archive(tmp_path, filename, force, owner)
            store.update(job_id, report.get("status", "indexed"), None,
                         {k: v for k, v in report.items() if k in IndexResponse.model_fields})
            _after_index(report, principal, ip, filename, size, scan)
        finally:
            lock.release()
    except IsolatedTimeout as e:
        store.update(job_id, "failed", str(e))
        audit("upload_failed", principal, ip, filename=filename, reason="timeout", job_id=job_id)
    except ValueError as e:
        store.update(job_id, "failed", str(e))
        audit("upload_rejected", principal, ip, filename=filename, reason=str(e)[:200], job_id=job_id)
    except Exception as e:
        store.update(job_id, "failed", _internal_error("Indexing", e))
        audit("upload_failed", principal, ip, filename=filename, reason=type(e).__name__, job_id=job_id)
    finally:
        tmp_path.unlink(missing_ok=True)


@app.get("/jobs/{job_id}")
def get_job(job_id: str, request: Request):
    from src.cloud.jobs import job_store

    principal = _principal(request)
    store = job_store()
    job = store.get(job_id)
    if job is None or (not principal.is_admin and job.get("principal") != principal.id):
        raise HTTPException(status_code=404, detail="Job not found.")
    reason = _interrupted_reason(job)
    if reason:
        store.update(job_id, "failed", reason)
        job = {**job, "status": "failed", "detail": reason}
    return job


def _interrupted_reason(job: dict) -> str | None:
    """A job whose container died (deploy, scale-in, crash) would otherwise say
    'running'/'queued' forever. Detect that so the UI can stop waiting."""
    from datetime import datetime, timezone

    from src.cloud.jobs import IndexingLock
    from src.cloud.redis_client import get_redis

    status = job.get("status")
    if status not in ("running", "queued") or get_redis() is None:
        return None
    if status == "running" and IndexingLock.holder() != job["id"]:
        return "Indexing was interrupted (the server restarted). Please upload the file again."
    if status == "queued":
        try:
            created = datetime.fromisoformat(str(job["created_at"]))
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            waited = (datetime.now(timezone.utc) - created).total_seconds()
        except ValueError:
            return None
        if waited > float(cfg("security.uploads.parse_timeout_sec", 1800)) + 120:
            return "This upload never started (the server restarted). Please upload the file again."
    return None


@app.post("/upload", response_model=IndexResponse)
async def upload(request: Request, file: UploadFile = File(...), force: bool = False):
    return await _handle_upload(request, file, force)


@app.post("/index", response_model=IndexResponse)
async def index_document(request: Request, file: UploadFile = File(...), force: bool = False):
    return await _handle_upload(request, file, force)


# ------------------------------------------------------------------------------
# Documents + dashboards
# ------------------------------------------------------------------------------

@app.get("/documents")
def list_documents(request: Request):
    return visible_documents(_principal(request))


@app.delete("/documents/{name}")
def delete_document(name: str, request: Request):
    principal, ip = _principal(request), _client_ip(request)
    entry = visible_documents(principal).get(name)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Document '{name}' is not indexed.")
    if not principal.is_admin and entry.get("owner") != principal.id:
        audit("delete_denied", principal, ip, document=name)
        raise HTTPException(status_code=403, detail="Only the uploader or an admin can delete this document.")

    removed = get_index_manager().remove(name)
    if not removed:
        raise HTTPException(status_code=404, detail=f"Document '{name}' is not indexed.")
    from src.pipeline.indexing_pipeline import purge_derived_data
    files_removed = purge_derived_data(name)
    try:
        from src.cloud.storage import delete_archived
        if delete_archived(name):
            files_removed.append("s3-archive")
    except Exception as e:
        _internal_error("Deleting the S3 copy", e)
    _query_cache.clear()          # cached answers may quote the deleted document
    get_pipeline().reload_index()
    audit("document_deleted", principal, ip, document=name, chunks_removed=removed,
          derived_files_removed=len(files_removed))
    return {"status": "deleted", "document": name, "chunks_removed": removed,
            "derived_files_removed": len(files_removed)}


@app.get("/dashboard/{name}")
def get_dashboard(name: str, request: Request):
    from src.pipeline.indexing_pipeline import dashboard_path

    if name not in visible_documents(_principal(request)):
        raise HTTPException(status_code=404, detail=f"No dashboard for '{name}'.")
    data = load_json(dashboard_path(name))
    if data is None:
        raise HTTPException(status_code=404, detail=f"No dashboard for '{name}'.")
    return data


# ------------------------------------------------------------------------------
# Query
# ------------------------------------------------------------------------------

@app.post("/query", response_model=QueryResponse)
def query_document(body: QueryRequest, request: Request):
    principal = _query_preflight(request, body)
    ip = _client_ip(request)

    key = _cache_key(body, principal)
    hit = cache_get(key)
    if hit is not None:
        _audit_query(principal, ip, body, hit, cached=True)
        return QueryResponse(**{**hit, "cached": True, "latency_ms": 0.0})

    filters, has_access = _scoped_filters(body, principal)
    if not has_access:
        return _no_access_answer(body)

    try:
        result = get_pipeline().run(body.question, top_k=body.top_k, mode=body.mode,
                                    filters=filters, style=body.style, use_judge=body.judge)
    except Exception as e:
        audit("query_failed", principal, ip, question=text_fingerprint(body.question), error=type(e).__name__)
        raise HTTPException(status_code=500, detail=_internal_error("Query", e))

    data = result.to_dict()
    _audit_query(principal, ip, body, data)
    if not result.blocked:
        cache_set(key, data)
    return QueryResponse(**data)


@app.post("/query/stream")
async def query_stream(body: QueryRequest, request: Request):
    """
    Server-Sent Events.  Each token:   data: <text>\\n\\n   (newlines escaped as \\n)
    Then one metadata event:           event: meta\\ndata: {json}\\n\\n
    Then the sentinel:                 data: [DONE]\\n\\n
    """
    principal = _query_preflight(request, body)
    ip = _client_ip(request)
    filters, has_access = _scoped_filters(body, principal)
    pipeline = get_pipeline()

    async def event_generator() -> AsyncGenerator[str, None]:
        import asyncio

        if not has_access:
            no = _no_access_answer(body)
            yield f"data: {no.answer}\n\n"
            yield f"event: meta\ndata: {json.dumps(no.model_dump(), default=str)}\n\n"
            yield "data: [DONE]\n\n"
            return
        try:
            iterator = pipeline.stream(body.question, top_k=body.top_k, mode=body.mode,
                                       filters=filters, style=body.style, use_judge=body.judge)
            sentinel = object()
            while True:
                event = await asyncio.to_thread(next, iterator, sentinel)
                if event is sentinel:
                    break
                kind, payload = event
                if kind == "token":
                    yield f"data: {str(payload).replace(chr(10), chr(92) + 'n')}\n\n"
                else:
                    yield f"event: meta\ndata: {json.dumps(payload, default=str)}\n\n"
                    _audit_query(principal, ip, body, payload)
                    if not payload.get("blocked") and not payload.get("replace_answer"):
                        cache_set(_cache_key(body, principal),
                                  {k: v for k, v in payload.items() if k in QueryResponse.model_fields})
            yield "data: [DONE]\n\n"
        except Exception as exc:
            audit("query_failed", principal, ip, question=text_fingerprint(body.question), error=type(exc).__name__)
            yield f"data: [ERROR] {_internal_error('Query', exc)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
