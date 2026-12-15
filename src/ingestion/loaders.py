"""
Multi-format Data Collection  (Step 6)
======================================
Turns any supported file into a list of *elements* — the same shape the PDF
pipeline produces in semantic_meanings.json — so cleaning, chunking,
embedding and retrieval work identically for every data type:

    {"page": 3, "source": "paragraph", "meaning": "...", "document": "x.csv",
     "metadata": {...}}

Supported inputs
----------------
Structured       .csv .tsv .xlsx .xls .parquet
Semi-structured  .json .jsonl .xml .html .htm .yaml .yml
Unstructured     .txt .md .docx                    (text)
                 .png .jpg .jpeg .webp .gif .bmp   (images  -> GPT-4o vision: caption + OCR)
                 .mp3 .wav .m4a .ogg .flac .webm   (audio   -> Whisper transcript)
                 .mp4 .mov .avi .mkv               (video   -> soundtrack transcript + key frames)
PDF is handled by the dedicated 10-stage pipeline (src/pipeline/pdf_pipeline.py).
"""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from src.utils.config import cfg

STRUCTURED_EXT = {".csv", ".tsv", ".xlsx", ".xls", ".parquet"}
SEMI_STRUCTURED_EXT = {".json", ".jsonl", ".xml", ".html", ".htm", ".yaml", ".yml"}
TEXT_EXT = {".txt", ".md", ".docx"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".webm", ".mpga", ".mpeg"}
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv"}
PDF_EXT = {".pdf"}

SUPPORTED_EXT = (
    STRUCTURED_EXT | SEMI_STRUCTURED_EXT | TEXT_EXT | IMAGE_EXT | AUDIO_EXT | VIDEO_EXT | PDF_EXT
)


def data_category(path: str | Path) -> str:
    ext = Path(path).suffix.lower()
    if ext in STRUCTURED_EXT:
        return "structured"
    if ext in SEMI_STRUCTURED_EXT:
        return "semi_structured"
    if ext in PDF_EXT:
        return "pdf"
    if ext in TEXT_EXT | IMAGE_EXT | AUDIO_EXT | VIDEO_EXT:
        return "unstructured"
    return "unsupported"


@dataclass
class LoadedDocument:
    name: str
    kind: str                                   # csv, image, audio, ...
    category: str                               # structured / semi_structured / unstructured
    elements: list[dict] = field(default_factory=list)
    tables: list[dict] = field(default_factory=list)   # {"table_id", "page", "headers", "rows"}
    images: list[dict] = field(default_factory=list)   # {"image", "meaning"}
    dataframes: dict[str, Any] = field(default_factory=dict)  # sheet -> cleaned DataFrame
    quality: dict = field(default_factory=dict)


def _el(doc: str, page: int, source: str, text: str, **meta) -> dict:
    return {"page": page, "source": source, "meaning": text, "document": doc, "metadata": meta}


# ======================================================================
# Structured
# ======================================================================

def _read_tabular(path: Path) -> dict[str, Any]:
    import pandas as pd

    ext = path.suffix.lower()
    if ext == ".csv":
        return {"data": pd.read_csv(path, sep=None, engine="python", encoding_errors="replace")}
    if ext == ".tsv":
        return {"data": pd.read_csv(path, sep="\t", encoding_errors="replace")}
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(path, sheet_name=None)   # every sheet
    if ext == ".parquet":
        return {"data": pd.read_parquet(path)}
    raise ValueError(f"Not a tabular file: {path}")


def _fmt(v: Any) -> str:
    try:
        import pandas as pd
        if pd.isna(v):
            return ""
    except (TypeError, ValueError):
        pass
    if hasattr(v, "isoformat"):
        return v.isoformat()[:19].replace("T00:00:00", "")
    import numbers
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, numbers.Integral):
        return f"{int(v):,}"
    if isinstance(v, numbers.Real):
        v = float(v)
        return f"{v:,.2f}".rstrip("0").rstrip(".") if not v.is_integer() else f"{int(v):,}"
    return str(v)


def dataframe_summary_text(df, sheet: str) -> str:
    """One text element describing the whole table so aggregate questions
    ("what is the total invoice amount?") are answerable by retrieval."""
    import pandas as pd

    lines = [f"Dataset summary for sheet '{sheet}': {len(df):,} rows and {df.shape[1]} columns.",
             "Columns: " + ", ".join(f"{c} ({t})" for c, t in df.dtypes.astype(str).items()) + "."]
    for col in df.select_dtypes("number").columns:
        s = df[col].dropna()
        if s.empty:
            continue
        lines.append(
            f"Column '{col}': total {_fmt(s.sum())}, average {_fmt(s.mean())}, "
            f"minimum {_fmt(s.min())}, maximum {_fmt(s.max())}, {s.count():,} values."
        )
    for col in df.select_dtypes(exclude="number").columns:
        s = df[col].dropna().astype(str)
        if s.empty:
            continue
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            lines.append(f"Column '{col}': dates from {_fmt(df[col].min())} to {_fmt(df[col].max())}.")
            continue
        top = s.value_counts().head(5)
        if s.nunique() <= max(20, len(s) * 0.5):
            lines.append(
                f"Column '{col}': {s.nunique():,} distinct values; most common: "
                + ", ".join(f"{k} ({v})" for k, v in top.items()) + "."
            )
    return "\n".join(lines)


def load_structured(path: Path, name: str) -> LoadedDocument:
    from src.data_quality.cleaner import DataFrameCleaner

    doc = LoadedDocument(name=name, kind=path.suffix.lower().lstrip("."), category="structured")
    max_rows = int(cfg("pipeline.ingestion.max_rows_to_index", 5000))
    cleaner = DataFrameCleaner()

    for sheet_idx, (sheet, raw) in enumerate(_read_tabular(path).items(), start=1):
        df, report = cleaner.clean(raw)
        doc.dataframes[str(sheet)] = df
        doc.quality[str(sheet)] = report

        doc.elements.append(_el(name, sheet_idx, "summary", dataframe_summary_text(df, str(sheet)),
                                sheet=str(sheet)))
        for i, row in enumerate(df.head(max_rows).itertuples(index=False), start=1):
            pairs = [f"{c}: {_fmt(v)}" for c, v in zip(df.columns, row) if _fmt(v) != ""]
            doc.elements.append(_el(name, sheet_idx, "record", f"Row {i} — " + " | ".join(pairs),
                                    sheet=str(sheet), row=i))
        if len(df) > max_rows:
            report["rows_not_indexed"] = len(df) - max_rows

        doc.tables.append({
            "table_id": f"{Path(name).stem}_{sheet}",
            "page": sheet_idx,
            "headers": [str(c) for c in df.columns],
            "rows": [[_fmt(v) for v in r] for r in df.head(max_rows).itertuples(index=False)],
        })
    return doc


# ======================================================================
# Semi-structured
# ======================================================================

def _flatten(obj: Any, prefix: str = "") -> list[str]:
    lines: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            lines += _flatten(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, list):
        if obj and all(not isinstance(x, (dict, list)) for x in obj):
            lines.append(f"{prefix}: {', '.join(map(str, obj))}")
        else:
            for i, v in enumerate(obj):
                lines += _flatten(v, f"{prefix}[{i}]")
    elif obj is not None:
        lines.append(f"{prefix}: {obj}")
    return lines


def _records_to_doc(records: list[dict], name: str, kind: str) -> LoadedDocument:
    """A list of JSON objects is really a table — reuse the structured path."""
    import pandas as pd

    tmp = LoadedDocument(name=name, kind=kind, category="semi_structured")
    df = pd.json_normalize(records)
    from src.data_quality.cleaner import DataFrameCleaner
    df, report = DataFrameCleaner().clean(df)
    tmp.dataframes["data"] = df
    tmp.quality["data"] = report
    tmp.elements.append(_el(name, 1, "summary", dataframe_summary_text(df, "data")))
    max_rows = int(cfg("pipeline.ingestion.max_rows_to_index", 5000))
    for i, row in enumerate(df.head(max_rows).itertuples(index=False), start=1):
        pairs = [f"{c}: {_fmt(v)}" for c, v in zip(df.columns, row) if _fmt(v) != ""]
        tmp.elements.append(_el(name, 1, "record", f"Record {i} — " + " | ".join(pairs), row=i))
    tmp.tables.append({"table_id": Path(name).stem, "page": 1,
                       "headers": [str(c) for c in df.columns],
                       "rows": [[_fmt(v) for v in r] for r in df.head(max_rows).itertuples(index=False)]})
    return tmp


def _tree_to_doc(data: Any, name: str, kind: str) -> LoadedDocument:
    doc = LoadedDocument(name=name, kind=kind, category="semi_structured")
    if isinstance(data, dict):
        for i, (k, v) in enumerate(data.items(), start=1):
            text = "\n".join(_flatten(v, str(k)))
            if text:
                doc.elements.append(_el(name, i, "paragraph", text, key=str(k)))
    else:
        text = "\n".join(_flatten(data, "root"))
        doc.elements.append(_el(name, 1, "paragraph", text))
    return doc


class _HTMLText(HTMLParser):
    _SKIP = {"script", "style", "noscript", "head"}
    _BLOCK = {"p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "br", "table"}

    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip += 1
        elif tag in self._BLOCK:
            self.parts.append("\n\n")
        elif tag in ("td", "th"):
            self.parts.append(" | ")

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def load_semi_structured(path: Path, name: str) -> LoadedDocument:
    ext = path.suffix.lower()
    kind = ext.lstrip(".")

    if ext == ".json":
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    elif ext == ".jsonl":
        data = [json.loads(l) for l in path.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
    elif ext in (".yaml", ".yml"):
        import yaml
        data = yaml.safe_load(path.read_text(encoding="utf-8", errors="replace"))
    elif ext == ".xml":
        # defusedxml rejects entity-expansion ("billion laughs"), external
        # entities (XXE) and DTD tricks in untrusted uploads.
        try:
            from defusedxml.ElementTree import parse as safe_parse
        except ImportError as exc:
            raise RuntimeError("Reading .xml safely needs `pip install defusedxml`.") from exc
        root = safe_parse(str(path), forbid_dtd=True).getroot()

        def to_dict(node):
            children = list(node)
            d: dict[str, Any] = dict(node.attrib)
            if node.text and node.text.strip():
                d["text"] = node.text.strip()
            for c in children:
                d.setdefault(c.tag, []).append(to_dict(c))
            d = {k: (v[0] if isinstance(v, list) and len(v) == 1 else v) for k, v in d.items()}
            return d.get("text", d) if list(d.keys()) == ["text"] else d

        data = {root.tag: to_dict(root)}
    elif ext in (".html", ".htm"):
        parser = _HTMLText()
        parser.feed(path.read_text(encoding="utf-8", errors="replace"))
        text = "".join(parser.parts)
        return _text_to_doc(text, name, kind, "semi_structured")
    else:
        raise ValueError(f"Unsupported semi-structured file: {path}")

    # A list of flat objects -> table
    if isinstance(data, list) and data and all(isinstance(x, dict) for x in data):
        return _records_to_doc(data, name, kind)
    # {"items": [ {...}, ... ]} -> table of the dominant list
    if isinstance(data, dict):
        lists = [v for v in data.values() if isinstance(v, list) and v and all(isinstance(x, dict) for x in v)]
        if len(data) == 1 and lists:
            return _records_to_doc(lists[0], name, kind)
    return _tree_to_doc(data, name, kind)


# ======================================================================
# Unstructured — text
# ======================================================================

def _text_to_doc(text: str, name: str, kind: str, category: str = "unstructured") -> LoadedDocument:
    doc = LoadedDocument(name=name, kind=kind, category=category)
    # Approximate "pages" of ~3000 characters so citations stay meaningful
    page, chars = 1, 0
    for para in [p.strip() for p in text.split("\n\n")]:
        if not para:
            continue
        doc.elements.append(_el(name, page, "paragraph", para))
        chars += len(para)
        if chars >= 3000:
            page, chars = page + 1, 0
    return doc


def load_text(path: Path, name: str) -> LoadedDocument:
    ext = path.suffix.lower()
    if ext == ".docx":
        try:
            import docx  # python-docx
        except ImportError as exc:
            raise RuntimeError("Reading .docx needs `pip install python-docx`.") from exc
        d = docx.Document(str(path))
        doc = _text_to_doc("\n\n".join(p.text for p in d.paragraphs), name, "docx")
        for t_idx, table in enumerate(d.tables, start=1):
            rows = [[c.text.strip() for c in r.cells] for r in table.rows]
            if not rows:
                continue
            doc.tables.append({"table_id": f"table_{t_idx}", "page": 1, "headers": rows[0], "rows": rows[1:]})
            text = "\n".join(" | ".join(r) for r in rows)
            doc.elements.append(_el(name, 1, "table", f"Table {t_idx}:\n{text}"))
        return doc
    return _text_to_doc(path.read_text(encoding="utf-8", errors="replace"), name, ext.lstrip("."))


# ======================================================================
# Unstructured — images / audio / video (OpenAI vision + Whisper)
# ======================================================================

_VISION_PROMPT = (
    "Describe this image for a document search index. First transcribe any visible "
    "text exactly (OCR). Then explain in 2-4 sentences what the image shows, including "
    "every number, label, axis, legend or table value that is visible."
)


def describe_image(image_path: str | Path) -> str:
    from openai import OpenAI

    mime = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".gif": "image/gif",
            ".webp": "image/webp"}.get(Path(image_path).suffix.lower())
    data = Path(image_path).read_bytes()
    if mime is None:  # e.g. .bmp -> convert to PNG
        from io import BytesIO
        from PIL import Image
        buf = BytesIO()
        Image.open(image_path).convert("RGB").save(buf, format="PNG")
        data, mime = buf.getvalue(), "image/png"

    b64 = base64.b64encode(data).decode()
    resp = OpenAI(timeout=120, max_retries=1).chat.completions.create(
        model=cfg("models.llm.vision_model", "gpt-4o"),
        messages=[{"role": "user", "content": [
            {"type": "text", "text": _VISION_PROMPT},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}", "detail": "high"}},
        ]}],
        max_tokens=500,
        temperature=0,
    )
    return resp.choices[0].message.content.strip()


def load_image(path: Path, name: str) -> LoadedDocument:
    doc = LoadedDocument(name=name, kind="image", category="unstructured")
    meaning = describe_image(path)
    doc.images.append({"image": name, "meaning": meaning})
    doc.elements.append(_el(name, 1, "figure", meaning))
    return doc


def transcribe_audio(path: Path) -> list[dict]:
    """Whisper transcription -> [{"start", "end", "text"}] segments."""
    from openai import OpenAI

    if path.stat().st_size > 25 * 1024 * 1024:
        raise ValueError("Audio file exceeds Whisper's 25 MB limit — split or compress it first.")
    with open(path, "rb") as f:
        resp = OpenAI(timeout=600, max_retries=1).audio.transcriptions.create(   # long audio is genuinely slow
            model=cfg("models.audio.transcription_model", "whisper-1"),
            file=f,
            response_format="verbose_json",
        )
    def _get(seg, key, default):
        return seg.get(key, default) if isinstance(seg, dict) else getattr(seg, key, default)

    segments = getattr(resp, "segments", None) or []
    if segments:
        return [{"start": float(_get(s, "start", 0.0)),
                 "end": float(_get(s, "end", 0.0)),
                 "text": str(_get(s, "text", "")).strip()}
                for s in segments]
    return [{"start": 0.0, "end": 0.0, "text": resp.text}]


def _segments_to_elements(doc: LoadedDocument, segments: list[dict], window_sec: float = 60.0) -> None:
    """Group transcript segments into ~1-minute 'pages' (page = minute index)."""
    buf, start = [], None
    for seg in segments:
        start = seg["start"] if start is None else start
        buf.append(seg["text"])
        if seg["end"] - start >= window_sec:
            page = int(start // window_sec) + 1
            doc.elements.append(_el(doc.name, page, "transcript", " ".join(buf),
                                    start_sec=round(start, 1), end_sec=round(seg["end"], 1)))
            buf, start = [], None
    if buf:
        page = int((start or 0) // window_sec) + 1
        doc.elements.append(_el(doc.name, page, "transcript", " ".join(buf),
                                start_sec=round(start or 0, 1), end_sec=round(segments[-1]["end"], 1)))


def load_audio(path: Path, name: str) -> LoadedDocument:
    doc = LoadedDocument(name=name, kind="audio", category="unstructured")
    _segments_to_elements(doc, transcribe_audio(path))
    return doc


def load_video(path: Path, name: str) -> LoadedDocument:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Video ingestion needs ffmpeg on PATH (it is installed in the Docker image).")

    doc = LoadedDocument(name=name, kind="video", category="unstructured")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        # 1. Soundtrack -> transcript
        audio = tmp / "audio.mp3"
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(path), "-vn", "-ac", "1",
                        "-ar", "16000", "-b:a", "48k", str(audio)], check=False)
        if audio.exists() and audio.stat().st_size > 0:
            _segments_to_elements(doc, transcribe_audio(audio))

        # 2. Key frames -> vision descriptions
        interval = int(cfg("pipeline.ingestion.video_frame_interval_sec", 30))
        max_frames = int(cfg("pipeline.ingestion.max_video_frames", 5))
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(path), "-vf", f"fps=1/{interval}",
                        "-frames:v", str(max_frames), str(tmp / "frame_%03d.png")], check=False)
        for i, frame in enumerate(sorted(tmp.glob("frame_*.png"))):
            meaning = describe_image(frame)
            ts = i * interval
            doc.images.append({"image": f"{name}@{ts}s", "meaning": meaning})
            doc.elements.append(_el(name, int(ts // 60) + 1, "figure",
                                    f"Video frame at {ts}s: {meaning}", timestamp_sec=ts))
    return doc


# ======================================================================
# Dispatcher
# ======================================================================

def load_file(path: str | Path, display_name: str | None = None) -> LoadedDocument:
    path = Path(path)
    name = display_name or path.name
    ext = path.suffix.lower()

    if ext in STRUCTURED_EXT:
        return load_structured(path, name)
    if ext in SEMI_STRUCTURED_EXT:
        return load_semi_structured(path, name)
    if ext in TEXT_EXT:
        return load_text(path, name)
    if ext in IMAGE_EXT:
        return load_image(path, name)
    if ext in AUDIO_EXT:
        return load_audio(path, name)
    if ext in VIDEO_EXT:
        return load_video(path, name)
    if ext in PDF_EXT:
        raise ValueError("PDF files go through src.pipeline.pdf_pipeline, not load_file().")
    raise ValueError(f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXT))}")
