"""
Upload validation  (finding 8 — APP-09, RAG-01/02/03)
=====================================================
Runs on every uploaded file BEFORE any parser touches it:

  1. Content signature   the bytes must match the extension (a renamed .exe
                         posing as .pdf is rejected); text formats must be
                         valid text with no NUL bytes
  2. Archive bombs       docx / xlsx (zip): uncompressed size, ratio, entry count
  3. PDF limits          page count, encrypted files
  4. Image limits        decompression-bomb pixel limit, integrity check
  5. Malware scan        ClamAV (clamdscan / clamscan) when installed — "auto",
                         mandatory with malware_scan: required

Raises UploadRejected (a ValueError, so the API answers 400 with the reason).
"""

from __future__ import annotations

import shutil
import subprocess
import zipfile
from pathlib import Path

from src.utils.config import cfg


class UploadRejected(ValueError):
    pass


_TEXT_EXT = {".csv", ".tsv", ".json", ".jsonl", ".xml", ".html", ".htm", ".yaml", ".yml", ".txt", ".md"}
_ZIP_EXT = {".docx", ".xlsx"}


def _head(path: Path, n: int = 4096) -> bytes:
    with open(path, "rb") as f:
        return f.read(n)


def _is_mp3(h: bytes) -> bool:
    return h.startswith(b"ID3") or (len(h) > 1 and h[0] == 0xFF and (h[1] & 0xE0) == 0xE0)


def _is_iso_media(h: bytes) -> bool:            # mp4 / mov / m4a
    return len(h) >= 12 and h[4:8] in (b"ftyp", b"moov", b"wide", b"mdat", b"free", b"skip")


_SIGNATURES = {
    ".pdf": lambda h: b"%PDF-" in h[:1024],
    ".png": lambda h: h.startswith(b"\x89PNG\r\n\x1a\n"),
    ".jpg": lambda h: h.startswith(b"\xff\xd8\xff"),
    ".jpeg": lambda h: h.startswith(b"\xff\xd8\xff"),
    ".gif": lambda h: h[:6] in (b"GIF87a", b"GIF89a"),
    ".webp": lambda h: h[:4] == b"RIFF" and h[8:12] == b"WEBP",
    ".bmp": lambda h: h.startswith(b"BM"),
    ".docx": lambda h: h.startswith(b"PK\x03\x04"),
    ".xlsx": lambda h: h.startswith(b"PK\x03\x04"),
    ".xls": lambda h: h.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"),
    ".parquet": lambda h: h.startswith(b"PAR1"),
    ".wav": lambda h: h[:4] == b"RIFF" and h[8:12] == b"WAVE",
    ".mp3": _is_mp3,
    ".mpga": _is_mp3,
    ".mpeg": lambda h: _is_mp3(h) or h.startswith(b"\x00\x00\x01\xba") or h.startswith(b"\x00\x00\x01\xb3"),
    ".flac": lambda h: h.startswith(b"fLaC"),
    ".ogg": lambda h: h.startswith(b"OggS"),
    ".m4a": _is_iso_media,
    ".mp4": _is_iso_media,
    ".mov": _is_iso_media,
    ".webm": lambda h: h.startswith(b"\x1a\x45\xdf\xa3"),
    ".mkv": lambda h: h.startswith(b"\x1a\x45\xdf\xa3"),
    ".avi": lambda h: h[:4] == b"RIFF" and h[8:12] == b"AVI ",
}


def check_signature(path: Path, ext: str) -> None:
    head = _head(path)
    if not head:
        raise UploadRejected("The file is empty.")
    if ext in _TEXT_EXT:
        sample = _head(path, 65536)
        if b"\x00" in sample:
            raise UploadRejected(f"'{ext}' file contains binary data — it does not look like a text file.")
        try:
            sample.decode("utf-8")
        except UnicodeDecodeError as e:
            # allow a multi-byte character cut at the sample boundary
            if e.start < len(sample) - 4:
                try:
                    sample.decode("cp1252")
                except UnicodeDecodeError:
                    raise UploadRejected(f"'{ext}' file is not valid text.")
        return
    check = _SIGNATURES.get(ext)
    if check and not check(head):
        raise UploadRejected(f"File content does not match its '{ext}' extension.")


def check_zip(path: Path) -> None:
    max_total = int(cfg("security.uploads.max_zip_uncompressed_mb", 500)) * 2**20
    max_ratio = float(cfg("security.uploads.max_zip_ratio", 100))
    max_entries = int(cfg("security.uploads.max_zip_entries", 10000))
    try:
        with zipfile.ZipFile(path) as z:
            infos = z.infolist()
    except zipfile.BadZipFile:
        raise UploadRejected("The file is not a valid Office document (bad zip structure).")
    if len(infos) > max_entries:
        raise UploadRejected(f"Office document has too many parts ({len(infos)}).")
    total = sum(i.file_size for i in infos)
    packed = max(1, sum(i.compress_size for i in infos))
    if total > max_total:
        raise UploadRejected(f"Office document expands to {total // 2**20} MB — over the limit.")
    if total / packed > max_ratio:
        raise UploadRejected("Office document has a suspicious compression ratio (possible zip bomb).")


def check_pdf(path: Path) -> None:
    import fitz

    try:
        doc = fitz.open(str(path))
    except Exception:
        raise UploadRejected("The PDF could not be opened (corrupt file).")
    try:
        if doc.needs_pass and cfg("security.uploads.reject_encrypted_pdf", True):
            raise UploadRejected("Password-protected PDFs are not accepted.")
        max_pages = int(cfg("security.uploads.max_pdf_pages", 1000))
        if len(doc) > max_pages:
            raise UploadRejected(f"PDF has {len(doc)} pages — the limit is {max_pages}.")
    finally:
        doc.close()


def check_image(path: Path) -> None:
    from PIL import Image

    limit = int(cfg("security.uploads.max_image_pixels", 50_000_000))
    Image.MAX_IMAGE_PIXELS = limit
    try:
        with Image.open(path) as im:
            w, h = im.size
            if w * h > limit:
                raise UploadRejected(f"Image is {w}x{h} pixels — over the limit.")
            im.verify()
    except UploadRejected:
        raise
    except Exception:
        raise UploadRejected("The image is corrupt or too large to decode safely.")


def _scanner() -> list[str] | None:
    for exe, args in (("clamdscan", ["--no-summary", "--fdpass"]), ("clamscan", ["--no-summary"])):
        found = shutil.which(exe)
        if found:
            return [found, *args]
    return None


def malware_scan(path: Path) -> str:
    """Returns 'clean', 'skipped' (no scanner, mode auto) or raises UploadRejected."""
    mode = str(cfg("security.uploads.malware_scan", "auto")).lower()
    if mode == "off":
        return "off"
    cmd = _scanner()
    if cmd is None:
        if mode == "required":
            raise UploadRejected("Malware scanning is required but no scanner (ClamAV) is installed.")
        return "skipped"
    try:
        proc = subprocess.run([*cmd, str(path)], capture_output=True, text=True,
                              timeout=int(cfg("security.uploads.malware_scan_timeout_sec", 120)))
    except subprocess.TimeoutExpired:
        raise UploadRejected("Malware scan timed out.")
    if proc.returncode == 1:
        raise UploadRejected("The file was flagged by the malware scanner.")
    if proc.returncode != 0:
        if mode == "required":
            raise UploadRejected("The malware scanner failed; the upload was not accepted.")
        return "scanner_error"
    return "clean"


def validate_upload(path: str | Path, ext: str | None = None) -> dict:
    """Run every check. Returns a small report for the audit log."""
    path = Path(path)
    ext = (ext or path.suffix).lower()

    from src.ingestion.loaders import AUDIO_EXT, IMAGE_EXT, VIDEO_EXT

    if ext in IMAGE_EXT | AUDIO_EXT | VIDEO_EXT and not cfg("security.privacy.allow_external_media_processing", True):
        raise UploadRejected("Image, audio and video uploads are disabled (they are processed by an external API).")

    if cfg("security.uploads.verify_signature", True):
        check_signature(path, ext)
    if ext in _ZIP_EXT:
        check_zip(path)
    if ext == ".pdf":
        check_pdf(path)
    if ext in IMAGE_EXT:
        check_image(path)
    return {"signature": "ok", "malware_scan": malware_scan(path)}
