"""
Data Quality Checks & Cleaning  (Step 7)
========================================

TextCleaner      — for extracted text elements (PDF paragraphs, transcripts,
                   captions, records).  Every element is a dict with at least
                   {"page", "source", "meaning"}.

    * Unicode normalisation (NFKC), ligatures, non-breaking spaces
    * Control-character removal and whitespace collapsing
    * Boilerplate removal  — short lines repeated on many pages
                             (running headers / footers / page numbers)
    * Garbage filtering    — too short or mostly non-alphanumeric
    * De-duplication       — exact duplicates (case / space insensitive)

DataFrameCleaner — for structured data (CSV / Excel / Parquet / JSON records)

    * Clean + de-duplicate column names
    * Drop fully-empty rows and columns
    * Strip whitespace in text cells
    * Convert numeric-looking text columns ("$1,200", "15%") to numbers
    * Parse date-like columns
    * Drop duplicate rows
    * Missing-value report per column

Both cleaners return (cleaned_data, quality_report).
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Any

from src.utils.config import cfg

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE = re.compile(r"[ \t  -​]+")
_MULTI_NEWLINE = re.compile(r"\n{3,}")
_PAGE_NUMBER = re.compile(r"^(page\s*)?\d{1,4}(\s*(of|/)\s*\d{1,4})?$", re.I)
_LIGATURES = {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl"}


def normalize_text(text: str) -> str:
    if not text:
        return ""
    for k, v in _LIGATURES.items():
        text = text.replace(k, v)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS.sub("", text)
    text = _MULTI_SPACE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _MULTI_NEWLINE.sub("\n\n", text)
    return text.strip()


def garbage_ratio(text: str) -> float:
    if not text:
        return 1.0
    useful = sum(c.isalnum() or c.isspace() for c in text)
    return 1 - useful / len(text)


class TextCleaner:

    def __init__(
        self,
        min_chars: int | None = None,
        max_garbage_ratio: float | None = None,
        boilerplate_page_ratio: float | None = None,
        drop_duplicates: bool | None = None,
    ):
        self.min_chars = min_chars if min_chars is not None else cfg("pipeline.quality.min_chars", 3)
        self.max_garbage_ratio = (
            max_garbage_ratio if max_garbage_ratio is not None
            else cfg("pipeline.quality.max_garbage_ratio", 0.5)
        )
        self.boilerplate_page_ratio = (
            boilerplate_page_ratio if boilerplate_page_ratio is not None
            else cfg("pipeline.quality.boilerplate_page_ratio", 0.5)
        )
        self.drop_duplicates = (
            drop_duplicates if drop_duplicates is not None
            else cfg("pipeline.quality.drop_duplicates", True)
        )

    # ------------------------------------------------------------------

    def _boilerplate(self, elements: list[dict]) -> set[str]:
        """Short texts that repeat on many distinct pages = headers/footers."""
        pages = {e.get("page") for e in elements}
        if len(pages) < 3:
            return set()
        seen_on: dict[str, set] = {}
        for e in elements:
            key = e["meaning"].lower()
            if len(key) <= 120:
                seen_on.setdefault(key, set()).add(e.get("page"))
        threshold = max(2, int(len(pages) * self.boilerplate_page_ratio))
        return {k for k, p in seen_on.items() if len(p) >= threshold}

    def clean(self, elements: list[dict]) -> tuple[list[dict], dict]:
        report = Counter(input=len(elements))

        normalised = []
        for e in elements:
            item = dict(e)
            item["meaning"] = normalize_text(str(item.get("meaning", "")))
            if _PAGE_NUMBER.match(item["meaning"]):
                report["removed_page_numbers"] += 1
                continue
            if len(item["meaning"]) < self.min_chars:
                report["removed_empty"] += 1
                continue
            # Tables / records are mostly numbers and symbols — don't treat as garbage
            if item.get("source") not in ("table", "record", "summary") and \
                    garbage_ratio(item["meaning"]) > self.max_garbage_ratio:
                report["removed_garbage"] += 1
                continue
            normalised.append(item)

        boiler = self._boilerplate(normalised)
        cleaned, seen = [], set()
        for item in normalised:
            key = item["meaning"].lower()
            if key in boiler:
                report["removed_boilerplate"] += 1
                continue
            dedupe_key = (re.sub(r"\s+", " ", key), item.get("document"))
            if self.drop_duplicates and dedupe_key in seen:
                report["removed_duplicates"] += 1
                continue
            seen.add(dedupe_key)
            cleaned.append(item)

        report["output"] = len(cleaned)
        report = dict(report)
        report["kept_pct"] = round(100 * len(cleaned) / max(1, len(elements)), 1)
        report["by_source"] = dict(Counter(e.get("source", "unknown") for e in cleaned))
        return cleaned, report


# ======================================================================
# Structured data
# ======================================================================

_NUMERIC_JUNK = re.compile(r"[,\s$€£₹%]")
_DATE_HINT = re.compile(r"date|time|day|month|year|created|updated|_at$|_on$", re.I)


class DataFrameCleaner:

    def __init__(self, numeric_threshold: float = 0.9):
        self.numeric_threshold = numeric_threshold

    @staticmethod
    def _clean_columns(columns) -> list[str]:
        out, counts = [], Counter()
        for i, c in enumerate(columns):
            name = normalize_text(str(c)) or f"column_{i + 1}"
            if name.lower().startswith("unnamed:"):
                name = f"column_{i + 1}"
            counts[name] += 1
            out.append(name if counts[name] == 1 else f"{name}_{counts[name]}")
        return out

    def clean(self, df) -> tuple[Any, dict]:
        import pandas as pd

        report: dict[str, Any] = {"rows_in": int(len(df)), "columns_in": int(df.shape[1])}
        df = df.copy()
        df.columns = self._clean_columns(df.columns)

        # Drop fully empty rows / columns
        before_cols = set(df.columns)
        df = df.dropna(axis=1, how="all")
        report["dropped_empty_columns"] = sorted(before_cols - set(df.columns))
        rows_before = len(df)
        df = df.dropna(axis=0, how="all")
        report["dropped_empty_rows"] = rows_before - len(df)

        converted_numeric, converted_dates = [], []
        for col in df.columns:
            # pandas < 3 stores text as object, pandas >= 3 as the "str" dtype
            if not (pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col])):
                continue
            s = df[col].astype("string").str.strip()
            s = s.replace({"": pd.NA, "nan": pd.NA, "NaN": pd.NA, "None": pd.NA, "null": pd.NA, "N/A": pd.NA, "-": pd.NA})
            df[col] = s.astype(object).where(s.notna(), None)

            non_null = s.dropna()
            if non_null.empty:
                continue

            numeric = pd.to_numeric(non_null.str.replace(_NUMERIC_JUNK, "", regex=True), errors="coerce")
            if numeric.notna().mean() >= self.numeric_threshold:
                df[col] = pd.to_numeric(s.str.replace(_NUMERIC_JUNK, "", regex=True), errors="coerce")
                converted_numeric.append(col)
                continue

            if _DATE_HINT.search(col):
                dates = pd.to_datetime(non_null, errors="coerce", format="mixed")
                if dates.notna().mean() >= self.numeric_threshold:
                    df[col] = pd.to_datetime(s, errors="coerce", format="mixed")
                    converted_dates.append(col)

        report["converted_numeric"] = converted_numeric
        report["converted_dates"] = converted_dates

        rows_before = len(df)
        try:
            df = df.drop_duplicates()
        except TypeError:  # unhashable cells (lists / dicts from JSON)
            df = df.loc[~df.astype(str).duplicated()]
        report["removed_duplicate_rows"] = rows_before - len(df)
        df = df.reset_index(drop=True)

        report["rows_out"] = int(len(df))
        report["columns_out"] = int(df.shape[1])
        report["missing_pct"] = {
            c: round(float(df[c].isna().mean() * 100), 1) for c in df.columns
        }
        report["dtypes"] = {c: str(t) for c, t in df.dtypes.items()}
        return df, report
