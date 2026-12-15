"""
Auto-dashboard  (Problem statement: "upload data -> it creates the dashboard")
===============================================================================
Builds a JSON dashboard spec for every indexed document.  The web UI
(frontend/index.html) renders it as KPI tiles + charts.

Tabular data (CSV / Excel / Parquet / JSON records):
    KPIs     rows, columns, missing %, duplicates removed
    charts   numeric column totals, distribution of the main numeric column,
             top categories, trend over time when a date column exists
Documents (PDF / text / images / audio / video):
    KPIs     pages, chunks, words, tables, figures
    charts   content by source type, words per page, top keywords
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from src.chunking.strategies import _STOPWORDS

_MAX_BARS = 12


def _num(v) -> float | None:
    try:
        f = float(v)
        return None if f != f else round(f, 4)  # NaN -> None
    except (TypeError, ValueError):
        return None


def _kpi(label: str, value: Any, fmt: str = "number") -> dict:
    return {"label": label, "value": value, "format": fmt}


def profile_dataframe(df, quality: dict | None = None, sheet: str = "data") -> dict:
    import numpy as np
    import pandas as pd

    quality = quality or {}
    numeric = list(df.select_dtypes("number").columns)
    datetimes = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    categorical = [c for c in df.columns if c not in numeric and c not in datetimes
                   and 1 < df[c].nunique(dropna=True) <= max(30, int(len(df) * 0.2))]

    missing_pct = round(float(df.isna().mean().mean() * 100), 1) if df.size else 0.0
    kpis = [
        _kpi("Rows", int(len(df))),
        _kpi("Columns", int(df.shape[1])),
        _kpi("Missing values", missing_pct, "percent"),
        _kpi("Duplicate rows removed", int(quality.get("removed_duplicate_rows", 0))),
    ]
    for col in numeric[:2]:
        kpis.append(_kpi(f"Total {col}", _num(df[col].sum()), "number"))

    charts: list[dict] = []

    if numeric:
        main = max(numeric, key=lambda c: df[c].abs().sum())
        values = df[main].dropna()
        if len(values) > 1 and values.nunique() > 1:
            counts, edges = np.histogram(values, bins=min(10, values.nunique()))
            charts.append({
                "type": "bar", "title": f"Distribution of {main}", "x_label": main, "y_label": "Rows",
                "labels": [f"{edges[i]:,.0f}–{edges[i + 1]:,.0f}" for i in range(len(counts))],
                "series": [{"name": "Rows", "values": [int(c) for c in counts]}],
            })

        if categorical:
            cat = categorical[0]
            grouped = df.groupby(cat, dropna=True)[main].sum().sort_values(ascending=False).head(_MAX_BARS)
            charts.append({
                "type": "bar", "title": f"{main} by {cat}", "x_label": cat, "y_label": main, "horizontal": True,
                "labels": [str(k) for k in grouped.index],
                "series": [{"name": main, "values": [_num(v) for v in grouped.values]}],
            })

        if datetimes:
            dcol = datetimes[0]
            ts = df[[dcol, main]].dropna()
            if not ts.empty:
                span_days = (ts[dcol].max() - ts[dcol].min()).days
                freq = "D" if span_days <= 62 else "W" if span_days <= 365 else "MS"
                series = ts.set_index(dcol)[main].resample(freq).sum()
                charts.append({
                    "type": "line", "title": f"{main} over time", "x_label": dcol, "y_label": main,
                    "labels": [d.strftime("%Y-%m-%d") for d in series.index],
                    "series": [{"name": main, "values": [_num(v) for v in series.values]}],
                })

    for cat in categorical[:2]:
        top = df[cat].astype(str).value_counts().head(_MAX_BARS)
        charts.append({
            "type": "bar", "title": f"Most common {cat}", "x_label": cat, "y_label": "Rows", "horizontal": True,
            "labels": [str(k) for k in top.index],
            "series": [{"name": "Rows", "values": [int(v) for v in top.values]}],
        })

    columns = []
    for c in df.columns:
        info = {"name": str(c), "dtype": str(df[c].dtype),
                "missing_pct": round(float(df[c].isna().mean() * 100), 1),
                "distinct": int(df[c].nunique(dropna=True))}
        if c in numeric:
            s = df[c].dropna()
            if not s.empty:
                info.update(min=_num(s.min()), max=_num(s.max()), mean=_num(s.mean()), sum=_num(s.sum()))
        columns.append(info)

    preview = df.head(20).astype(object).where(df.head(20).notna(), None)
    return {
        "kind": "tabular",
        "sheet": sheet,
        "kpis": kpis,
        "charts": charts,
        "columns": columns,
        "preview": {"headers": [str(c) for c in df.columns],
                    "rows": [[None if v is None else str(v) for v in r] for r in preview.values.tolist()]},
        "quality": quality,
    }


def profile_document(elements: list[dict], chunks: list[dict], stats: dict | None = None,
                     quality: dict | None = None) -> dict:
    stats = stats or {}
    words_per_page: Counter = Counter()
    by_source: Counter = Counter()
    terms: Counter = Counter()
    for e in elements:
        text = e.get("meaning", "") or ""
        words = text.split()
        words_per_page[e.get("page") or 1] += len(words)
        by_source[e.get("source", "paragraph")] += 1
        terms.update(w for w in re.findall(r"[a-z][a-z]{3,}", text.lower()) if w not in _STOPWORDS)

    pages = stats.get("pages") or (max(words_per_page) if words_per_page else 0)
    kpis = [
        _kpi("Pages / sections", int(pages)),
        _kpi("Chunks indexed", len(chunks)),
        _kpi("Words", int(sum(words_per_page.values()))),
    ]
    if "tables" in stats:
        kpis.append(_kpi("Tables", int(stats.get("tables", 0)) + int(stats.get("borderless_tables", 0))))
    if "figures" in stats:
        kpis.append(_kpi("Figures", int(stats.get("figures", 0))))
    if "charts" in stats:
        kpis.append(_kpi("Charts", int(stats.get("charts", 0))))

    charts = []
    if by_source:
        src = by_source.most_common(_MAX_BARS)
        charts.append({"type": "bar", "title": "Content by type", "x_label": "Type", "y_label": "Elements",
                       "horizontal": True, "labels": [k for k, _ in src],
                       "series": [{"name": "Elements", "values": [v for _, v in src]}]})
    if len(words_per_page) > 1:
        ordered = sorted(words_per_page.items())
        charts.append({"type": "bar", "title": "Words per page", "x_label": "Page", "y_label": "Words",
                       "labels": [str(k) for k, _ in ordered],
                       "series": [{"name": "Words", "values": [v for _, v in ordered]}]})
    if terms:
        top = terms.most_common(_MAX_BARS)
        charts.append({"type": "bar", "title": "Top keywords", "x_label": "Keyword", "y_label": "Mentions",
                       "horizontal": True, "labels": [k for k, _ in top],
                       "series": [{"name": "Mentions", "values": [v for _, v in top]}]})
    chunk_types = Counter(c.get("chunk_type", "unknown") for c in chunks)
    if chunk_types:
        top = chunk_types.most_common(_MAX_BARS)
        charts.append({"type": "bar", "title": "Chunks by topic", "x_label": "Topic", "y_label": "Chunks",
                       "horizontal": True, "labels": [str(k) for k, _ in top],
                       "series": [{"name": "Chunks", "values": [v for _, v in top]}]})

    return {"kind": "document", "kpis": kpis, "charts": charts, "quality": quality or {}}
