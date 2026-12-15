import json
from pathlib import Path

# Layout element types that carry document content.  Headers / footers are
# excluded (running boilerplate); the data-quality step removes any that slip
# through.
_TEXT_TYPES = {
    "paragraph": "paragraph",
    "title": "title",
    "table": "table",
    "figure_caption": "figure_caption",
}


class MeaningGenerator:
    """
    Stage 7 — merges every extracted source (layout text, tables, figure
    captions, chart interpretations) into one list of semantic meanings:

        {"page": 3, "source": "paragraph", "meaning": "..."}
    """

    def __init__(self):
        pass

    def paragraph_meaning(self, text):
        # Keep the full text — chunking (Stage 8) handles size limits.
        # (Earlier versions truncated to 300 chars and silently lost content.)
        return (text or "").strip()

    def table_meaning(self, table):
        headers = [h for h in table.get("headers", []) if str(h).strip()]
        rows = table.get("rows", []) or []

        if not headers and not rows:
            return ""

        lines = []
        if headers:
            lines.append("Table columns: " + " | ".join(map(str, headers)))
        for row in rows:
            cells = [str(c) for c in row if str(c).strip()]
            if not cells:
                continue
            if headers and len(row) == len(headers):
                lines.append("; ".join(f"{h}: {v}" for h, v in zip(headers, row) if str(v).strip()))
            else:
                lines.append(" | ".join(cells))
        return "\n".join(lines)

    def figure_meaning(self, figure):

        return figure.get(
            "semantic_meaning",
            figure.get(
                "caption",
                ""
            )
        )

    def chart_meaning(self, chart):
        caption = chart.get("caption", "")
        meaning = chart.get("business_meaning", "Business chart")
        return f"{meaning} {caption}".strip()

    def generate(
        self,
        layout_path,
        figure_path,
        chart_path,
        output_path,
        tables_path=None,
    ):

        results = []

        with open(layout_path, "r", encoding="utf-8") as f:
            layout = json.load(f)

        for page in layout["pages"]:
            for element in page["elements"]:
                source = _TEXT_TYPES.get(element["type"])
                if source is None:
                    continue
                text = self.paragraph_meaning(element.get("text", ""))
                if text:
                    results.append({"page": page["page"], "source": source, "meaning": text})

        # Bordered tables detected by the Table Transformer (content filled from the PDF text layer)
        if tables_path and Path(tables_path).exists():
            with open(tables_path, "r", encoding="utf-8") as f:
                tables = json.load(f)
            for table in tables:
                text = self.table_meaning(table)
                if text:
                    results.append({"page": table["page"], "source": "table", "meaning": text})

        if Path(figure_path).exists():
            with open(figure_path, "r", encoding="utf-8") as f:
                figures = json.load(f)
            for fig in figures:
                results.append({"page": fig["page"], "source": "figure", "meaning": self.figure_meaning(fig)})

        if Path(chart_path).exists():
            with open(chart_path, "r", encoding="utf-8") as f:
                charts = json.load(f)
            for chart in charts:
                results.append({"page": chart["page"], "source": "chart", "meaning": self.chart_meaning(chart)})

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=4, ensure_ascii=False)

        return results


if __name__ == "__main__":

    generator = MeaningGenerator()

    generator.generate(
        "data/intermediate/layout_detection.json",
        "data/intermediate/figure_semantics.json",
        "data/intermediate/chart_meanings.json",
        "data/intermediate/semantic_meanings.json",
        tables_path="data/extracted_tables/tables.json",
    )
