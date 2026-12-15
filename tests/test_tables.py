import pytest

pytest.importorskip("fitz")

from src.semantic_layer.meaning_generator import MeaningGenerator
from src.table_detector.borderless_detector import BorderlessTableDetector


def _word(x0, y0, text):
    return (x0, y0, x0 + 5 * len(text), y0 + 10, text, 0, 0, 0)


def test_borderless_rows_and_regions():
    det = BorderlessTableDetector(min_rows=3, min_columns=2)
    words = [_word(10, 100, "Age"), _word(80, 100, "Premium"),
             _word(10, 120, "45"), _word(80, 120, "$1,200"),
             _word(10, 140, "55"), _word(80, 140, "$2,100"),
             _word(10, 300, "Footnote")]
    rows = det.group_rows(words)
    assert [len(r) for r in rows] == [2, 2, 2, 1]
    regions = det.group_table_regions(rows)
    assert len(regions) == 1
    headers, data = det.extract_rows(regions[0])
    assert headers == ["Age", "Premium"]
    assert data == [["45", "$1,200"], ["55", "$2,100"]]


def test_table_meaning_uses_headers_and_rows():
    text = MeaningGenerator().table_meaning({"headers": ["Age", "Premium"], "rows": [["45", "$1,200"]]})
    assert "Table columns: Age | Premium" in text
    assert "Age: 45; Premium: $1,200" in text
