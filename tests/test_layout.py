import json

import pytest

pytest.importorskip("fitz")

from src.layout_detector.detector import LayoutDetector
from src.semantic_layer.meaning_generator import MeaningGenerator


def test_classify_block_regions():
    det = LayoutDetector()
    W, H = 600, 800
    assert det.classify_block("Company name", (0, 10, 100, 30), W, H) == "header"
    assert det.classify_block("Page 3", (0, 780, 100, 795), W, H) == "footer"
    assert det.classify_block("Monthly premium 1200 1500 1800 2100 $", (0, 300, 100, 320), W, H) == "table"
    assert det.classify_block("A long descriptive sentence that keeps going for many words here.",
                              (0, 300, 100, 320), W, H) == "paragraph"


def test_meaning_generator_keeps_full_text_and_tables(tmp_path):
    long_text = "word " * 200
    layout = {"pages": [{"page": 1, "elements": [
        {"type": "paragraph", "text": long_text},
        {"type": "table", "text": "Age 45 Premium $1,200"},
        {"type": "header", "text": "Running header"},
    ]}]}
    (tmp_path / "layout.json").write_text(json.dumps(layout))
    meanings = MeaningGenerator().generate(tmp_path / "layout.json", tmp_path / "none.json",
                                           tmp_path / "none.json", tmp_path / "out.json")
    assert [m["source"] for m in meanings] == ["paragraph", "table"]
    assert meanings[0]["meaning"] == long_text.strip()        # no 300-char truncation
