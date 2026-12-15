"""
PDF extraction — Stages 1-7 of the indexing pipeline.

Moved out of main.py / backend/app.py (which each had a copy) so the CLI and
the API run exactly the same code.  Returns the merged semantic meanings that
the shared indexing pipeline then cleans, chunks, embeds and indexes.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Callable

from src.utils.helpers import save_json

INTERMEDIATE = Path("data/intermediate")
TABLES_DIR = Path("data/extracted_tables")
FIGURES_DIR = Path("data/extracted_figures")
CHARTS_DIR = Path("data/extracted_charts")


@contextmanager
def _no_stage(_label: str):
    yield


def run_pdf_extraction(pdf_path: str | Path, stage: Callable = _no_stage, log: Callable = print) -> tuple[list[dict], dict]:
    pdf = str(pdf_path)
    stage = stage or (lambda _l: nullcontext())

    # STAGE 1 — Page classification
    log("\n[Stage 1] Page Classification...")
    with stage("S01 Page Classification"):
        from src.page_classifier.classifier import PageClassifier
        page_classification = PageClassifier().classify_pdf(pdf)
        save_json(page_classification, INTERMEDIATE / "page_classification.json")
    log(f"  Classified {len(page_classification)} pages")

    # STAGE 2 — Layout detection
    log("\n[Stage 2] Layout Detection...")
    with stage("S02 Layout Detection"):
        from src.layout_detector.detector import LayoutDetector
        detector = LayoutDetector()
        layout = detector.detect_layout(pdf)
        detector.save_results(layout, str(INTERMEDIATE / "layout_detection.json"))
    total_elements = sum(len(p.elements) for p in layout.pages)
    log(f"  Detected {total_elements} elements across {layout.total_pages} pages")

    # STAGE 3 — Bordered + borderless tables (parallel)
    log("\n[Stage 3] Table Detection (bordered + borderless, parallel)...")

    def _bordered():
        from src.table_detector.table_transformer import TableTransformerDetector
        td = TableTransformerDetector()
        t = td.detect_tables(pdf)
        td.save_tables(t, str(TABLES_DIR / "tables.json"))
        return t

    def _borderless():
        from src.table_detector.borderless_detector import BorderlessTableDetector
        bd = BorderlessTableDetector()
        bt = bd.detect(pdf)
        bd.save_results(bt, str(TABLES_DIR / "borderless_tables.json"))
        return bt

    with stage("S03 Table Detection (parallel)"):
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1, f2 = pool.submit(_bordered), pool.submit(_borderless)
            tables, borderless = f1.result(), f2.result()
    log(f"  Bordered tables: {len(tables)} | Borderless tables: {len(borderless)}")

    # STAGE 4a — Figure cropping
    log("\n[Stage 4a] Figure Cropping...")
    with stage("S04a Figure Cropping"):
        from src.figure_detector.figure_cropper import FigureCropper
        cropper = FigureCropper()
        figures = cropper.crop_figures(pdf_path=pdf,
                                       layout_json_path=str(INTERMEDIATE / "layout_detection.json"),
                                       output_dir=str(FIGURES_DIR))
        cropper.save_results(figures, str(FIGURES_DIR / "figures.json"))
    log(f"  Cropped {len(figures)} figures")

    # STAGES 4b + 6a — Captioning + chart detection (parallel)
    log("\n[Stage 4b/6a] Figure Captioning + Chart Detection (parallel)...")

    def _charts():
        from src.chart_understanding.chart_detector import ChartDetector
        cd = ChartDetector()
        ch = cd.detect_charts(pdf_path=pdf, layout_json_path=str(INTERMEDIATE / "layout_detection.json"),
                              output_dir=str(CHARTS_DIR))
        cd.save_results(ch, str(CHARTS_DIR / "charts.json"))
        return ch

    def _captions():
        from src.figure_understanding.image_captioning import ImageCaptioning
        cap = ImageCaptioning()
        caps = cap.process_figures(str(FIGURES_DIR / "figures.json"))
        cap.save_results(caps, str(INTERMEDIATE / "image_captions.json"))
        return caps

    with stage("S04b+S06a Captioning + Chart Detection (parallel)"):
        with ThreadPoolExecutor(max_workers=2) as pool:
            fc, fp = pool.submit(_charts), pool.submit(_captions)
            charts, captions = fc.result(), fp.result()
    log(f"  Charts detected: {len(charts)} | Figures captioned: {len(captions)}")

    # STAGE 5 — Figure semantic summary
    log("\n[Stage 5] Figure Semantic Summary...")
    with stage("S05 Figure Semantic Summary"):
        from src.figure_understanding.semantic_summary import SemanticSummary
        summarizer = SemanticSummary()
        figure_semantics = summarizer.process_captions(str(INTERMEDIATE / "image_captions.json"))
        summarizer.save_results(figure_semantics, str(INTERMEDIATE / "figure_semantics.json"))

    # STAGE 6b — Chart interpretation
    log("\n[Stage 6b] Chart Interpretation...")
    chart_meanings_path = INTERMEDIATE / "chart_meanings.json"
    with stage("S06b Chart Interpretation"):
        charts_json = CHARTS_DIR / "charts.json"
        chart_list = json.loads(charts_json.read_text()) if charts_json.exists() else []
        if chart_list:
            from src.chart_understanding.chart_interpreter import ChartInterpreter
            interp = ChartInterpreter()
            interp.save_results(interp.process_charts(str(charts_json)), str(chart_meanings_path))
        else:
            save_json([], chart_meanings_path)

    # STAGE 7 — Merge all sources
    log("\n[Stage 7] Meaning Generation (merging text, tables, figures, charts)...")
    with stage("S07 Meaning Generation"):
        from src.semantic_layer.meaning_generator import MeaningGenerator
        meanings = MeaningGenerator().generate(
            layout_path=str(INTERMEDIATE / "layout_detection.json"),
            figure_path=str(INTERMEDIATE / "figure_semantics.json"),
            chart_path=str(chart_meanings_path),
            output_path=str(INTERMEDIATE / "semantic_meanings.json"),
            tables_path=str(TABLES_DIR / "tables.json"),
        )
    log(f"  Generated {len(meanings)} semantic meanings")

    stats = {
        "pages": len(page_classification),
        "layout_elements": total_elements,
        "tables": len(tables),
        "borderless_tables": len(borderless),
        "figures": len(figures),
        "charts": len(charts),
    }
    extras = {
        "tables": tables,
        "images": [{"image": c.get("image_path"), "meaning": c.get("caption", "")} for c in captions],
    }
    return meanings, {**stats, "_extras": extras}
