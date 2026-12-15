import fitz #for ocr
import json
from pathlib import Path

from src.layout_detector.schemas import (
    BoundingBox,
    DocumentElement,
    PageLayout,
    LayoutDetectionOutput
)




class LayoutDetector:

    def __init__(self):
        pass

    def detect_layout(self, pdf_path):

        doc = fitz.open(pdf_path)

        pages = []

        for page_num in range(len(doc)):

            page = doc[page_num]

            page_width = page.rect.width
            page_height = page.rect.height

            blocks = page.get_text("dict")["blocks"]

            page_elements = []

            for block_id, block in enumerate(blocks):

                block_type = block.get("type", 0)

                x0, y0, x1, y1 = block["bbox"]

                bbox = BoundingBox(
                    x1=round(x0, 2),
                    y1=round(y0, 2),
                    x2=round(x1, 2),
                    y2=round(y1, 2)
                )

                # -------------------------
                # IMAGE BLOCK
                # -------------------------

                if block_type == 1:

                    element = DocumentElement(
                        element_id=f"page_{page_num+1}_img_{block_id}",
                        type="figure",
                        bbox=bbox,
                        text=None,
                        confidence=1.0
                    )

                    page_elements.append(element)
                    continue

                # -------------------------
                # TEXT BLOCK
                # -------------------------

                if "lines" not in block:
                    continue

                text = self.extract_text(block, page.rect)

                if not text.strip():
                    continue

                element_type = self.classify_block(
                    text=text,
                    bbox=(x0, y0, x1, y1),
                    page_width=page_width,
                    page_height=page_height
                )

                element = DocumentElement(
                    element_id=f"page_{page_num+1}_block_{block_id}",
                    type=element_type,
                    bbox=bbox,
                    text=text,
                    confidence=1.0
                )

                page_elements.append(element)

            page_layout = PageLayout(
                page=page_num + 1,
                elements=page_elements
            )

            pages.append(page_layout)

        output = LayoutDetectionOutput(
            document_name=Path(pdf_path).name,
            total_pages=len(doc),
            pages=pages
        )

        return output

    @staticmethod
    def is_hidden_span(span, page_rect=None) -> bool:
        """
        Text a reader can't see but a parser extracts — a classic carrier for
        hidden prompt injections (security finding 4): microscopic fonts and
        text placed outside the visible page.
        """
        from src.utils.config import cfg

        if not cfg("security.documents.drop_hidden_pdf_text", True):
            return False
        if float(span.get("size", 12) or 0) < float(cfg("security.documents.min_font_pt", 1.5)):
            return True
        if page_rect is not None and "bbox" in span:
            x0, y0, x1, y1 = span["bbox"]
            if x1 <= page_rect.x0 or x0 >= page_rect.x1 or y1 <= page_rect.y0 or y0 >= page_rect.y1:
                return True
        return False

    def extract_text(self, block, page_rect=None):

        text_parts = []

        for line in block["lines"]:

            for span in line["spans"]:
                if self.is_hidden_span(span, page_rect):
                    continue
                text_parts.append(span["text"])

        return " ".join(text_parts).strip()

    def classify_block(
        self,
        text,
        bbox,
        page_width,
        page_height
    ):

        x0, y0, x1, y1 = bbox

        text_lower = text.lower()

        # -------------------------
        # HEADER
        # -------------------------

        if y0 < page_height * 0.08:
            return "header"

        # -------------------------
        # FOOTER
        # -------------------------

        if y1 > page_height * 0.92:
            return "footer"

        # -------------------------
        # TITLE
        # -------------------------

        if len(text.split()) <= 12:

            title_keywords = [
                "coverage",
                "benefits",
                "policy",
                "insurance",
                "living",
                "care"
            ]

            if any(
                keyword in text_lower
                for keyword in title_keywords
            ):
                return "title"

        # -------------------------
        # TABLE
        # -------------------------

        numeric_count = sum(
            c.isdigit()
            for c in text
        )

        table_keywords = [
            "$",
            "%",
            "premium",
            "amount",
            "benefit",
            "monthly",
            "maximum",
            "minimum",
            "rate"
        ]

        if (
            numeric_count > 10
            and any(
                k in text_lower
                for k in table_keywords
            )
        ):
            return "table"

        # -------------------------
        # FIGURE CAPTION
        # -------------------------

        figure_keywords = [
            "what if",
            "example",
            "here's how",
            "choose",
            "benefits used"
        ]

        if any(
            k in text_lower
            for k in figure_keywords
        ):
            return "figure_caption"

        # -------------------------
        # PARAGRAPH
        # -------------------------

        return "paragraph"

    def save_results(
        self,
        results,
        output_path
    ):

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                results.model_dump(),
                f,
                indent=4,
                ensure_ascii=False
            )


if __name__ == "__main__":

    pdf_path = (
        "data/sample.pdf"
    )

    detector = LayoutDetector()

    results = detector.detect_layout(
        pdf_path
    )

    detector.save_results(
        results,
        "data/intermediate/layout_detection.json"
    )

    print(
        "Layout Detection Completed"
    )