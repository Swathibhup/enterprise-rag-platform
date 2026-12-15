import fitz
import json
from pathlib import Path


class PageClassifier:

    def __init__(self):
        pass

    def classify_page(self, page):

        text = page.get_text("text")
        image_list = page.get_images(full=True)

        word_count = len(text.split())
        image_count = len(image_list)

        page_type = []

        # -------------------------
        # TEXT PAGE
        # -------------------------
        if word_count > 200:
            page_type.append("text")

        # -------------------------
        # IMAGE PAGE
        # -------------------------
        if image_count >= 1:
            page_type.append("image")

        # -------------------------
        # TABLE PAGE
        # -------------------------
        table_keywords = [
            "table",
            "rate",
            "benefit",
            "amount",
            "premium",
            "maximum",
            "minimum",
            "monthly"
        ]

        if any(keyword.lower() in text.lower() for keyword in table_keywords):
            if self._has_tabular_structure(text):
                page_type.append("table")

        # -------------------------
        # INFOGRAPHIC PAGE
        # -------------------------
        infographic_keywords = [
            "what if",
            "how it works",
            "choose",
            "benefits used",
            "your death benefit"
        ]

        if any(k.lower() in text.lower() for k in infographic_keywords):
            page_type.append("infographic")

        # -------------------------
        # CHART PAGE
        # -------------------------
        chart_keywords = [
            "$220",
            "$100",
            "$660",
            "benefit used"
        ]

        if any(k.lower() in text.lower() for k in chart_keywords):
            page_type.append("chart")

        # -------------------------
        # FALLBACK
        # -------------------------
        if not page_type:
            page_type.append("mixed")

        return list(set(page_type))

    def _has_tabular_structure(self, text):

        lines = text.split("\n")

        structured_lines = 0

        for line in lines:

            tokens = line.split()

            if len(tokens) >= 4:
                structured_lines += 1

        return structured_lines >= 3

    def classify_pdf(self, pdf_path):

        doc = fitz.open(pdf_path)

        results = []

        for page_num in range(len(doc)):

            page = doc[page_num]

            page_types = self.classify_page(page)

            results.append({
                "page": page_num + 1,
                "page_type": page_types
            })

        return results


if __name__ == "__main__":

    pdf_path = "data/sample.pdf"

    classifier = PageClassifier()

    output = classifier.classify_pdf(pdf_path)

    output_path = Path(
        "data/intermediate/page_classification.json"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output_path, "w") as f:
        json.dump(output, f, indent=4)

    print(
        f"Classification saved to {output_path}"
    )