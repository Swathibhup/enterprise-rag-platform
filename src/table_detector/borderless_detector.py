import fitz
import json

from pathlib import Path

from src.layout_detector.schemas import (
    BoundingBox,
    TableElement
)


class BorderlessTableDetector:

    def __init__(
        self,
        min_rows=3,
        min_columns=2
    ):

        self.min_rows = min_rows
        self.min_columns = min_columns

    # ----------------------------------
    # Detect Borderless Tables
    # ----------------------------------

    def detect(
        self,
        pdf_path
    ):

        doc = fitz.open(pdf_path)

        detected_tables = []

        table_counter = 1

        for page_num in range(len(doc)):

            page = doc[page_num]

            words = page.get_text(
                "words"
            )

            rows = self.group_rows(
                words
            )

            candidate_rows = []

            for row in rows:

                if len(row) >= self.min_columns:
                    candidate_rows.append(
                        row
                    )

            table_groups = (
                self.group_table_regions(
                    candidate_rows
                )
            )

            for table in table_groups:

                bbox = self.compute_bbox(
                    table
                )

                headers, data_rows = (
                    self.extract_rows(
                        table
                    )
                )

                table_element = (
                    TableElement(
                        table_id=
                        f"borderless_{table_counter}",

                        page=
                        page_num + 1,

                        bbox=bbox,

                        table_type=
                        "borderless",

                        headers=headers,

                        rows=data_rows,

                        confidence=0.75
                    )
                )

                detected_tables.append(
                    table_element.model_dump()
                )

                table_counter += 1

        return detected_tables

    # ----------------------------------
    # Group Words into Rows
    # ----------------------------------

    def group_rows(
        self,
        words,
        tolerance=5
    ):

        rows = {}

        for word in words:

            x0, y0, x1, y1, text, *_ = word

            key = round(
                y0 / tolerance
            ) * tolerance

            rows.setdefault(
                key,
                []
            )

            rows[key].append(
                {
                    "text": text,
                    "x0": x0,
                    "y0": y0,
                    "x1": x1,
                    "y1": y1
                }
            )

        ordered_rows = []

        for y in sorted(rows.keys()):

            row = sorted(
                rows[y],
                key=lambda x: x["x0"]
            )

            ordered_rows.append(
                row
            )

        return ordered_rows

    # ----------------------------------
    # Group Consecutive Rows
    # ----------------------------------

    def group_table_regions(
        self,
        rows
    ):

        tables = []

        current_table = []

        for row in rows:

            if len(row) >= self.min_columns:

                current_table.append(
                    row
                )

            else:

                if (
                    len(current_table)
                    >= self.min_rows
                ):
                    tables.append(
                        current_table
                    )

                current_table = []

        if (
            len(current_table)
            >= self.min_rows
        ):
            tables.append(
                current_table
            )

        return tables

    # ----------------------------------
    # Compute Bounding Box
    # ----------------------------------

    def compute_bbox(
        self,
        table
    ):

        x_min = min(
            cell["x0"]
            for row in table
            for cell in row
        )

        y_min = min(
            cell["y0"]
            for row in table
            for cell in row
        )

        x_max = max(
            cell["x1"]
            for row in table
            for cell in row
        )

        y_max = max(
            cell["y1"]
            for row in table
            for cell in row
        )

        return BoundingBox(
            x1=round(x_min, 2),
            y1=round(y_min, 2),
            x2=round(x_max, 2),
            y2=round(y_max, 2)
        )

    # ----------------------------------
    # Extract Rows
    # ----------------------------------

    def extract_rows(
        self,
        table
    ):

        structured_rows = []

        for row in table:

            structured_rows.append(
                [
                    cell["text"]
                    for cell in row
                ]
            )

        if len(structured_rows) == 0:

            return [], []

        headers = structured_rows[0]

        data_rows = (
            structured_rows[1:]
        )

        return headers, data_rows

    # ----------------------------------
    # Save Results
    # ----------------------------------

    def save_results(
        self,
        tables,
        output_path
    ):

        output_path = Path(
            output_path
        )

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
                tables,
                f,
                indent=4,
                ensure_ascii=False
            )


# --------------------------------------
# MAIN
# --------------------------------------

if __name__ == "__main__":

    detector = (
        BorderlessTableDetector()
    )

    tables = detector.detect(
        pdf_path=
        "data/sample.pdf"
    )

    detector.save_results(
        tables,
        "data/extracted_tables/borderless_tables.json"
    )

    print(
        f"Detected {len(tables)} borderless tables"
    )