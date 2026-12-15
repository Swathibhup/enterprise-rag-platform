from src.utils.hf_models import pretrained_kwargs
import fitz #doing ocr and layout
import torch
from PIL import Image
from pathlib import Path
from transformers import (
    AutoImageProcessor,
    TableTransformerForObjectDetection
)

from src.layout_detector.schemas import (
    BoundingBox,
    TableElement
)


class TableTransformerDetector:

    def __init__(self):

        print("Loading Microsoft Table Transformer...")

        self.processor = AutoImageProcessor.from_pretrained(
                "microsoft/table-transformer-detection", **pretrained_kwargs("microsoft/table-transformer-detection")
            )

        self.model = TableTransformerForObjectDetection.from_pretrained(
                "microsoft/table-transformer-detection", **pretrained_kwargs("microsoft/table-transformer-detection")
            )

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        self.model.to(self.device)

        print(f"Running on {self.device}")

    def pdf_page_to_image(
        self,
        pdf_path,
        page_number
    ):

        doc = fitz.open(pdf_path)

        page = doc[page_number]

        pix = page.get_pixmap(
            matrix=fitz.Matrix(2, 2)
        )

        image = Image.frombytes(
            "RGB",
            [pix.width, pix.height],
            pix.samples
        )

        return image

    def detect_tables_on_page(
        self,
        image
    ):

        inputs = self.processor(
            images=image,
            return_tensors="pt" #pytorch tensor format
        )

        inputs = {
            k: v.to(self.device)
            for k, v in inputs.items()
        }

        outputs = self.model(**inputs)

        target_sizes = torch.tensor(
            [image.size[::-1]]
        ).to(self.device)

        results = self.processor.post_process_object_detection(
            outputs,
            threshold=0.85,
            target_sizes=target_sizes
        )[0]

        tables = []

        for score, label, box in zip(
            results["scores"],
            results["labels"],
            results["boxes"]
        ):

            label_name = (
                self.model.config.id2label[
                    label.item()
                ]
            )

            if label_name != "table":
                continue

            x1, y1, x2, y2 = (
                box.detach()
                .cpu()
                .numpy()
                .tolist()
            )

            tables.append({
                "bbox": [
                    round(x1, 2),
                    round(y1, 2),
                    round(x2, 2),
                    round(y2, 2)
                ],
                "confidence": round(
                    score.item(),
                    4
                )
            })

        return tables

    # Pages are rendered at 2x (see pdf_page_to_image) so detector boxes are in
    # 2x pixel space; divide by this to get PDF points.
    RENDER_SCALE = 2

    @staticmethod
    def extract_cells(page, rect, row_tolerance=3.0):
        """
        Fill a detected table with its text: read the words inside the table
        box from the PDF text layer and group them into rows by y-position and
        into cells by horizontal gaps.
        """
        words = page.get_text("words", clip=rect)
        if not words:
            return [], []

        words.sort(key=lambda w: (round(w[1] / row_tolerance), w[0]))
        rows, current, current_y = [], [], None
        for w in words:
            y = w[1]
            if current_y is None or abs(y - current_y) <= row_tolerance:
                current.append(w)
                current_y = y if current_y is None else current_y
            else:
                rows.append(current)
                current, current_y = [w], y
        if current:
            rows.append(current)

        table_rows = []
        for row in rows:
            row.sort(key=lambda w: w[0])
            cells, cell, last_x1 = [], [], None
            for w in row:
                # a gap wider than ~1.5 characters starts a new cell
                if last_x1 is not None and w[0] - last_x1 > 8:
                    cells.append(" ".join(cell))
                    cell = []
                cell.append(w[4])
                last_x1 = w[2]
            if cell:
                cells.append(" ".join(cell))
            table_rows.append(cells)

        return table_rows[0], table_rows[1:]

    def detect_tables(
        self,
        pdf_path
    ):

        doc = fitz.open(pdf_path)

        all_tables = []

        table_counter = 1

        for page_num in range(len(doc)):

            print(
                f"Processing Page {page_num+1}"
            )

            page = doc[page_num]
            pix = page.get_pixmap(matrix=fitz.Matrix(self.RENDER_SCALE, self.RENDER_SCALE))
            image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

            page_tables = (
                self.detect_tables_on_page(
                    image
                )
            )

            for table in page_tables:

                bbox = BoundingBox(
                    x1=table["bbox"][0],
                    y1=table["bbox"][1],
                    x2=table["bbox"][2],
                    y2=table["bbox"][3]
                )

                rect = fitz.Rect(*[v / self.RENDER_SCALE for v in table["bbox"]])
                headers, rows = self.extract_cells(page, rect)

                table_element = TableElement(
                    table_id=f"table_{table_counter}",
                    page=page_num + 1,
                    bbox=bbox,
                    table_type="explicit",
                    headers=headers,
                    rows=rows,
                    confidence=table[
                        "confidence"
                    ]
                )

                all_tables.append(
                    table_element.model_dump()
                )

                table_counter += 1

        return all_tables

    def save_tables(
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

        import json

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                tables,
                f,
                indent=4
            )


if __name__ == "__main__":

    detector = (
        TableTransformerDetector()
    )

    tables = detector.detect_tables(
        pdf_path="data/sample.pdf"
    )

    detector.save_tables(
        tables,
        "data/extracted_tables/tables.json"
    )

    print(
        f"Detected {len(tables)} tables"
    )