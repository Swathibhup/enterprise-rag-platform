from src.utils.hf_models import pretrained_kwargs
import json
import fitz
import torch

from pathlib import Path
from PIL import Image

from transformers import (
    AutoImageProcessor,
    TableTransformerForObjectDetection
)

from src.layout_detector.schemas import (
    BoundingBox,
    TableElement
)


class TableParser:

    def __init__(self):

        print(
            "Loading Structure Recognition Model..."
        )

        self.processor = (
            AutoImageProcessor.from_pretrained(
                "microsoft/table-transformer-structure-recognition", **pretrained_kwargs("microsoft/table-transformer-structure-recognition")
            )
        )

        self.model = (
            TableTransformerForObjectDetection.from_pretrained(
                "microsoft/table-transformer-structure-recognition", **pretrained_kwargs("microsoft/table-transformer-structure-recognition")
            )
        )

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        self.model.to(self.device)

        print(
            f"Using device: {self.device}"
        )

    # --------------------------------------------------
    # Convert PDF Page to PIL Image
    # --------------------------------------------------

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

    # --------------------------------------------------
    # Crop Table
    # --------------------------------------------------

    def crop_table(
        self,
        image,
        bbox
    ):

        return image.crop(
            (
                bbox["x1"],
                bbox["y1"],
                bbox["x2"],
                bbox["y2"]
            )
        )

    # --------------------------------------------------
    # Detect Table Structure
    # --------------------------------------------------

    def detect_structure(
        self,
        table_image
    ):

        inputs = self.processor(
            images=table_image,
            return_tensors="pt"
        )

        inputs = {
            k: v.to(self.device)
            for k, v in inputs.items()
        }

        outputs = self.model(**inputs)

        target_sizes = torch.tensor(
            [table_image.size[::-1]]
        ).to(self.device)

        results = (
            self.processor
            .post_process_object_detection(
                outputs,
                threshold=0.7,
                target_sizes=target_sizes
            )[0]
        )

        structure = []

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

            structure.append(
                {
                    "type": label_name,
                    "confidence": round(
                        score.item(),
                        4
                    ),
                    "bbox": [
                        round(v, 2)
                        for v in (
                            box.cpu()
                            .numpy()
                            .tolist()
                        )
                    ]
                }
            )

        return structure

    # --------------------------------------------------
    # Parse Tables
    # --------------------------------------------------

    def parse_tables(
        self,
        pdf_path,
        tables_json_path
    ):

        with open(
            tables_json_path,
            "r",
            encoding="utf-8"
        ) as f:

            detected_tables = json.load(f)

        parsed_tables = []

        for table in detected_tables:

            page_number = (
                table["page"] - 1
            )

            page_image = (
                self.pdf_page_to_image(
                    pdf_path,
                    page_number
                )
            )

            table_image = (
                self.crop_table(
                    page_image,
                    table["bbox"]
                )
            )

            structure = (
                self.detect_structure(
                    table_image
                )
            )

            parsed_tables.append(
                {
                    "table_id":
                        table["table_id"],
                    "page":
                        table["page"],
                    "bbox":
                        table["bbox"],
                    "confidence":
                        table["confidence"],
                    "structure":
                        structure
                }
            )

        return parsed_tables

    # --------------------------------------------------
    # Save
    # --------------------------------------------------

    def save_results(
        self,
        parsed_tables,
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
                parsed_tables,
                f,
                indent=4
            )


# ------------------------------------------------------
# MAIN
# ------------------------------------------------------

if __name__ == "__main__":

    parser = TableParser()

    parsed_tables = (
        parser.parse_tables(
            pdf_path=
            "data/sample.pdf",

            tables_json_path=
            "data/extracted_tables/tables.json"
        )
    )

    parser.save_results(
        parsed_tables,
        "data/extracted_tables/parsed_tables.json"
    )

    print(
        f"Parsed {len(parsed_tables)} tables"
    )