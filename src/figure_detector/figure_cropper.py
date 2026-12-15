import fitz
from pathlib import Path
import json


class FigureCropper:

    def __init__(self):
        pass

    def crop_figures(
        self,
        pdf_path,
        layout_json_path,
        output_dir
    ):

        output_dir = Path(output_dir)

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        doc = fitz.open(pdf_path)

        with open(
            layout_json_path,
            "r",
            encoding="utf-8"
        ) as f:

            layout_data = json.load(f)

        extracted_figures = []

        figure_counter = 1

        for page_data in layout_data["pages"]:

            page_number = page_data["page"]

            page = doc[page_number - 1]

            for element in page_data["elements"]:

                if element["type"] != "figure":
                    continue

                bbox = element["bbox"]

                rect = fitz.Rect(
                    bbox["x1"],
                    bbox["y1"],
                    bbox["x2"],
                    bbox["y2"]
                )

                pix = page.get_pixmap(
                    matrix=fitz.Matrix(3, 3),
                    clip=rect
                )

                image_path = (
                    output_dir /
                    f"figure_{figure_counter}.png"
                )

                pix.save(str(image_path))

                extracted_figures.append(
                    {
                        "figure_id":
                            f"figure_{figure_counter}",
                        "page":
                            page_number,
                        "image_path":
                            str(image_path),
                        "bbox":
                            bbox
                    }
                )

                figure_counter += 1

        return extracted_figures

    def save_results(
        self,
        figures,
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
                figures,
                f,
                indent=4,
                ensure_ascii=False
            )


if __name__ == "__main__":

    cropper = FigureCropper()

    figures = cropper.crop_figures(
        pdf_path=
        "data/sample.pdf",

        layout_json_path=
        "data/intermediate/layout_detection.json",

        output_dir=
        "data/extracted_figures"
    )

    cropper.save_results(
        figures,
        "data/extracted_figures/figures.json"
    )

    print(
        f"Extracted {len(figures)} figures"
    )