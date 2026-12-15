import fitz
import json

from pathlib import Path


class ChartDetector:

    def __init__(self):
        pass

    def detect_charts(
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

        pdf = fitz.open(pdf_path)

        with open(
            layout_json_path,
            "r",
            encoding="utf-8"
        ) as f:

            layout = json.load(f)

        charts = []

        chart_counter = 1

        for page_data in layout["pages"]:

            page_num = page_data["page"]

            page = pdf[page_num - 1]

            for element in page_data["elements"]:

                text = (
                    element.get("text", "")
                    or ""
                ).lower()

                chart_keywords = [
                    "chart",
                    "graph",
                    "$220",
                    "$660",
                    "benefit used",
                    "money back guarantee"
                ]

                if not any(
                    k in text
                    for k in chart_keywords
                ):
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
                    f"chart_{chart_counter}.png"
                )

                pix.save(
                    str(image_path)
                )

                charts.append(
                    {
                        "chart_id":
                        f"chart_{chart_counter}",

                        "page":
                        page_num,

                        "image_path":
                        str(image_path),

                        "bbox":
                        bbox
                    }
                )

                chart_counter += 1

        return charts

    def save_results(
        self,
        charts,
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
                charts,
                f,
                indent=4
            )


if __name__ == "__main__":

    detector = ChartDetector()

    charts = detector.detect_charts(
        pdf_path=
        "data/sample.pdf",

        layout_json_path=
        "data/intermediate/layout_detection.json",

        output_dir=
        "data/extracted_charts"
    )

    detector.save_results(
        charts,
        "data/extracted_charts/charts.json"
    )

    print(
        f"Detected {len(charts)} charts"
    )