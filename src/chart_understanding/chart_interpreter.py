from src.utils.hf_models import pretrained_kwargs
import json
import torch

from pathlib import Path
from PIL import Image

from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration
)


class ChartInterpreter:

    def __init__(self):

        print(
            "Loading BLIP..."
        )

        self.processor = (
            BlipProcessor.from_pretrained(
                "Salesforce/blip-image-captioning-base", **pretrained_kwargs("Salesforce/blip-image-captioning-base")
            )
        )

        self.model = (
            BlipForConditionalGeneration
            .from_pretrained(
                "Salesforce/blip-image-captioning-base", **pretrained_kwargs("Salesforce/blip-image-captioning-base")
            )
        )

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        self.model.to(
            self.device
        )

    def caption_chart(
        self,
        image_path
    ):

        image = Image.open(
            image_path
        ).convert("RGB")

        inputs = self.processor(
            image,
            return_tensors="pt"
        )

        inputs = {
            k: v.to(self.device)
            for k, v in inputs.items()
        }

        output = self.model.generate(
            **inputs,
            max_new_tokens=80
        )

        caption = (
            self.processor.decode(
                output[0],
                skip_special_tokens=True
            )
        )

        return caption

    def business_summary(
        self,
        caption
    ):

        caption = caption.lower()

        if (
            "bar chart" in caption
            or "bars" in caption
        ):
            return (
                "Bar chart comparing "
                "multiple categories."
            )

        if (
            "line graph" in caption
            or "line chart" in caption
        ):
            return (
                "Trend chart showing "
                "change over time."
            )

        if (
            "pie chart" in caption
        ):
            return (
                "Part-to-whole "
                "distribution chart."
            )

        return (
            "Chart or infographic "
            "containing business metrics."
        )

    def process_charts(
        self,
        charts_json_path
    ):

        with open(
            charts_json_path,
            "r",
            encoding="utf-8"
        ) as f:

            charts = json.load(f)

        results = []

        for chart in charts:

            caption = self.caption_chart(
                chart["image_path"]
            )

            meaning = (
                self.business_summary(
                    caption
                )
            )

            results.append(
                {
                    "chart_id":
                        chart["chart_id"],

                    "page":
                        chart["page"],

                    "image_path":
                        chart["image_path"],

                    "caption":
                        caption,

                    "business_meaning":
                        meaning
                }
            )

        return results

    def save_results(
        self,
        results,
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
                results,
                f,
                indent=4,
                ensure_ascii=False
            )


if __name__ == "__main__":

    interpreter = (
        ChartInterpreter()
    )

    results = (
        interpreter.process_charts(
            "data/extracted_charts/charts.json"
        )
    )

    interpreter.save_results(
        results,
        "data/intermediate/chart_meanings.json"
    )

    print(
        f"Processed {len(results)} charts"
    )