from src.utils.hf_models import pretrained_kwargs
import json
import torch

from pathlib import Path
from PIL import Image

from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration
)


class FigureExtractor:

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

    def generate_caption(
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
            max_new_tokens=50
        )

        caption = (
            self.processor.decode(
                output[0],
                skip_special_tokens=True
            )
        )

        return caption

    def process_figures(
        self,
        figures_json_path
    ):

        with open(
            figures_json_path,
            "r",
            encoding="utf-8"
        ) as f:

            figures = json.load(f)

        results = []

        for figure in figures:

            caption = (
                self.generate_caption(
                    figure["image_path"]
                )
            )

            results.append(
                {
                    "figure_id":
                        figure["figure_id"],

                    "page":
                        figure["page"],

                    "image_path":
                        figure["image_path"],

                    "caption":
                        caption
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

    extractor = (
        FigureExtractor()
    )

    results = (
        extractor.process_figures(
            "data/extracted_figures/figures.json"
        )
    )

    extractor.save_results(
        results,
        "data/extracted_figures/figure_captions.json"
    )

    print(
        f"Processed {len(results)} figures"
    )