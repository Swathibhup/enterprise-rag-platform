"""
Semantic Summary — passthrough for GPT-4o vision captions
==========================================================
Previously used hardcoded keyword matching to translate a generic BLIP caption
into one of five fixed sentences.  Now that image_captioning.py uses GPT-4o
vision, the caption is already a rich, document-aware description — this layer
just copies it through so the rest of the pipeline is unchanged.
"""

import json
from pathlib import Path


class SemanticSummary:

    def __init__(self):
        pass

    def generate_summary(self, caption: str, page_number: int) -> str:
        """Return the caption unchanged — GPT-4o vision already did the work."""
        return caption.strip() if caption else "Figure — no description available."

    def process_captions(self, captions_json_path: str) -> list[dict]:

        with open(captions_json_path, "r", encoding="utf-8") as f:
            captions = json.load(f)

        results = []
        for item in captions:
            summary = self.generate_summary(item["caption"], item["page"])
            results.append({
                "figure_id":      item["figure_id"],
                "page":           item["page"],
                "caption":        item["caption"],
                "semantic_meaning": summary,
            })

        return results

    def save_results(self, results: list[dict], output_path: str) -> None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        with open(out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=4, ensure_ascii=False)


if __name__ == "__main__":

    summarizer = SemanticSummary()

    summaries = summarizer.process_captions(
        "data/intermediate/image_captions.json"
    )

    summarizer.save_results(
        summaries,
        "data/intermediate/figure_semantics.json",
    )

    print(f"Generated {len(summaries)} semantic summaries")
