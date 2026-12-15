import json
from pathlib import Path


class MetadataFilter:

    def __init__(self):
        pass

    # ---------------------------------------
    # Load Metadata
    # ---------------------------------------

    def load_metadata(self,metadata_file):
        metadata_file = Path(metadata_file)

        if not metadata_file.exists():
            raise FileNotFoundError(f"{metadata_file} not found")

        with open(metadata_file,"r",encoding="utf-8") as f:
            metadata = json.load(f)

        return metadata

    # ---------------------------------------
    # Filter by Source Type
    # ---------------------------------------

    def filter_by_source(self,metadata,source_type):

        return [item for item in metadata if item.get("source","").lower()== source_type.lower()]

    # ---------------------------------------
    # Filter by Page
    # ---------------------------------------

    def filter_by_page(self,metadata,page_number):
        results = []
        for item in metadata:
            pages = item.get("pages",[])
            if page_number in pages:
                results.append(item)
        return results

    # ---------------------------------------
    # Filter by Chunk Type
    # ---------------------------------------

    def filter_by_chunk_type(self,metadata,chunk_type):
        return [item for item in metadata if item.get("chunk_type","").lower()== chunk_type.lower()]

    # ---------------------------------------
    # Keyword Filter
    # ---------------------------------------

    def filter_by_keyword(self,metadata,keyword):

        keyword = keyword.lower()

        results = []

        for item in metadata:
            content = item.get("content","").lower()
            if keyword in content:
                results.append(item)

        return results

    # ---------------------------------------
    # Multiple Filters
    # ---------------------------------------

    def apply_filters(self,metadata,source=None,page=None,chunk_type=None,keyword=None):

        results = metadata

        if source:

            results = (
                self.filter_by_source(
                    results,
                    source
                )
            )

        if page:

            results = (
                self.filter_by_page(
                    results,
                    page
                )
            )

        if chunk_type:

            results = (
                self.filter_by_chunk_type(
                    results,
                    chunk_type
                )
            )

        if keyword:

            results = (
                self.filter_by_keyword(
                    results,
                    keyword
                )
            )

        return results

    # ---------------------------------------
    # Single-item predicate (used by the hybrid retriever
    # to narrow the search area BEFORE ranking — Step 14)
    #
    # filters = {
    #   "document":   "invoices.csv" | ["a.pdf", "b.csv"],
    #   "page":       7 | [7, 8],
    #   "chunk_type": "table",
    #   "source":     "record",
    #   "keyword":    "premium",
    # }
    # ---------------------------------------

    @staticmethod
    def _as_set(value):
        if value is None:
            return None
        values = value if isinstance(value, (list, tuple, set)) else [value]
        return {str(v).lower() for v in values if v not in (None, "")} or None

    def matches(self, item, filters):
        if not filters:
            return True

        documents = self._as_set(filters.get("document"))
        if documents and str(item.get("document") or "").lower() not in documents:
            return False

        sources = self._as_set(filters.get("source"))
        if sources and str(item.get("source") or "").lower() not in sources:
            return False

        chunk_types = self._as_set(filters.get("chunk_type"))
        if chunk_types and str(item.get("chunk_type") or "").lower() not in chunk_types:
            return False

        pages = filters.get("page")
        if pages not in (None, "", []):
            wanted = {int(p) for p in (pages if isinstance(pages, (list, tuple, set)) else [pages])}
            if not wanted & {int(p) for p in item.get("pages", []) if p is not None}:
                return False

        keyword = filters.get("keyword")
        if keyword and str(keyword).lower() not in str(item.get("content", "")).lower():
            return False

        return True

    def filter_by_document(self, metadata, document):
        return [item for item in metadata if self.matches(item, {"document": document})]

    # ---------------------------------------
    # Save Results
    # ---------------------------------------

    def save_results(self,results,output_file):

        output_file = Path(output_file)

        output_file.parent.mkdir(parents=True,exist_ok=True)

        with open(output_file,"w",encoding="utf-8") as f:
            json.dump(results,f,indent=4,ensure_ascii=False)

    # ---------------------------------------
    # Statistics
    # ---------------------------------------

    def get_stats(
        self,
        metadata
    ):

        stats = {
            "total_records":
            len(metadata),

            "sources": {},

            "chunk_types": {}
        }

        for item in metadata:

            source = item.get(
                "source",
                "unknown"
            )

            chunk_type = item.get(
                "chunk_type",
                "unknown"
            )

            stats["sources"][
                source
            ] = (
                stats["sources"]
                .get(source, 0)
                + 1
            )

            stats["chunk_types"][
                chunk_type
            ] = (
                stats["chunk_types"]
                .get(chunk_type, 0)
                + 1
            )

        return stats


# --------------------------------------------------
# Example Usage
# --------------------------------------------------

if __name__ == "__main__":

    metadata_file = (
        "data/final_output/metadata.json"
    )

    filter_engine = MetadataFilter()

    metadata = (
        filter_engine.load_metadata(
            metadata_file
        )
    )

    # Example:
    # Only table chunks

    table_results = (
        filter_engine.apply_filters(
            metadata,
            source="table"
        )
    )

    print(
        f"Table Records: "
        f"{len(table_results)}"
    )

    # Example:
    # Page 7 content

    page_results = (
        filter_engine.apply_filters(
            metadata,
            page=7
        )
    )

    print(
        f"Page 7 Records: "
        f"{len(page_results)}"
    )

    # Example:
    # LTC keyword

    keyword_results = (
        filter_engine.apply_filters(
            metadata,
            keyword="long term care"
        )
    )

    print(
        f"LTC Records: "
        f"{len(keyword_results)}"
    )

    stats = (
        filter_engine.get_stats(
            metadata
        )
    )

    print(
        "\nMetadata Statistics:"
    )

    print(
        json.dumps(
            stats,
            indent=4
        )
    )