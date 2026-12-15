import json

import pandas as pd

from src.data_quality import DataFrameCleaner, TextCleaner, normalize_text
from src.utils.toon import compare_token_usage, to_toon


def test_toon_tabular_array():
    data = {"users": [{"id": 1, "name": "Ann", "role": "admin"}, {"id": 2, "name": "Bob", "role": "user"}]}
    assert to_toon(data) == "users[2]{id,name,role}:\n  1,Ann,admin\n  2,Bob,user"


def test_toon_quotes_and_nesting():
    data = {"title": "Hello, world", "count": 3, "ok": True, "empty": "", "num_str": "42",
            "tags": ["a", "b"], "meta": {"page": 7}}
    out = to_toon(data)
    assert 'title: "Hello, world"' in out
    assert 'empty: ""' in out
    assert 'num_str: "42"' in out
    assert "tags[2]: a,b" in out
    assert "meta:\n  page: 7" in out


def test_toon_uses_fewer_tokens_than_json_for_tables():
    rows = [{"invoice": f"INV-{i}", "amount": i * 10.5, "status": "paid"} for i in range(50)]
    usage = compare_token_usage({"rows": rows})
    assert usage["toon_tokens"] < usage["json_tokens"]
    assert usage["saved_pct"] > 20


def test_normalize_text():
    assert normalize_text("  ﬁnal  report \x07\n\n\n\nend ") == "final report\n\nend"


def test_text_cleaner_removes_noise():
    elements = []
    for page in range(1, 6):
        elements.append({"page": page, "source": "paragraph", "meaning": "ACME Corp Confidential"})   # boilerplate
        elements.append({"page": page, "source": "paragraph", "meaning": f"Real content of page {page} about benefits."})
        elements.append({"page": page, "source": "paragraph", "meaning": str(page)})                  # page number
    elements.append({"page": 1, "source": "paragraph", "meaning": "Real content of page 1 about benefits."})  # duplicate
    elements.append({"page": 1, "source": "paragraph", "meaning": "@@@ ### $$$ !!!"})                       # garbage

    cleaned, report = TextCleaner().clean(elements)
    texts = [e["meaning"] for e in cleaned]
    assert texts == [f"Real content of page {p} about benefits." for p in range(1, 6)]
    assert report["removed_boilerplate"] == 5
    assert report["removed_duplicates"] == 1
    assert report["removed_garbage"] == 1
    assert report["removed_page_numbers"] == 5


def test_dataframe_cleaner():
    df = pd.DataFrame({
        " Invoice ": ["A1", "A2", "A2", None],
        "Amount": ["$1,200", "300", "300", None],
        "Invoice Date": ["2024-01-05", "2024-02-10", "2024-02-10", None],
        "Empty": [None, None, None, None],
    })
    clean, report = DataFrameCleaner().clean(df)
    assert list(clean.columns) == ["Invoice", "Amount", "Invoice Date"]
    assert report["dropped_empty_columns"] == ["Empty"]
    assert report["dropped_empty_rows"] == 1
    assert report["removed_duplicate_rows"] == 1
    assert clean["Amount"].tolist() == [1200, 300]
    assert "Amount" in report["converted_numeric"]
    assert "Invoice Date" in report["converted_dates"]
    json.dumps(report)  # report must be JSON-serialisable
