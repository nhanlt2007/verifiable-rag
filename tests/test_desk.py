"""Reconcile the published chart with source rows and the underlying SQLite checks."""

import json
from pathlib import Path

from demo.publish import TABLES, build


def test_public_desk():
    result = build()
    assert result == json.loads(Path("web/ledger.json").read_text(encoding="utf8"))
    assert (result["passed"], result["checks"]) == (130, 133)
    lines = TABLES.read_text(encoding="utf8").splitlines()
    count = 0
    for company, years in result["data"].items():
        for year, facts in years.items():
            for fact in facts.values():
                count += 1
                assert fact["chunk"] in lines[fact["line"] - 1]
                assert fact["file"].startswith(company + "_")
                assert f"{abs(fact['value']):,}".replace(",", ".") in fact["source"].replace(",", ".")
            assert year in ("2023", "2024")
    assert count == 59
    for case in result["errors"]:
        a, b, c = case["items"]
        assert [a["line_code"], b["line_code"], c["line_code"]] == ["60", "61", "62"]
        assert a["value_vnd"] - b["value_vnd"] - c["value_vnd"] == case["delta"]
        for item in case["items"]:
            assert item["chunk_id"] in lines[item["line"] - 1]
