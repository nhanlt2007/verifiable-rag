"""Build the read-only desk exclusively from the checked-in demo tables."""

import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from demo.rebuild import SCAN, TABLES, audit
from src.facts.build_facts import build_fact_store

CODES = ("10", "11", "20", "21", "22", "24", "25", "26", "30", "50")
COMPANIES = ("DMN", "ITC", "SVC")


def build():
    lines = {}
    for i, text in enumerate(TABLES.read_text(encoding="utf8").splitlines(), 1):
        if '"chunk_id":' in text:
            lines[json.loads(text.strip().split(": ", 1)[1].rstrip(","))] = i
    with tempfile.TemporaryDirectory() as temp:
        db = Path(temp) / "demo.db"
        stats = build_fact_store(
            chunks_path=TABLES,
            scan_ocr_override=json.loads(SCAN.read_text()),
            db_path=db,
            mwg_q2_out_md=Path(temp) / "repair.md",
        )
        audit(db)
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as c:
            c.row_factory = sqlite3.Row
            data = {}
            for r in c.execute("""SELECT f.* FROM facts f JOIN file_status s USING(source_file)
                                  WHERE s.fact_store_enabled AND statement='B02' ORDER BY f.id"""):
                symbol = r["source_file"].split("_")[0]
                if symbol not in COMPANIES:
                    continue
                role = r["column_role"]
                code = r["line_code"]
                year = r["period_end"][:4]
                if code not in CODES or role.startswith("quarter") or json.loads(r["flags"]):
                    continue
                bucket = data.setdefault(symbol, {}).setdefault(year, {})
                if code in bucket or r["unit_raw"] != "VND" or not isinstance(r["value_vnd"], int):
                    raise ValueError((symbol, year, code))
                bucket[code] = dict(
                    value=r["value_vnd"],
                    page=r["page"],
                    line=lines[r["chunk_id"]],
                    file=r["source_file"],
                    chunk=r["chunk_id"],
                    source=" ".join(r["raw_line"].split()),
                )
            errors = []
            for r in c.execute("SELECT * FROM identity_checks WHERE passed=0 ORDER BY id"):
                items = [
                    dict(c.execute("SELECT line_code,value_vnd,chunk_id,page FROM facts WHERE id=?", (i,)).fetchone())
                    for i in json.loads(r["involved_fact_ids"])
                ]
                for f in items:
                    f["line"] = lines[f["chunk_id"]]
                errors.append(
                    dict(
                        company=r["source_file"].split("_")[0],
                        period=r["period_end"],
                        role=r["column_role"],
                        delta=r["diff_vnd"],
                        items=items,
                    )
                )
    for co in COMPANIES:
        for year in ("2023", "2024"):
            m = {k: v["value"] for k, v in data[co][year].items()}
            assert set(m) == set(CODES) - ({"24"} if (co, year) == ("ITC", "2024") else set())
            assert m["10"] - m["11"] == m["20"]
            residual = m["20"] + m["21"] + m.get("24", 0) - m["22"] - m["25"] - m["26"] - m["30"]
            assert residual == int((co, year) == ("SVC", "2023"))
    return dict(data=data, errors=errors, checks=stats["identity_checks_total"], passed=stats["identity_checks_passed"])


if __name__ == "__main__":
    Path("web/ledger.json").write_text(json.dumps(build(), ensure_ascii=False, indent=1) + "\n", encoding="utf8")
