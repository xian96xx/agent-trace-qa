import json
from pathlib import Path

from agent_trace_qa.workbench_builder import build_demo_workbench


def test_build_demo_workbench_is_clean_and_synthetic(tmp_path: Path):
    meta = build_demo_workbench(tmp_path)
    assert meta["source"] == "synthetic_demo"
    assert meta["n_cases"] == 4
    for fname in ("index.html", "styles.css", "app.js", "data/cases.json"):
        assert (tmp_path / fname).exists()

    payload = json.loads((tmp_path / "data" / "cases.json").read_text(encoding="utf-8"))
    assert len(payload["cases"]) == 4
    ids = [c["id"] for c in payload["cases"]]
    assert any("loop" in i for i in ids)
    assert any("side-effect" in i for i in ids)
    # Ensure CSV formula-injection guard exists in app.js
    js = (tmp_path / "app.js").read_text(encoding="utf-8")
    assert "csvSafe" in js
    assert "localStorage" in js
