"""Revision 4 (C5): every ledger number still matches its artifact, and every tagged number in the
documents matches the ledger (scripts/check_numbers.py)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import check_numbers  # noqa: E402


def test_ledger_matches_artifacts_and_documents():
    rep = check_numbers.check(None)
    assert not rep["problems"], "\n".join(rep["problems"])
    assert rep["n_ledger"] >= 100


def test_a_changed_artifact_value_is_caught(tmp_path, monkeypatch):
    import json
    import yaml
    art = tmp_path / "a.json"
    art.write_text(json.dumps({"x": {"rows": [{"k": "a", "v": 0.4204}, {"k": "b", "v": 0.9}]}}))
    led = tmp_path / "ledger.yaml"
    led.write_text(yaml.safe_dump({"documents": [], "numbers": [
        {"id": "good", "value": "0.420", "file": str(art), "path": ["x", "rows", {"k": "a"}, "v"], "decimals": 3},
        {"id": "bad", "value": "0.91", "file": str(art), "path": ["x", "rows", {"k": "b"}, "v"], "decimals": 2},
        {"id": "rng", "value": "0.9", "file": str(art), "path": ["x", "rows", "*", "v"], "decimals": 1, "agg": "max"}]}))
    monkeypatch.setattr(check_numbers, "LEDGER", led)
    monkeypatch.setattr(check_numbers, "ROOT", tmp_path)
    probs = check_numbers.check([])["problems"]
    assert len(probs) == 1 and probs[0].startswith("bad:")
