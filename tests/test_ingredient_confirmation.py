"""Revision 4 (C4): detected ingredients reach the portion engine only after confirmation; an item the user
is not sure of gets the most restrictive limit and the worst-case nutrients of its candidates."""
import contextlib
import io
import os
import sys
import types

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "clinical-models")]
for _n, _attrs in {"groq": {"Groq": lambda **k: None}, "flask_cors": {"CORS": lambda *a, **k: None}}.items():
    try:
        __import__(_n)
    except ImportError:
        _m = types.ModuleType(_n)
        for _k, _v in _attrs.items():
            setattr(_m, _k, _v)
        sys.modules[_n] = _m
with contextlib.redirect_stdout(io.StringIO()):
    import app  # noqa: E402
import ingredient_confirmation as ic  # noqa: E402

PATIENT = {"age": 66, "sex_male": 1, "has_htn": 1, "has_dm": 1, "has_ckd": 1, "serum_sodium": 141,
           "serum_potassium": 5.3, "creatinine": 2.4, "egfr": 28, "hba1c": 8.1, "fbs": 160, "sbp": 150,
           "dbp": 90, "bmi": 27}
TUBERS = ["Potato (Aloo)", "Sweet potato (Shakarkand)", "Colocasia (Arbi)"]


def _post(route, ingredients):
    return app.app.test_client().post(route, json={"patient": PATIENT, "ingredients": ingredients})


def test_triage_statuses():
    plain = next(n for n in sorted(ic.ifct()) if n not in ic.confusable_map())   # no look-alike with other nutrients
    items = {i["detected_class"]: i for i in ic.triage([
        {"class": plain, "confidence": 0.95},
        {"class": "Potato (Aloo)", "confidence": 0.97},        # high but confusable -> must confirm
        {"class": "Onion (Pyaz)", "confidence": 0.6},          # medium
        {"class": "Apple", "confidence": 0.1},                 # low -> dropped
        {"class": "Tofu", "confidence": 0.9}])}                # not in IFCT -> unsupported, never mapped
    assert items[plain]["status"] == "prefilled"
    assert ic.triage([{"class": "Cabbage", "confidence": 0.99}])[0]["status"] == "confirm"   # observed confusions
    assert items["Potato (Aloo)"]["status"] == "confirm" and items["Potato (Aloo)"]["alternatives"]
    assert items["Onion (Pyaz)"]["status"] == "confirm"
    assert items["Apple"]["status"] == "dropped"
    assert items["Tofu"]["status"] == "unsupported" and items["Tofu"]["ingredient"] is None
    assert all(not i["confirmed"] for i in items.values())


def test_unanswered_and_dropped_items_are_left_out():
    items = ic.triage([{"class": "Cabbage", "confidence": 0.95}, {"class": "Onion (Pyaz)", "confidence": 0.6},
                       {"class": "Apple", "confidence": 0.1}])
    out = ic.resolve(items, {"Cabbage": "confirm", "Apple": "confirm"})
    assert [o["name"] for o in out] == ["Cabbage"]


def test_unsupported_cannot_be_confirmed_as_is():
    items = ic.triage([{"class": "Tofu", "confidence": 0.9}])
    try:
        ic.resolve(items, {"Tofu": "confirm"})
        raise AssertionError("unsupported item was accepted")
    except ValueError:
        pass
    assert ic.resolve(items, {"Tofu": {"choose": "Paneer (Cottage cheese)"}})[0]["name"] == "Paneer (Cottage cheese)"


def test_api_rejects_unconfirmed_detector_items():
    for route in ("/api/recommend", "/api/generate-recipe"):
        r = _post(route, [{"name": "Potato (Aloo)", "source": "detector"}])
        assert r.status_code in (400, 500), (route, r.status_code)   # 500 only if Groq is not configured
        if r.status_code == 400:
            assert "confirmed" in r.get_json()["error"]
    r = _post("/api/recommend", [{"name": "Potato (Aloo)", "confirmed": False}])
    assert r.status_code == 400


def test_not_sure_gets_the_most_restrictive_limit_of_its_candidates():
    each = {x["ingredient"]: x for x in _post("/api/recommend", TUBERS).get_json()["recommendations"]}
    r = _post("/api/recommend", [{"name": TUBERS[0], "confirmed": True, "source": "detector",
                                  "candidates": TUBERS}])
    assert r.status_code == 200
    recs = r.get_json()["recommendations"]
    assert len(recs) == 1 and recs[0]["ingredient"] == TUBERS[0]
    assert recs[0]["max_grams"] == min(each[t]["max_grams"] for t in TUBERS)
    assert ic.LABEL_RANK[recs[0]["label"]] == min(ic.LABEL_RANK[each[t]["label"]] for t in TUBERS)
    assert recs[0]["uncertain_candidates"] == TUBERS


def test_worst_case_nutrients_bound_every_candidate():
    table = app._nutrient_table(TUBERS)
    worst = ic.worst_case_nutrients({TUBERS[0]: TUBERS}, table)[TUBERS[0]]
    for t in TUBERS:
        for n, v in table[t].items():
            assert worst[n] >= float(v or 0.0)


def test_confirmed_and_typed_entries_still_work():
    r = _post("/api/recommend", ["Cabbage", {"name": "Onion (Pyaz)", "confirmed": True, "source": "detector"}])
    assert r.status_code == 200
    assert {x["ingredient"] for x in r.get_json()["recommendations"]} == {"Cabbage", "Onion (Pyaz)"}


def test_detector_class_map_targets_are_ifct_and_unsupported_classes_are_blocked():
    import json
    doc = json.load(open(os.path.join(ROOT, "clinical-models", "config", "detector_class_map.json"), encoding="utf-8"))
    assert all(v is None or v in ic.ifct() for v in doc["map"].values())
    items = {i["detected_class"]: i for i in ic.triage(
        [{"class": "bread", "confidence": 0.99}, {"class": "tomato", "confidence": 0.99}], doc["map"])}
    assert items["bread"]["status"] == "unsupported" and items["bread"]["ingredient"] is None
    assert items["bread"]["alternatives"] == []   # no look-alike by spelling ("Soybean" used to be offered)
    assert items["tomato"]["ingredient"] == "Tomato, ripe"
    assert app.DETECTOR_CLASS_MAP == doc["map"]
