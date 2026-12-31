from bpr.temporal import Mondo, win


def _obo(parents, replaced=None):
    return {"parents": parents, "replaced": replaced or {}, "alt": {}, "obsolete": set(), "xref": {}}


def test_mondo_cur_and_ancestors():
    cur = _obo({"MONDO:3": {"MONDO:2"}, "MONDO:2": {"MONDO:1"}, "MONDO:1": {"MONDO:0000001"}}, {"MONDO:9": "MONDO:3"})
    t0 = _obo({"MONDO:3": set(), "MONDO:2": set()})
    m = Mondo(cur, t0)
    assert m.cur("MONDO:9") == "MONDO:3"
    assert m.ancestors("MONDO:3") == {"MONDO:2", "MONDO:1"}  # the root MONDO:0000001 is never an ancestor
    assert m.ancestors("MONDO:3", t0=True) == frozenset()  # T0 ontology has no is_a for it


def test_window_labels():
    assert [win(r) for r in ("21.06", "21.09", "23.06", "23.12", "26.06")] == ["T0", "valid", "valid", "test", "test"]
