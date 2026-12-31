import polars as pl
import pytest

from bpr.labels import Mondo, validate

OBO = """[Term]
id: MONDO:0000001
name: live disease
xref: UMLS:C0000001 {source="MONDO:equivalentTo"}
xref: HP:0000001 {source="MONDO:otherHierarchy"}

[Term]
id: MONDO:0000002
name: old
is_obsolete: true
replaced_by: MONDO:0000001

[Term]
id: MONDO:0000003
name: dead
is_obsolete: true
consider: MONDO:0000001
"""


def test_mondo_mapping(tmp_path):
    p = tmp_path / "m.obo"
    p.write_text(OBO)
    m = Mondo(p)
    assert m.map("MONDO:0000001") == ("MONDO:0000001", "mondo_native")
    assert m.map("MONDO:0000002") == ("MONDO:0000001", "mondo_replaced")
    assert m.map("MONDO:0000003")[0] is None
    assert m.map("UMLS:C0000001") == ("MONDO:0000001", "xref_umls")
    assert m.map("HP:0000001")[0] is None  # only MONDO:equivalentTo xrefs count
    assert m.map("['Error']")[1] == "bad_id"


def test_validate_rejects_duplicates():
    row = {"drugbank_id": "DB00001", "mondo": "MONDO:0000001", "relation": "indication"}
    with pytest.raises(AssertionError):
        validate("x", pl.DataFrame([row, row]))
