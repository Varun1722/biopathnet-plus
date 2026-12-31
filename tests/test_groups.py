import collections

from bpr.groups import Rule


class FakeMondo:
    def __init__(self, parents):
        self.parents = parents

    def cur(self, m):
        return m

    def ancestors(self, m):
        out, stack = set(), list(self.parents.get(m, ()))
        while stack:
            x = stack.pop()
            if x not in out:
                out.add(x)
                stack.extend(self.parents.get(x, ()))
        return frozenset(out)


def rule(names, parents, ndesc):
    r = object.__new__(Rule)  # skip the ontology file
    r.name, r.m, r.ndesc = names, FakeMondo(parents), collections.Counter(ndesc)
    return r


def test_only_the_member_without_shared_word_or_close_ancestor_is_unrelated():
    names = {"A": "alcohol-related disorders", "B": "breast cancer", "C": "alcohol abuse", "D": "ethanol dependence"}
    parents = {"A": {"sub"}, "D": {"sub"}, "sub": {"root"}, "B": {"root"}, "C": {"root"}}
    r = rule(names, parents, {"sub": 40, "root": 20000})
    # C shares a word with the group name, D a narrow ancestor with the name-giving member A; B shares only the root
    assert r.unrelated("alcohol-related disorders", ["A", "B", "C", "D"]) == ["B"]


def test_group_without_name_giving_member_uses_the_other_members():
    names = {"E": "retinitis pigmentosa 1", "F": "retinitis pigmentosa 2", "G": "pancreatitis", "H": "cone dystrophy 3"}
    parents = {"E": {"eye"}, "F": {"eye"}, "H": {"eye"}, "eye": {"root"}, "G": {"root"}}
    r = rule(names, parents, {"eye": 300, "root": 20000})
    assert r.unrelated("inherited retinal disorder group", ["E", "F", "G", "H"]) == ["G"]
