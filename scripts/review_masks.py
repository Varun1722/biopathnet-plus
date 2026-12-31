"""Check each two-hop mask against independent 32-bit sparse traversal and a label-free pool."""
import json

import numpy as np
import scipy.sparse as sp

from bpr.areas import AREA_DOID, area_nodes_orig
from bpr.arms import Graph, RELEASE, VERSION
from bpr.kg import ROOT
from bpr.split import two_hop_mask


def adjacency(x, y, n):
    m = sp.csr_matrix((np.ones(len(x), dtype=np.int32), (x, y)), shape=(n, n))
    m = m + m.T
    m.data.fill(1)
    return m


def traverse(m, ids):
    present = np.zeros(m.shape[0], dtype=np.int32)
    present[ids] = 1
    for _ in range(2):
        present |= (m @ present > 0)
    return present.astype(bool)


def check():
    out = {}
    orig = Graph("orig")
    for graph, arms in ((orig, ("A0_primekg", "A0q_primekg_published_split")), (Graph("plus"), ("A1_plus",))):
        background = graph.non_label
        labels = graph.map_node_labels(orig, orig.labels)
        x, y = [np.concatenate([background[c].to_numpy(), labels[c].to_numpy()]) for c in ("x_index", "y_index")]
        n = background.height
        all_edges = adjacency(x, y, graph.n_nodes)
        unlabelled = adjacency(x[:n], y[:n], graph.n_nodes)
        for arm in arms:
            for area in AREA_DOID:
                held = area_nodes_orig(area, orig.nodes)
                if arm.startswith("A0q"):
                    grouped = {i for i, s in zip(orig.nodes["idx"], orig.nodes["src"]) if s == "MONDO_grouped"}
                    held -= grouped
                if graph is not orig:
                    members = {m for i, m in zip(orig.members["node_index"], orig.members["mondo"]) if i in held}
                    held = graph.nodes_for_members(members)
                ids = np.array(sorted(held), dtype=int)
                expected = traverse(all_edges, ids)
                np.testing.assert_array_equal(two_hop_mask(x, y, graph.n_nodes, ids), expected)
                pool = expected[x] & expected[y]
                d = RELEASE / VERSION / "zs_area" / arm / (area + "_42")
                stats = json.loads((d / "split_stats.json").read_text())
                assert [stats["n_nodes_pool"], stats["pool_edges"]] == [expected.sum(), pool.sum()]
                bg_only = traverse(unlabelled, ids)
                bg_pool = bg_only[x[:n]] & bg_only[y[:n]]
                out[f"{arm}/{area}"] = {"nodes": int(expected.sum()), "edges": int(pool.sum()),
                                         "eligible_background": int(pool[:n].sum()),
                                         "nodes_without_label_traversal": int(bg_only.sum()),
                                         "eligible_background_without_label_traversal": int(bg_pool.sum())}
    assert len(out) == 15
    (ROOT / "docs/reports/mask_audit_v0.2.json").write_text(json.dumps(out, indent=2))
    print(len(out), "masks verified", out["A0_primekg/cell_proliferation"])


if __name__ == "__main__":
    check()
