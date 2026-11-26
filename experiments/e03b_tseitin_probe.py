"""E3b -- probing order needed for Tseitin contradictions on small cubic graphs.

For every connected cubic graph in a small catalogue we report the smallest s
such that the s-probing closure PP_s refutes the Tseitin formula, its nested
probing depth (hardness) and its resolution width.

Run:  .venv/bin/python experiments/e03b_tseitin_probe.py
"""
import itertools
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import networkx as nx

from frsd.core import cdcl, tseitin
from frsd.probing import hardness, probe_closure, resolution_width

graphs = {
    "K4 (4 vertices, 6 edges)": nx.complete_graph(4),
    "K3,3 (6 vertices, 9 edges)": nx.complete_bipartite_graph(3, 3),
    "prism (6 vertices, 9 edges)": nx.circular_ladder_graph(3),
    "cube Q3 (8 vertices, 12 edges)": nx.hypercube_graph(3),
    "Wagner graph (8 vertices, 12 edges)": nx.circulant_graph(8, [1, 4]),
    "Petersen (10 vertices, 15 edges)": nx.petersen_graph(),
    "Heawood (14 vertices, 21 edges)": nx.heawood_graph(),
}
print(f"{'graph':38s} {'vars':>4s} {'cls':>4s} {'min s':>6s} {'hardness':>9s} {'res.width':>10s} {'sec':>6s}")
for name, G in graphs.items():
    G = nx.convert_node_labels_to_integers(G)
    charge = {v: 0 for v in G.nodes()}
    charge[0] = 1
    n, cls, _ = tseitin(G, charge)
    assert cdcl(cls)[0] is False
    t0 = time.time()
    smin = None
    smax = 4 if n <= 15 else 3
    for s in range(1, smax + 1):
        if probe_closure(n, cls, s)[0]:
            smin = s
            break
    hd = hardness(n, cls, 5 if n <= 12 else 4)
    w = resolution_width(n, cls, 6) if n <= 12 else None
    print(f"{name:38s} {n:4d} {len(cls):4d} {str(smin) if smin else '>' + str(smax):>6s} "
          f"{hd if hd <= (5 if n <= 12 else 4) else '>max':>9} {str(w) if w else '-':>10s} {time.time()-t0:6.1f}", flush=True)
