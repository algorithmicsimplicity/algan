"""Where the vendored Manim does without a dependency upstream imports at once.

``scripts/vendor_manim.py`` makes both edits: ``rotation_matrix`` works out what it
asked SciPy for, and ``Graph`` imports networkx when the first one is built.
"""

from __future__ import annotations

import numpy as np
import pytest

import algan.manim as mn
from algan import Scene
from algan.external_libraries.manim.utils.space_ops import normalize, rotation_matrix


@pytest.mark.parametrize(
    "axis",
    [(0, 0, 1), (1, 0, 0), (0, -3, 0), (1, 1, 0), (-0.3, 2, 0.7), (0, 0, 0)],
    ids=str,
)
def test_rotation_matrix_is_the_one_scipy_gives(axis):
    from scipy.spatial.transform import Rotation

    for angle in (0, 1e-5, np.pi / 2, np.pi, -2.5, 7.0):
        wanted = Rotation.from_rotvec(angle * normalize(axis)).as_matrix()
        np.testing.assert_allclose(rotation_matrix(angle, axis), wanted, atol=1e-12)
    homogeneous = rotation_matrix(1.0, axis, homogeneous=True)
    np.testing.assert_array_equal(homogeneous[:3, :3], rotation_matrix(1.0, axis))
    np.testing.assert_array_equal(homogeneous[3], (0, 0, 0, 1))


@pytest.mark.parametrize(
    ("layout", "wanted"),
    [
        ("circular", "circular_layout"),
        ("kamada_kawai", "kamada_kawai_layout"),
        ("planar", "planar_layout"),
        ("shell", "shell_layout"),
        ("spectral", "spectral_layout"),
        ("spiral", "spiral_layout"),
    ],
)
def test_a_graph_is_laid_out_by_the_networkx_layout_it_names(layout, wanted):
    import networkx as nx

    vertices, edges = [1, 2, 3, 4], [(1, 2), (2, 3), (3, 4), (4, 1), (1, 3)]
    graph = nx.Graph()
    graph.add_nodes_from(vertices)
    graph.add_edges_from(edges)
    places = getattr(nx.layout, wanted)(graph, scale=2)
    with Scene():
        mob = mn.Graph(vertices, edges, layout=layout)
        for vertex in vertices:
            place = mob.manim_mobject.vertices[vertex].get_center()[:2]
            np.testing.assert_allclose(place, places[vertex], atol=1e-5)
