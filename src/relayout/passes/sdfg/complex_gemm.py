# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A complex matrix product on split operands as four real ones: ``C_re = A_re B_re - A_im B_im`` and
``C_im = A_re B_im + A_im B_re``, each a real ``MatMul`` (BLAS keeps running, at the parts' precision), their
results combined by one map into the parts of ``C``.
"""

import copy
from collections.abc import Mapping

import dace
from dace import nodes, subsets
from dace.libraries.blas.nodes.matmul import MatMul
from dace.sdfg.state import SDFGState

from relayout.passes.sdfg.common import LayoutError, as_range

__all__ = ["is_complex_gemm", "split_gemm"]

#: Which part products of A and B (0 real, 1 imaginary) form each part of C, with their signs.
PRODUCTS = (((0, 0, "+"), (1, 1, "-")), ((0, 1, "+"), (1, 0, "+")))


def is_complex_gemm(node: nodes.Node) -> bool:
    return isinstance(node, MatMul)


def split_gemm(
    state: SDFGState,
    node: MatMul,
    parts: Mapping[str, tuple[str, ...]],
    twins: Mapping[nodes.Node, tuple[nodes.Node, nodes.Node]],
) -> None:
    """Replace the complex ``MatMul`` ``node`` of ``state``, whose operands and result are arrays of
    ``parts`` read and written straight through access nodes, by four real ones on the part access
    nodes ``twins`` holds for them, and a map combining their results into the parts of the result."""
    sdfg = state.sdfg
    ins = {e.dst_conn: e for e in state.in_edges(node)}
    outs = list(state.out_edges(node))
    if set(ins) != {"_a", "_b"} or len(outs) != 1:
        raise LayoutError(f"split: matrix product {node.label!r} has connectors {sorted(ins)}; only _a @ _b splits")
    edges = [ins["_a"], ins["_b"], outs[0]]
    for edge in edges:
        end = edge.src if edge.dst is node else edge.dst
        if not isinstance(end, nodes.AccessNode) or end not in twins or edge.data.data != end.data:
            raise LayoutError(f"split: {node.label!r} reaches {edge.data} other than straight from a split array")
    result = outs[0].data
    if result.wcr is not None:
        raise LayoutError(f"split: {node.label!r} accumulates its product; only an assignment splits")
    sizes = [size for size in as_range(result.subset).size() if size != 1]
    component = sdfg.arrays[parts[result.data][0]].dtype
    products: list[list[nodes.AccessNode]] = []
    for c, terms in enumerate(PRODUCTS):
        products.append([])
        for a, b, _ in terms:
            name, desc = sdfg.add_transient(f"{node.label}_p{c}{a}{b}", sizes, component, find_new_name=True)
            product = copy.deepcopy(node)
            state.add_node(product)
            for conn, edge, k in (("_a", ins["_a"], a), ("_b", ins["_b"], b)):
                memlet = copy.deepcopy(edge.data)
                memlet.data = parts[edge.data.data][k]
                state.add_edge(twins[edge.src][k], None, product, conn, memlet)
            access = state.add_access(name)
            state.add_edge(product, "_c", access, None, dace.Memlet.from_array(name, desc))
            products[c].append(access)
    combine(state, node.label, products, result, parts[result.data], twins[outs[0].dst])
    for edge in edges:
        state.remove_edge(edge)
    state.remove_node(node)


def combine(
    state: SDFGState,
    label: str,
    products: list[list[nodes.AccessNode]],
    result: dace.Memlet,
    into: tuple[str, ...],
    targets: tuple[nodes.Node, nodes.Node],
) -> None:
    """A map over the product shape writing each part of ``result`` (the complex product's memlet, its
    array split ``into``, whose access nodes are ``targets``) from its two real products, with the signs
    of :data:`PRODUCTS`."""
    ranges = as_range(result.subset)
    kept = [k for k, size in enumerate(ranges.size()) if size != 1]
    index = [f"__g{k}" for k in range(len(kept))]
    maps = {i: f"0:{ranges.size()[k]}" for i, k in zip(index, kept, strict=True)}
    point = ", ".join(index)
    place = list(ranges.ranges)
    for i, k in zip(index, kept, strict=True):
        begin, _, step = place[k]
        at = begin + dace.symbol(i) * step
        place[k] = (at, at, 1)
    target = str(subsets.Range(place))
    inputs = {
        f"p{c}{t}": dace.Memlet(f"{access.data}[{point}]")
        for c, accesses in enumerate(products)
        for t, access in enumerate(accesses)
    }
    outputs = {f"c{c}": dace.Memlet(f"{into[c]}[{target}]") for c in range(2)}
    code = "\n".join(f"c{c} = p{c}0 {PRODUCTS[c][1][2]} p{c}1" for c in range(2))
    state.add_mapped_tasklet(
        f"{label}_combine",
        maps,
        inputs,
        code,
        outputs,
        external_edges=True,
        input_nodes={access.data: access for accesses in products for access in accesses},
        output_nodes={into[c]: targets[c] for c in range(2)},
    )
