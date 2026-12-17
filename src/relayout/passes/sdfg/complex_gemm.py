# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A complex matrix product on split operands as four real ones: ``C_re = A_re B_re - A_im B_im`` and
``C_im = A_re B_im + A_im B_re``, each a real ``MatMul`` (BLAS keeps running, at the parts' precision), their
results combined by one map into the parts of ``C``.
"""

import ast
import copy
from collections.abc import Mapping

import dace
from dace import nodes, subsets
from dace.libraries.blas.nodes.matmul import MatMul
from dace.sdfg.state import SDFGState

from relayout.passes.sdfg.common import LayoutError, as_range, data_name

__all__ = ["is_complex_gemm", "merge_gemms", "split_gemm"]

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
    component = sdfg.arrays[parts[data_name(result)][0]].dtype
    products: list[list[nodes.AccessNode]] = []
    for c, terms in enumerate(PRODUCTS):
        products.append([])
        for a, b, _ in terms:
            name, desc = sdfg.add_transient(f"{node.label}_p{c}{a}{b}", sizes, component, find_new_name=True)
            product = copy.deepcopy(node)
            state.add_node(product)
            for conn, edge, k in (("_a", ins["_a"], a), ("_b", ins["_b"], b)):
                memlet = copy.deepcopy(edge.data)
                memlet.data = parts[data_name(edge.data)][k]
                state.add_edge(twins[edge.src][k], None, product, conn, memlet)
            access = state.add_access(name)
            state.add_edge(product, "_c", access, None, dace.Memlet.from_array(name, desc))
            products[c].append(access)
    combine(state, node.label, products, result, parts[data_name(result)], twins[outs[0].dst])
    for edge in edges:
        state.remove_edge(edge)
    state.remove_node(node)


def access(node: nodes.Node) -> nodes.AccessNode:
    assert isinstance(node, nodes.AccessNode), f"{node} is a split array's access node"
    return node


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
        output_nodes={into[c]: access(targets[c]) for c in range(2)},
    )


def merge_gemms(state: SDFGState, by_part: Mapping[str, tuple[str, int]]) -> None:
    """Each group of four real ``MatMul`` nodes and the map combining them that :func:`split_gemm` made on
    parts of ``by_part`` (part -> complex array, part index) replaced by one complex ``MatMul``: it reads the
    complex operands through their real parts' access nodes and writes the complex result through the real
    part's (memlets naming the complex arrays), which ``zip_complex`` then joins."""
    for tasklet in [n for n in state.nodes() if isinstance(n, nodes.Tasklet)]:
        group = gemm_group(state, tasklet, by_part)
        if group is not None:
            replace_group(state, tasklet, *group, by_part)


def gemm_group(
    state: SDFGState, tasklet: nodes.Tasklet, by_part: Mapping[str, tuple[str, int]]
) -> tuple[dict[tuple[int, int], MatMul], list[dace.Memlet]] | None:
    """The four products (by part pair) a combining ``tasklet`` adds, and its two output memlets (real,
    imaginary), when ``tasklet`` is one; else None."""
    entry = state.entry_node(tasklet)
    if entry is None or len(state.in_edges(tasklet)) != 4 or len(state.out_edges(tasklet)) != 2:
        return None
    products: dict[tuple[int, int], MatMul] = {}
    inputs: dict[str, tuple[int, int]] = {}
    for edge in state.in_edges(tasklet):
        source = state.memlet_path(edge)[0].src
        writers = state.in_edges(source) if isinstance(source, nodes.AccessNode) else []
        if len(writers) != 1 or not isinstance(writers[0].src, MatMul):
            return None
        product = writers[0].src
        operands = {e.dst_conn: data_name(e.data) for e in state.in_edges(product) if not e.data.is_empty()}
        if set(operands) != {"_a", "_b"} or any(name not in by_part for name in operands.values()):
            return None
        pair = (by_part[operands["_a"]][1], by_part[operands["_b"]][1])
        products[pair] = product
        inputs[edge.dst_conn] = pair
    outputs = {e.src_conn: state.memlet_path(e)[-1] for e in state.out_edges(tasklet)}
    targets = {by_part[data_name(e.data)][1]: e.data for e in outputs.values() if e.data.data in by_part}
    if len(products) != 4 or set(targets) != {0, 1}:
        return None
    by_output = {by_part[data_name(e.data)][1]: conn for conn, e in outputs.items()}
    names = {pair: conn for conn, pair in inputs.items()}
    expected = "\n".join(
        f"{by_output[c]} = {names[(a0, b0)]} {terms[1][2]} {names[(a1, b1)]}"
        for c, terms in enumerate(PRODUCTS)
        for (a0, b0, _), (a1, b1, _) in [terms]
    )
    if ast.unparse(ast.parse(tasklet.code.as_string)) != ast.unparse(ast.parse(expected)):
        return None
    return products, [targets[0], targets[1]]


def replace_group(
    state: SDFGState,
    tasklet: nodes.Tasklet,
    products: dict[tuple[int, int], MatMul],
    targets: list[dace.Memlet],
    by_part: Mapping[str, tuple[str, int]],
) -> None:
    """One complex ``MatMul`` in place of ``products`` and the map of ``tasklet`` combining them."""
    first = products[(0, 0)]
    operands = {e.dst_conn: e for e in state.in_edges(first)}
    whole = copy.deepcopy(first)
    state.add_node(whole)
    for conn, edge in operands.items():
        memlet = copy.deepcopy(edge.data)
        memlet.data = by_part[data_name(edge.data)][0]
        state.add_edge(edge.src, None, whole, conn, memlet)
    result = state.memlet_path(next(e for e in state.out_edges(tasklet) if e.data.data == targets[0].data))[-1]
    memlet = copy.deepcopy(targets[0])
    memlet.data = by_part[data_name(targets[0])][0]
    memlet.subset = combined_subset(state, tasklet, targets[0])
    state.add_edge(whole, "_c", result.dst, None, memlet)
    entry = state.entry_node(tasklet)
    assert entry is not None, "a combining tasklet sits in its map"
    exit_node = state.exit_node(entry)
    assert exit_node is not None, "a map has its exit"
    doomed: list[nodes.Node] = [entry, exit_node, tasklet, *products.values()]
    for product in products.values():
        doomed.extend(e.dst for e in state.out_edges(product))
    for node in doomed:
        if node in state.nodes():
            state.remove_node(node)
    for node in [n for n in state.data_nodes() if state.degree(n) == 0]:
        state.remove_node(node)


def combined_subset(state: SDFGState, tasklet: nodes.Tasklet, point: dace.Memlet) -> subsets.Range:
    """The range the combining map writes, its outer memlet's subset."""
    entry = state.entry_node(tasklet)
    assert entry is not None, "a combining tasklet sits in its map"
    exit_node = state.exit_node(entry)
    outer = next(e for e in state.out_edges(exit_node) if e.data.data == point.data)
    return as_range(copy.deepcopy(outer.data.subset))
