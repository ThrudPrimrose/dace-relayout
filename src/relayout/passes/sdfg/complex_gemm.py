# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A complex product on split operands as real ones, so BLAS keeps running at the parts' precision.

``C = alpha op(A) op(B) + beta C`` has ``C_re = A_re B_re - A_im B_im`` and ``C_im = A_re B_im + A_im B_re``
(``op`` is the transposition flag of the node, which each real product keeps). A conjugating ``Dot``
flips the sign of the two terms holding ``A_im``. A real operand has no imaginary part, so its terms go.
With real ``alpha`` and ``beta`` the products write the parts of ``C`` in turn: the first takes ``beta``,
the second runs after it and adds to it (``beta = 1``). With a complex coefficient, a sum into ``C``
(``wcr``) or a product that takes no ``beta`` (:data:`WRITE_ONLY`), the products fill transients first and one map combines
them with the coefficients. ``MatMul``, ``Gemm``, ``BatchedMatMul``, ``Gemv`` and ``Dot`` split.
"""

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import dace
from dace import nodes, subsets
from dace.libraries.blas.nodes.gemm import Gemm
from dace.libraries.blas.nodes.matmul import MatMul
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import SDFGState
from ordered_set import OrderedSet

from relayout.flavour import EXTENDED
from relayout.passes.sdfg.common import LayoutError, as_range, data_name

__all__ = ["PRODUCT_NODES", "Product", "merge_gemms", "mergeable_products", "product_of", "split_gemm"]


@dataclass(frozen=True, slots=True)
class Connectors:
    """The connectors of a product node: its operands, the input it accumulates onto, and its result."""

    a: str
    b: str
    into: str | None
    out: str


PRODUCT_NODES = {
    "MatMul": Connectors("_a", "_b", None, "_c"),
    "Gemm": Connectors("_a", "_b", "_c", "_c"),
    "BatchedMatMul": Connectors("_a", "_b", None, "_c"),
    "Gemv": Connectors("_A", "_x", "_y", "_y"),
    "Dot": Connectors("_x", "_y", None, "_result"),
}

#: The products that only write their result: ``Dot`` takes no ``beta``, and spcl's ``BatchedMatMul`` drops ``alpha`` and
#: ``beta`` on the CPU and takes no ordering edge. Each term gets a transient of its own.
WRITE_ONLY = frozenset({"Dot"} if EXTENDED else {"Dot", "BatchedMatMul"})

#: Per part of the result, its terms: the parts of A and B (0 real, 1 imaginary) multiplied and the sign.
TERMS = (((0, 0, 1.0), (1, 1, -1.0)), ((0, 1, 1.0), (1, 0, 1.0)))
#: The same for ``conj(A) B``.
CONJUGATE_TERMS = (((0, 0, 1.0), (1, 1, 1.0)), ((0, 1, 1.0), (1, 0, -1.0)))

type Edge = MultiConnectorEdge[dace.Memlet]
#: A product node: its ``alpha``, ``beta`` and ``cin`` are DaCe properties, which no stub types.
ProductNode = Any


@dataclass(frozen=True, slots=True)
class Product:
    """One product node and how it splits."""

    node: ProductNode
    connectors: Connectors
    a: Edge
    b: Edge
    #: The edge bringing the old result in, when the node has one.
    into: Edge | None
    out: Edge
    alpha: complex
    beta: complex
    conjugate: bool
    #: The reduction summing the result into its array, when the output memlet has one.
    wcr: str | None

    @property
    def write_only(self) -> bool:
        return type(self.node).__name__ in WRITE_ONLY

    @property
    def staged(self) -> bool:
        """Whether the products fill transients that a map then combines."""
        return self.write_only or self.wcr is not None or self.alpha.imag != 0 or self.beta.imag != 0


def access_end(state: SDFGState, edge: Edge, node: nodes.Node) -> nodes.AccessNode | None:
    """The access node at the far end of ``edge``'s memlet path from ``node``, when the memlet names it."""
    path = state.memlet_path(edge)
    end = path[0].src if edge.dst is node else path[-1].dst
    if not isinstance(end, nodes.AccessNode) or edge.data.data != end.data or edge.data.other_subset is not None:
        return None
    return end


def product_of(state: SDFGState, node: ProductNode, parts: Mapping[str, tuple[str, ...]]) -> Product:
    """How the product ``node`` splits.

    :raises LayoutError: the node has no real form, with the reason."""
    where = f"split: product {node.label!r}"
    connectors = PRODUCT_NODES[type(node).__name__]
    ins = {e.dst_conn: e for e in state.in_edges(node) if not e.data.is_empty()}
    outs = [e for e in state.out_edges(node) if not e.data.is_empty()]
    known = {connectors.a, connectors.b, connectors.into}
    if not {connectors.a, connectors.b} <= set(ins) <= known or len(outs) != 1 or outs[0].src_conn != connectors.out:
        raise LayoutError(f"{where} has connectors {sorted(ins)}; a coefficient or index connector does not split")
    a, b, out = ins[connectors.a], ins[connectors.b], outs[0]
    into = ins.get(connectors.into) if connectors.into is not None else None
    sdfg = state.sdfg
    for edge in [a, b, out] + ([into] if into is not None else []):
        if access_end(state, edge, node) is None:
            raise LayoutError(f"{where} reaches {edge.data} other than straight from its array")
    whole = data_name(out.data)
    if whole not in parts:
        raise LayoutError(f"{where} writes {whole!r}, which does not split")
    operands = [data_name(a.data), data_name(b.data)]
    if not set(operands) & set(parts):
        raise LayoutError(f"{where} multiplies real arrays into the complex {whole!r}")
    complex_left = [n for n in operands if n not in parts and "complex" in sdfg.arrays[n].dtype.to_string()]
    if complex_left:
        raise LayoutError(f"{where} also reads or writes {complex_left}; split them with it")
    if into is not None and (data_name(into.data) != whole or into.data.subset != out.data.subset):
        raise LayoutError(f"{where} reads the old result from {into.data}, not from where it writes")
    properties = {p.attr_name: value for p, value in node.properties()}
    try:
        alpha, beta = complex(properties.get("alpha", 1)), complex(properties.get("beta", 0))
    except TypeError as err:
        found = f"alpha {properties.get('alpha')} and beta {properties.get('beta')}"
        raise LayoutError(f"{where}: {found} are not both numbers") from err
    wcr = next((e.data.wcr for e in state.memlet_path(out) if e.data.wcr is not None), None)
    if wcr is not None and beta != 0:
        raise LayoutError(f"{where} sums into its result and also scales it by beta")
    conjugate = bool(properties.get("conjugate", False))
    product = Product(node, connectors, a, b, into, out, alpha, beta, conjugate, None if wcr is None else str(wcr))
    if product.staged and beta != 0 and into is None and state.entry_node(node) is not None:
        raise LayoutError(f"{where} scales its result in place by a complex beta inside a map")
    return product


def number(coefficient: object) -> complex:
    """A coefficient of a product, a DaCe property that may hold a symbolic value; NaN, equal to none, for a symbol."""
    try:
        return complex(coefficient)  # type: ignore[call-overload, no-any-return]
    except TypeError:
        return complex("nan")


def split_gemm(
    state: SDFGState,
    product: Product,
    parts: Mapping[str, tuple[str, ...]],
    twins: Mapping[nodes.Node, tuple[nodes.Node, nodes.Node]],
) -> tuple[list[nodes.Node], list[nodes.Node]]:
    """Replace ``product`` of ``state`` by real ones on the part access nodes ``twins`` holds (see the
    module). Returns the new nodes an ordering edge into the node must precede and those an ordering edge
    out of it must follow."""
    node = product.node
    kind = type(node).__name__
    sources = [state.memlet_path(edge)[0].src for edge in (product.a, product.b)]
    split = [edge.data.data in parts for edge in (product.a, product.b)]
    terms = [
        [t for t in part if (split[0] or not t[0]) and (split[1] or not t[1])]
        for part in (CONJUGATE_TERMS if product.conjugate else TERMS)
    ]
    whole = data_name(product.out.data)
    destinations = twins[state.memlet_path(product.out)[-1].dst]
    old = None if product.into is None else state.memlet_path(product.into)[0].src
    firsts: list[nodes.Node] = []
    lasts: list[nodes.Node] = []
    apart = product.write_only
    staged: list[list[tuple[nodes.AccessNode, float]]] = []
    for c, part in enumerate(terms):
        name = parts[whole][c]
        previous: nodes.AccessNode | None = None
        staged.append([])
        for t, (i, j, sign) in enumerate(part):
            real = copy.deepcopy(node)
            real.label = f"{node.label}_{('re', 'im')[c]}{t}"
            state.add_node(real)
            firsts.append(real)
            for conn, edge, source, is_split, k in (
                (product.connectors.a, product.a, sources[0], split[0], i),
                (product.connectors.b, product.b, sources[1], split[1], j),
            ):
                path = state.memlet_path(edge)
                memlet = copy.deepcopy(edge.data)
                if is_split:
                    memlet.data = parts[data_name(edge.data)][k]
                    source = twins[source][k]
                state.add_memlet_path(
                    source, *[e.dst for e in path[:-1]], real, dst_conn=conn, memlet=memlet, propagate=False
                )
            adds = previous is not None
            coefficient = 1.0 if apart else sign if product.staged else sign * product.alpha.real
            keep = 1.0 if adds else 0.0 if product.staged else product.beta.real
            set_coefficients(real, coefficient, keep)
            accumulator = product.connectors.into
            if accumulator is not None:
                real.remove_in_connector(accumulator)
            if previous is not None:
                if accumulator is None:  # reads its output in place, so it only needs to run second
                    state.add_nedge(previous, real, dace.Memlet())
                else:
                    memlet = copy.deepcopy(product.out.data)
                    memlet.data, memlet.wcr = previous.data, None
                    if product.staged:
                        memlet = dace.Memlet.from_array(previous.data, state.sdfg.arrays[previous.data])
                    real.add_in_connector(accumulator, force=True)  # "_c" also names the output
                    state.add_edge(previous, None, real, accumulator, memlet)
            elif not product.staged and product.into is not None and product.beta != 0:
                assert old is not None and accumulator is not None
                path = state.memlet_path(product.into)
                memlet = copy.deepcopy(product.into.data)
                memlet.data = name
                real.add_in_connector(accumulator, force=True)  # "_c" also names the output
                state.add_memlet_path(
                    twins[old][c], *[e.dst for e in path[:-1]], real,
                    dst_conn=accumulator, memlet=memlet, propagate=False,
                )  # fmt: skip
            if kind == "Gemm":
                real.cin = accumulator in real.in_connectors
            last = apart or t + 1 == len(part)
            if product.staged:
                shared = previous.data if previous is not None else transient(state, product, parts, c, t)
                access = state.add_access(shared)
                memlet = dace.Memlet.from_array(shared, state.sdfg.arrays[shared])
                state.add_edge(real, product.connectors.out, access, None, memlet)
                previous = None if apart else access
                if last:
                    staged[c].append((access, sign if apart else 1.0))
                continue
            memlet = copy.deepcopy(product.out.data)
            memlet.data = name
            if not last:
                previous = state.add_access(name)
                state.add_edge(real, product.connectors.out, previous, None, memlet)
            else:
                path = state.memlet_path(product.out)
                state.add_memlet_path(
                    real, *[e.dst for e in path[:-1]], destinations[c],
                    src_conn=product.connectors.out, memlet=memlet, propagate=False,
                )  # fmt: skip
                lasts.append(real)
    if product.staged:
        read, exit_node = combine(state, product, parts, staged, twins)
        firsts.extend(read)
        lasts = [exit_node]
    remove_paths(state, product)
    state.remove_node(node)
    return firsts, lasts


def set_coefficients(node: ProductNode, alpha: float, beta: float) -> None:
    """``alpha`` and ``beta`` of a real product; a ``Dot`` has neither, and the combining map applies them."""
    names = {p.attr_name for p, _ in node.properties()}
    if "alpha" in names:
        node.alpha, node.beta = alpha, beta
    if "conjugate" in names:
        node.conjugate = False


def transient(state: SDFGState, product: Product, parts: Mapping[str, tuple[str, ...]], c: int, t: int) -> str:
    """A new transient for one staged term, shaped as the result's subset."""
    sdfg = state.sdfg
    desc = sdfg.arrays[parts[data_name(product.out.data)][c]]
    shape = as_range(product.out.data.subset).size()
    name, _ = sdfg.add_transient(
        f"{product.node.label}_p{c}{t}", shape, desc.dtype, storage=desc.storage, find_new_name=True
    )
    return str(name)


def scaled(factor: complex, re: str, im: str) -> tuple[list[str], list[str]]:
    """The signed terms ``factor * (re + i im)`` adds to the real and to the imaginary part."""
    out: tuple[list[str], list[str]] = ([], [])
    for target, coefficient, value in (
        (0, factor.real, re),
        (0, -factor.imag, im),
        (1, factor.real, im),
        (1, factor.imag, re),
    ):
        if coefficient == 0 or value == "":
            continue
        term = value if abs(coefficient) == 1 else f"{abs(coefficient)!r} * {value}"
        out[target].append(f"{'-' if coefficient < 0 else '+'} {term}")
    return out


def combine(
    state: SDFGState,
    product: Product,
    parts: Mapping[str, tuple[str, ...]],
    staged: Sequence[Sequence[tuple[nodes.AccessNode, float]]],
    twins: Mapping[nodes.Node, tuple[nodes.Node, nodes.Node]],
) -> tuple[list[nodes.Node], nodes.Node]:
    """A map writing ``alpha P + beta C`` into both parts of the result from the staged terms of ``P`` (each
    with its sign), reading the old parts of ``C`` in the same tasklet that writes them. Returns the new
    access nodes that read the old result outside the node's own input, and the map's exit."""
    label = product.node.label
    ranges = as_range(product.out.data.subset)
    sizes = ranges.size()
    kept = [k for k, size in enumerate(sizes) if size != 1]
    index = {k: f"__g{k}" for k in kept}
    maps = {index[k]: f"0:{sizes[k]}" for k in kept} or {"__g": "0:1"}
    point = ", ".join(index.get(k, "0") for k in range(len(sizes)))
    place = list(ranges.ranges)
    for k in kept:
        begin, _, step = place[k]
        at = begin + dace.symbol(index[k]) * step
        place[k] = (at, at, 1)
    target = subsets.Range(place)
    values: list[str] = []
    inputs: dict[str, nodes.AccessNode] = {}
    for c, terms in enumerate(staged):
        signed = []
        for t, (access, sign) in enumerate(terms):
            inputs[f"p{c}{t}"] = access
            signed.append(f"{'-' if sign < 0 else '+'} p{c}{t}")
        value = " ".join(signed).removeprefix("+ ")
        values.append(value if value.isidentifier() else f"({value})")
    reads_old = product.beta != 0
    old_names = ["o0", "o1"] if reads_old else []
    real, imag = scaled(product.alpha, values[0], values[1])
    if reads_old:
        for bucket, extra in zip((real, imag), scaled(product.beta, "o0", "o1"), strict=True):
            bucket.extend(extra)
    code = "\n".join(f"c{c} = {' '.join(bucket).removeprefix('+ ') or '0.0'}" for c, bucket in enumerate((real, imag)))
    entry, exit_node = state.add_map(f"{label}_combine", maps)
    tasklet = state.add_tasklet(f"{label}_combine", set(inputs) | set(old_names), {"c0", "c1"}, code)
    for name, access in inputs.items():
        state.add_memlet_path(
            access, entry, tasklet, dst_conn=name, memlet=dace.Memlet(f"{access.data}[{point}]"), propagate=False
        )
    whole = data_name(product.out.data)
    read: list[nodes.Node] = []
    for c in range(2 if reads_old else 0):
        entries: list[nodes.Node] = []
        if product.into is None:
            source: nodes.Node = state.add_access(parts[whole][c])
            read.append(source)
        else:
            path = state.memlet_path(product.into)
            source, entries = twins[path[0].src][c], [e.dst for e in path[:-1]]
        state.add_memlet_path(
            source, *entries, entry, tasklet, dst_conn=f"o{c}",
            memlet=dace.Memlet(data=parts[whole][c], subset=copy.deepcopy(target)), propagate=False,
        )  # fmt: skip
    path = state.memlet_path(product.out)
    for c in range(2):
        memlet = dace.Memlet(data=parts[whole][c], subset=copy.deepcopy(target), wcr=product.wcr)
        state.add_memlet_path(
            tasklet, exit_node, *[e.dst for e in path[:-1]], twins[path[-1].dst][c],
            src_conn=f"c{c}", memlet=memlet, propagate=False,
        )  # fmt: skip
    return read, exit_node


def remove_paths(state: SDFGState, product: Product) -> None:
    """Remove the memlet paths of the replaced node, keeping each scope connector another edge still uses."""
    edges = [e for e in (product.a, product.b, product.into) if e is not None]
    for edge in edges:
        for step in reversed(state.memlet_path(edge)):
            state.remove_edge(step)
            if not isinstance(step.src, nodes.EntryNode):
                break
            if any(e.src_conn == step.src_conn for e in state.out_edges(step.src)):
                break
            step.src.remove_out_connector(step.src_conn)
            assert step.src_conn is not None
            step.src.remove_in_connector("IN_" + step.src_conn.removeprefix("OUT_"))
    for step in state.memlet_path(product.out):
        state.remove_edge(step)
        if not isinstance(step.dst, nodes.ExitNode):
            break
        if any(e.dst_conn == step.dst_conn for e in state.in_edges(step.dst)):
            break
        step.dst.remove_in_connector(step.dst_conn)
        assert step.dst_conn is not None
        step.dst.remove_out_connector("OUT_" + step.dst_conn.removeprefix("IN_"))


@dataclass(frozen=True, slots=True)
class Group:
    """The four real products :func:`split_gemm` made of one complex ``MatMul`` or ``Gemm``."""

    #: (part of A, part of B) -> the product.
    products: dict[tuple[int, int], ProductNode]
    #: The access nodes holding the first product of each part.
    between: tuple[nodes.AccessNode, nodes.AccessNode]


def mergeable_products(state: SDFGState, by_part: Mapping[str, tuple[str, int]]) -> list[Group]:
    """The groups of real products of ``state`` that are one complex ``MatMul`` or ``Gemm`` with real
    coefficients on the parts of ``by_part`` (part -> complex array, part index).

    All four read the parts of the two operands through the same access nodes, subsets and transpositions and scale by
    one ``alpha``, both parts of the result have one subset (a ``Gemm`` reads the old result there too) and one
    ``beta``, and only the second product reads what the first wrote."""
    chains: dict[object, list[tuple[int, dict[tuple[int, int], ProductNode], nodes.AccessNode]]] = {}
    products: list[ProductNode] = [n for n in state.nodes() if isinstance(n, MatMul | Gemm)]
    for second in [n for n in products if n.beta == 1]:
        made = {e.data.data for e in state.out_edges(second)}
        before = [
            e.src
            for e in state.in_edges(second)
            if (e.data.is_empty() or e.dst_conn == "_c") and isinstance(e.src, nodes.AccessNode) and e.src.data in made
        ]
        if len(before) != 1 or before[0].data not in by_part:
            continue
        between = before[0]
        writers = state.in_edges(between)
        first: ProductNode = writers[0].src if len(writers) == 1 else None
        if type(first) is not type(second) or state.out_degree(between) != 1:
            continue
        name, c = by_part[between.data]
        found: dict[tuple[int, int], ProductNode] = {}
        #: The operands, their transposition flags and the coefficient.
        operands: set[tuple[object, ...]] = set()
        #: (side, part) -> the access nodes and subsets it is read through; then the subsets written.
        read: dict[tuple[str, int], set[tuple[nodes.Node, str]]] = {}
        written: set[str] = set()
        for node, (i, j, sign) in zip((first, second), TERMS[c], strict=True):
            ins = {e.dst_conn: e for e in state.in_edges(node) if not e.data.is_empty()}
            outs = [e for e in state.out_edges(node) if not e.data.is_empty()]
            old = ins.pop("_c", None)
            if set(ins) != {"_a", "_b"} or len(outs) != 1:
                break
            if old is not None:
                if not isinstance(old.src, nodes.AccessNode) or by_part.get(data_name(old.data)) != (name, c):
                    break
                written.add(str(old.data.subset))
            if not all(isinstance(e.src, nodes.AccessNode) and e.data.data in by_part for e in ins.values()):
                break
            a, b = by_part[data_name(ins["_a"].data)], by_part[data_name(ins["_b"].data)]
            if (a[1], b[1]) != (i, j) or not isinstance(outs[0].dst, nodes.AccessNode):
                break
            if by_part.get(data_name(outs[0].data)) != (name, c):
                break
            found[(i, j)] = node
            operands.add((a[0], b[0], node.transA, node.transB, number(node.alpha) * sign))
            read.setdefault(("a", i), set()).add((ins["_a"].src, str(ins["_a"].data.subset)))
            read.setdefault(("b", j), set()).add((ins["_b"].src, str(ins["_b"].data.subset)))
            written.add(str(outs[0].data.subset))
        if len(found) != 2 or len(operands) != 1 or len(written) != 1:
            continue
        if any(len(reads) != 1 for reads in read.values()):
            continue
        sides = tuple(next(iter(read[side, k])) for side in "ab" for k in (0, 1))
        start = (type(first), number(first.beta), "_c" in first.in_connectors)
        chains.setdefault((start, operands.pop(), name, sides, written.pop()), []).append((c, found, between))
    groups: list[Group] = []
    for chain in chains.values():
        by_c = {c: (found, between) for c, found, between in chain}
        # two chains of one part are two products alike, whose parts cannot be told apart
        if len(chain) == 2 and set(by_c) == {0, 1}:
            groups.append(Group({**by_c[0][0], **by_c[1][0]}, (by_c[0][1], by_c[1][1])))
    return groups


def merge_gemms(state: SDFGState, by_part: Mapping[str, tuple[str, int]]) -> None:
    """Each :func:`mergeable_products` group replaced by one complex product: it reads the complex
    operands through their real parts' access nodes and writes the complex result through the real part's
    (memlets naming the complex arrays), which ``zip_complex`` then joins. The imaginary parts' access nodes stay,
    ordered before or after the product as they were, so each still pairs with the real one of its own time."""
    for group in mergeable_products(state, by_part):
        first = group.products[(0, 0)]
        second = group.products[(1, 1)]
        whole = copy.deepcopy(first)
        whole.label = whole.label.removesuffix("_re0")
        state.add_node(whole)
        for edge in [e for e in state.in_edges(first) if not e.data.is_empty()]:
            memlet = copy.deepcopy(edge.data)
            memlet.data = by_part[data_name(edge.data)][0]
            state.add_edge(edge.src, None, whole, edge.dst_conn, memlet)
        result = next(e for e in state.out_edges(second) if not e.data.is_empty())
        memlet = copy.deepcopy(result.data)
        memlet.data = by_part[data_name(result.data)][0]
        state.add_edge(whole, "_c", result.dst, None, memlet)
        for node in group.products.values():
            for edge in state.in_edges(node):
                if edge.data.is_empty() and edge.src not in group.between:
                    state.add_nedge(edge.src, whole, dace.Memlet())
            for edge in state.out_edges(node):
                if edge.data.is_empty():
                    state.add_nedge(whole, edge.dst, dace.Memlet())
        products = [*group.products.values()]
        sources = OrderedSet(e.src for node in products for e in state.in_edges(node)) - set(group.between)
        sinks = OrderedSet(e.dst for node in products for e in state.out_edges(node)) - set(group.between)
        for node in [*products, *group.between]:
            state.remove_node(node)
        for node in [n for n in sources | sinks if isinstance(n, nodes.AccessNode) and by_part.get(n.data, ("", 0))[1]]:
            ends = (node, whole) if node in sources else (whole, node)
            state.add_nedge(*ends, dace.Memlet())
