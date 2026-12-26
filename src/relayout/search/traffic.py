# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The memory traffic of a piece of a program: every access, and how often the code around it runs.

One walk serves the cost model and the ledger. An access is an address (in elements of the array the program
owns) under the loops around it: map parameters, loop regions, and the dimensions of a memlet that covers a range.
A nested SDFG is entered with its symbols and containers bound to the caller's, so its accesses are the caller's.
What has no static count (a branch, a while loop, an index read from data) is refused by name.

:meth:`Traffic.count` prices the addresses: a step of a loop moves an access by its stride, the fraction
``min(1, |stride| / block)`` of a new block, each time the loops outside it come around, and the loops inside it
start over from their first element. Accesses a constant number
of iterations apart reuse each other's blocks (a stencil), any others are streams of their own.
"""

import contextlib
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace

import dace
import numpy
import numpy.typing
import sympy
from dace import data, nodes, subsets, symbolic
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.libraries.standard.nodes.fill import FillLibraryNode
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import (
    BreakBlock,
    ConditionalBlock,
    ContinueBlock,
    ControlFlowRegion,
    FunctionCallRegion,
    LoopRegion,
    NamedRegion,
    ReturnBlock,
    SDFGState,
)
from dace.sdfg.utils import get_view_edge
from dace.transformation.passes.analysis import loop_analysis

from relayout.passes.sdfg.common import LayoutError, SymbolicLike, as_expr, as_range, data_name, is_view

type Points = numpy.typing.NDArray[numpy.int64]

__all__ = ["Frame", "Traffic", "Uncountable", "binds_view", "loop_frame", "region_traffic", "runs"]

#: Storage that is no memory traffic: registers and GPU shared memory.
LOCAL_STORAGE = frozenset({dace.StorageType.Register, dace.StorageType.GPU_Shared})

#: Library nodes that move each element of their memlets once.
COPIES = (CopyLibraryNode, FillLibraryNode)


#: Regions whose blocks run once, whenever the region does.
PLAIN_REGIONS = (ControlFlowRegion, NamedRegion, FunctionCallRegion)


class Uncountable(ValueError):
    """Traffic with no static count."""


def bind(value: sympy.Expr, values: Mapping[str, sympy.Expr]) -> sympy.Expr:
    """``value`` with its named symbols replaced at once; the parameters of :class:`Loop` are no named symbols."""
    named = {s: values[str(s)] for s in value.free_symbols if not isinstance(s, sympy.Dummy) and str(s) in values}
    return as_expr(value.xreplace(named))


@dataclass(frozen=True, slots=True, eq=False)
class Loop:
    """One loop around an access, its bounds in the program's symbols and the parameters of the loops outside it."""

    name: str
    begin: sympy.Expr
    end: sympy.Expr
    step: sympy.Expr
    param: sympy.Dummy


@dataclass(frozen=True, slots=True)
class Buffer:
    """The array of the program that a container is, and where in it a view starts."""

    array: str
    offset: sympy.Expr
    itemsize: int


@dataclass(frozen=True, slots=True)
class Frame:
    """Where code sits: the loops around it, what its symbols and containers are in the program that owns them, and
    the symbols whose value changes between iterations in no known way."""

    loops: tuple[Loop, ...] = ()
    values: Mapping[str, sympy.Expr] = field(default_factory=dict)
    changing: frozenset[str] = frozenset()
    buffers: Mapping[str, Buffer | None] = field(default_factory=dict)
    prefix: str = ""

    def resolve(self, value: SymbolicLike) -> sympy.Expr:
        expression = as_expr(value)
        changing = sorted(self.changing & {str(s) for s in expression.free_symbols})
        if changing:
            raise Uncountable(f"{expression} reads {changing}, which an interstate edge sets: replay the access")
        return bind(expression, self.values)

    def enter(self, name: str, begin: SymbolicLike, end: SymbolicLike, step: SymbolicLike) -> "Frame":
        """This frame inside the loop ``name``."""
        param = sympy.Dummy(name, integer=True)
        loop = Loop(name, self.resolve(begin), self.resolve(end), self.resolve(step), param)
        return replace(
            self,
            loops=(*self.loops, loop),
            values={**self.values, name: param},
            changing=self.changing - {name},
        )

    def repeated(self, region: ControlFlowRegion) -> "Frame":
        """This frame in ``region``, which may run again with other values of the symbols its interstate edges set."""
        assigned = {name for edge in region.all_interstate_edges() for name in edge.data.assignments}
        return replace(self, changing=self.changing | assigned)


def map_frame(entry: nodes.MapEntry, frame: Frame) -> Frame:
    if any(not connector.startswith("IN_") for connector in entry.in_connectors):
        raise Uncountable("its range is read from data")
    if any(size != 1 for size in entry.map.range.tile_sizes):
        raise Uncountable("its range has tiles")
    for param, bounds in zip(entry.map.params, entry.map.range, strict=True):
        frame = frame.enter(param, *bounds)
    return frame


def loop_frame(loop: LoopRegion, frame: Frame) -> Frame:
    """``frame`` inside ``loop``, which must count from a start to an end and never leave early."""
    begin, end = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_end(loop)
    step = loop_analysis.get_loop_stride(loop)
    if begin is None or end is None or step is None or loop.inverted:
        raise Uncountable(f"loop {loop.label!r} has no static trip count")
    if any(isinstance(block, (BreakBlock, ContinueBlock, ReturnBlock)) for block in loop.all_control_flow_blocks()):
        raise Uncountable(f"loop {loop.label!r} may leave an iteration early")
    return frame.enter(loop.loop_variable, begin, end, step).repeated(loop)


def over(value: sympy.Expr, param: sympy.Basic, points: Points) -> Points:
    """``value`` at each of the ``points`` of ``param``."""
    if value == param:
        return points
    if isinstance(value, sympy.Integer):
        return numpy.full_like(points, int(value))
    for head, combine in (
        (sympy.Add, numpy.add),
        (sympy.Mul, numpy.multiply),
        (sympy.Min, numpy.minimum),
        (sympy.Max, numpy.maximum),
    ):
        if isinstance(value, head):
            return numpy.asarray(combine.reduce([over(as_expr(part), param, points) for part in value.args]))
    raise Uncountable(f"a loop bound reads {value}")


def runs(loops: Sequence[Loop], symbols: Mapping[str, int]) -> tuple[list[int], list[int]]:
    """How often the body of each of ``loops`` (outermost first) runs in all, and the most trips it makes at once. An
    iteration that reaches no innermost body does not count. A loop's bounds may read one loop outside it."""
    params: dict[sympy.Basic, int] = {loop.param: k for k, loop in enumerate(loops)}
    trips: list[int] = []
    points: dict[int, Points] = {}  # the values of a loop that the bounds of others read
    varying: dict[int, tuple[int, Points]] = {}  # that loop, and the trips at each of its values
    for k, loop in enumerate(loops):
        begin, end, step = (bind(bound, numbers(symbols)) for bound in (loop.begin, loop.end, loop.step))
        free = begin.free_symbols | end.free_symbols | step.free_symbols
        if free - params.keys():
            raise Uncountable(f"loop {loop.name!r} has no value for {sorted(map(str, free - params.keys()))}")
        if not isinstance(step, sympy.Integer) or step == 0:
            raise Uncountable(f"loop {loop.name!r} has step {step}")
        outer = [params[s] for s in free]
        if not outer:
            if not isinstance(begin, sympy.Integer) or not isinstance(end, sympy.Integer):
                raise Uncountable(f"loop {loop.name!r} runs from {begin} to {end}")
            trips.append(max(0, (int(end) - int(begin)) // int(step) + 1))
            continue
        root = outer[0]
        if len(outer) > 1 or root in varying:
            raise Uncountable(f"the bounds of loop {loop.name!r} read more than one loop outside it")
        if root not in points:
            start, stride = (int(bind(b, numbers(symbols))) for b in (loops[root].begin, loops[root].step))
            points[root] = start + stride * numpy.arange(trips[root])
        length = over(sympy.expand(end - begin), loops[root].param, points[root])
        varying[k] = root, numpy.maximum(0, length // int(step) + 1)
        trips.append(int(varying[k][1].max(initial=0)))
    # how often each value of such a loop has reached the current depth
    weights = {root: numpy.ones_like(values) for root, values in points.items()}
    for root, counts in varying.values():
        weights[root] = weights[root] * (counts > 0)
    if 0 in trips or not all(weight.any() for weight in weights.values()):
        return [0] * len(loops), [0] * len(loops)
    bodies: list[int] = []
    reached: dict[int, int] = {}
    for k, count in enumerate(trips):
        root = varying[k][0] if k in varying else k
        if k in varying:
            weights[root] = weights[root] * varying[k][1]
        reached[root] = int(weights[root].sum()) if root in weights else count
        bodies.append(math.prod(reached.values()))
    return bodies, trips


def numbers(symbols: Mapping[str, int]) -> dict[str, sympy.Expr]:
    return {name: sympy.Integer(int(value)) for name, value in symbols.items()}


def strides(array: str, address: sympy.Expr, loops: Sequence[Loop]) -> tuple[list[sympy.Expr], sympy.Expr]:
    """The elements one step of each loop moves ``address`` by, and where it starts."""
    params = {loop.param for loop in loops}
    out: list[sympy.Expr] = []
    for loop in reversed(loops):
        address = sympy.expand(address)
        slope = as_expr(address.coeff(loop.param) or 0)
        rest = sympy.expand(address - slope * loop.param)
        if loop.param in rest.free_symbols or params & slope.free_symbols:
            raise Uncountable(
                f"{array!r} is indexed by {address}, not affine in {loop.name!r} (a // or %, a product of parameters "
                f"or an index read from data): replay its accesses with replayed_blocks and pass them as replayed counts"
            )
        out.append(slope * loop.step)
        address = rest + slope * loop.begin
    return out[::-1], sympy.expand(address)


def trails(distance: int, steps: Sequence[tuple[int, int]], block: int) -> bool:
    """Whether an address ``distance`` elements ahead is in the block that a constant number of steps of the loops
    (``(stride, trips)``, the largest stride first) reaches."""
    if 0 <= distance < block:
        return True
    if not steps:
        return False
    (stride, trips), *inner = steps
    return any(
        trails(distance - count * stride, inner, block)
        for count in {0, distance // stride, distance // stride + 1}
        if abs(count) < trips
    )


@dataclass(frozen=True, slots=True)
class Access:
    """One memlet between memory and code (or memory): ``address`` moves with ``loops``, the last ``swept`` of which are
    the dimensions the memlet covers. ``address`` is None for a replayed access."""

    array: str
    itemsize: int
    address: sympy.Expr | None
    loops: tuple[Loop, ...]
    swept: int
    owner: int  # what runs the swept dimensions: a node or a copy edge
    written: bool


@dataclass(frozen=True, slots=True)
class Pattern:
    """How a group of accesses moves together: the strides in elements, and the runs and trips of each loop."""

    loops: tuple[Loop, ...]
    owner: int | None
    itemsize: int
    moves: tuple[int, ...]
    bodies: tuple[int, ...]
    trips: tuple[int, ...]

    def blocks(self, starts: Sequence[tuple[sympy.Expr, bool]], block_bytes: int) -> tuple[float, float]:
        """The blocks that accesses from ``starts`` (and whether each writes) touch, and those written among them."""
        if self.bodies and self.bodies[-1] == 0:
            return 0.0, 0.0
        elements, span = max(1, block_bytes // self.itemsize), max(1, -(-self.itemsize // block_bytes))
        touched, before = 1.0, 1
        for depth, (move, body) in enumerate(zip(self.moves, self.bodies, strict=True)):
            inner = zip(self.moves[depth + 1 :], self.trips[depth + 1 :], strict=True)
            jump = move - sum((trips - 1) * stride for stride, trips in inner)
            touched += (body - before) * min(1.0, max(abs(move), abs(jump)) / elements)
            before = body
        steps = sorted(((abs(m), t) for m, t in zip(self.moves, self.trips, strict=True) if m), reverse=True)
        streams: list[tuple[sympy.Expr, int, bool]] = []  # its symbolic start, the constant after it, written
        for constant, start, written in sorted(
            ((int(c), rest, w) for (c, rest), w in ((s.as_coeff_Add(), w) for s, w in starts)), key=lambda s: s[0]
        ):
            for k, (base, first, dirty) in enumerate(streams):
                if start == base and trails(constant - first, steps, elements):
                    streams[k] = (base, first, dirty or written)
                    break
            else:
                streams.append((start, constant, written))
        return touched * span * len(streams), touched * span * sum(dirty for _, _, dirty in streams)


@dataclass(slots=True)
class Traffic:
    """The accesses of a piece of a program, counted in ``line_bytes`` requests and ``sector_bytes`` transfers.
    ``replayed`` holds the ``(messages, sectors)`` per iteration of arrays with no static count."""

    line_bytes: int
    sector_bytes: int
    replayed: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    accesses: list[Access] = field(default_factory=list)
    nests: list[tuple[Loop, ...]] = field(default_factory=list)  # the loops around each innermost map
    libraries: list[tuple[SDFGState, nodes.LibraryNode, Frame]] = field(default_factory=list)
    refused: list[str] = field(default_factory=list)

    @property
    def arrays(self) -> list[str]:
        return list(dict.fromkeys(access.array for access in self.accesses))

    def iterations(self, symbols: Mapping[str, int]) -> int:
        return sum(runs(loops, symbols)[0][-1] for loops in self.nests)

    def messages(self, symbols: Mapping[str, int], name: str | None = None) -> float:
        return sum(self.count(symbols, array)[0] for array in self.arrays if name in (None, array))

    def bytes_moved(self, symbols: Mapping[str, int], name: str | None = None) -> float:
        return sum(self.count(symbols, array)[1] for array in self.arrays if name in (None, array))

    def count(self, symbols: Mapping[str, int], array: str) -> tuple[float, float]:
        """The requests and the bytes of ``array``; a written block moves twice, fetched and written back."""
        accesses = [access for access in self.accesses if access.array == array]
        if array in self.replayed:
            iterations = max((runs(a.loops, symbols)[0] or [1])[-1] for a in accesses)
            messages, sectors = (float(count) * iterations for count in self.replayed[array])
            return messages, sectors * self.sector_bytes * (2 if any(a.written for a in accesses) else 1)
        patterns: dict[Pattern, list[tuple[sympy.Expr, bool]]] = {}
        for access in accesses:
            assert access.address is not None, "only a replayed array has accesses without an address"
            moves, start = strides(array, bind(access.address, numbers(symbols)), access.loops)
            moves = [bind(move, numbers(symbols)) for move in moves]
            unknown = sorted({str(s) for move in moves for s in move.free_symbols})
            if unknown:
                raise Uncountable(f"{array!r} has no value for {unknown} in its strides")
            bodies, trips = runs(access.loops, symbols)
            pattern = Pattern(
                access.loops[: len(access.loops) - access.swept],
                access.owner if access.swept else None,
                access.itemsize,
                tuple(int(move) for move in moves),
                tuple(bodies),
                tuple(trips),
            )
            patterns.setdefault(pattern, []).append((bind(start, numbers(symbols)), access.written))
        messages = moved = 0.0
        for pattern, starts in patterns.items():
            messages += pattern.blocks(starts, self.line_bytes)[0]
            moved += sum(pattern.blocks(starts, self.sector_bytes)) * self.sector_bytes
        return messages, moved

    def extend(self, other: "Traffic") -> None:
        self.accesses += other.accesses
        self.nests += other.nests
        self.libraries += other.libraries
        self.refused += other.refused

    @contextlib.contextmanager
    def refusing(self, label: str) -> Iterator[None]:
        """Record what the block cannot count under ``label``, and go on."""
        try:
            yield
        except (Uncountable, LayoutError) as reason:
            self.refused.append(f"{label}: {reason}")

    def access(
        self,
        buffer: Buffer | None,
        subset: subsets.Subset | None,
        desc: data.Data,
        frame: Frame,
        owner: object,
        written: bool,
    ) -> None:
        """Add the access of ``subset`` of ``desc``, which lies in ``buffer`` (None: no memory traffic)."""
        if buffer is None:
            return
        if buffer.array in self.replayed:
            self.accesses.append(Access(buffer.array, buffer.itemsize, None, frame.loops, 0, id(owner), written))
            return
        index, outside = [], len(frame.loops)
        for dimension, (begin, end, step) in enumerate(as_range(subset).ranges):
            if symbolic.simplify(as_expr(end) - as_expr(begin)) == 0:
                index.append(frame.resolve(begin))
            else:
                frame = frame.enter(f"{buffer.array}[{dimension}]", begin, end, step)
                index.append(frame.loops[-1].param)
        address = buffer.offset + offset(index, desc, frame)
        swept = len(frame.loops) - outside
        self.accesses.append(Access(buffer.array, buffer.itemsize, address, frame.loops, swept, id(owner), written))

    def state(self, state: SDFGState, frame: Frame) -> None:
        """Add everything ``state`` does under ``frame``."""
        self.scope(state, None, frame, state.scope_children())

    def nest(
        self,
        state: SDFGState,
        entry: nodes.MapEntry,
        frame: Frame,
        children: Mapping[nodes.Node | SDFGState | None, list[nodes.Node]],
    ) -> None:
        """Add everything the map of ``entry`` does under ``frame``."""
        inner, maps = map_frame(entry, frame), len(self.nests)
        self.scope(state, entry, inner, children)
        if len(self.nests) == maps:
            self.nests.append(inner.loops)

    def scope(
        self,
        state: SDFGState,
        entry: nodes.EntryNode | None,
        frame: Frame,
        children: Mapping[nodes.Node | SDFGState | None, list[nodes.Node]],
    ) -> None:
        for node in children[entry]:
            with self.refusing(f"{state.label}/{node}"):
                if isinstance(node, nodes.MapEntry):
                    self.nest(state, node, frame, children)
                elif isinstance(node, nodes.EntryNode):
                    raise Uncountable(f"a {type(node).__name__} has no static trip count")
                elif isinstance(node, nodes.NestedSDFG):
                    for label, inside in region_traffic(node.sdfg, nested_frame(state, node, frame), self):
                        self.extend(inside)
                elif isinstance(node, nodes.LibraryNode) and not isinstance(node, COPIES):
                    self.libraries.append((state, node, frame))
        plain = [n for n in children[entry] if not isinstance(n, (nodes.EntryNode, nodes.ExitNode))]
        for node in [*([] if entry is None else [entry]), *plain]:
            for edge in state.out_edges(node):
                with self.refusing(f"{state.label}/{edge.src} -> {edge.dst}"):
                    self.edge(state, edge, frame)

    def edge(self, state: SDFGState, edge: MultiConnectorEdge[dace.Memlet], frame: Frame) -> None:
        """Add what ``edge``, the innermost of its memlet path, reads and writes. A nested SDFG and a library node
        answer for their own accesses."""
        memlet = edge.data
        if memlet.is_empty() or isinstance(edge.dst, nodes.EntryNode) or binds_view(state, edge):
            return
        for end in (edge.src, edge.dst):
            if isinstance(end, nodes.NestedSDFG) or (
                isinstance(end, nodes.LibraryNode) and not isinstance(end, COPIES)
            ):
                return
        path = state.memlet_path(edge)
        source, sink = path[0].src, path[-1].dst
        copies = isinstance(source, nodes.AccessNode) and isinstance(sink, nodes.AccessNode)
        owner = edge if copies else source if isinstance(source, nodes.CodeNode) else sink
        for node, written in ((source, False), (sink, True)):
            if not isinstance(node, nodes.AccessNode):
                continue
            buffer = located(state, node, frame)
            if buffer is not None and buffer.array not in self.replayed and data_dependent(memlet):
                raise Uncountable(
                    f"{buffer.array!r} is accessed through a data-dependent memlet: pass its replayed counts"
                )
            subset = memlet.subset
            if copies:
                subset = memlet.get_dst_subset(edge, state) if written else memlet.get_src_subset(edge, state)
            desc = node.desc(state.sdfg)
            self.access(buffer, whole(desc, memlet) if subset is None else subset, desc, frame, owner, written)


def offset(index: Sequence[SymbolicLike], desc: data.Data, frame: Frame) -> sympy.Expr:
    """The elements between the start of ``desc`` and its element ``index``, which is in the program's symbols."""
    steps = desc.strides if isinstance(desc, data.Array) else [1] * len(index)
    return sympy.Add(*[as_expr(i) * frame.resolve(step) for i, step in zip(index, steps, strict=True)])


def data_dependent(memlet: dace.Memlet) -> bool:
    """Whether ``memlet`` moves an unknown part of its subset. One element is counted as if it always moved."""
    elements = as_range(memlet.subset).num_elements()
    unknown = memlet.dynamic or symbolic.simplify(as_expr(memlet.volume) - as_expr(elements)) != 0
    return bool(elements != 1 and unknown)


def whole(desc: data.Data, memlet: dace.Memlet) -> subsets.Range:
    """The part of ``desc`` that the end of a copy its memlet does not name covers: it starts at 0."""
    size = as_range(memlet.subset).size()
    if len(size) == len(desc.shape):
        return subsets.Range([(0, extent - 1, 1) for extent in size])
    full = subsets.Range.from_array(desc)
    if symbolic.simplify(as_expr(full.num_elements()) - as_expr(as_range(memlet.subset).num_elements())) != 0:
        raise Uncountable(f"the copy {memlet} does not say which part of its other end it covers")
    return full


def binds_view(state: SDFGState, edge: MultiConnectorEdge[dace.Memlet]) -> bool:
    return any(
        isinstance(node, nodes.AccessNode) and is_view(state.sdfg, node) and get_view_edge(state, node) is edge
        for node in (edge.src, edge.dst)
    )


def located(state: SDFGState, node: nodes.Node, frame: Frame) -> Buffer | None:
    """The memory ``node`` names, None for a register and for a value between two code nodes."""
    if not isinstance(node, nodes.AccessNode):
        return None
    desc = node.desc(state.sdfg)
    if not is_view(state.sdfg, node):
        return container(node.data, desc, frame)
    edge = get_view_edge(state, node)
    if edge is None:
        raise Uncountable(f"the view {node.data!r} views nothing")
    path = state.memlet_path(edge)
    viewed = path[0].src if edge.dst is node else path[-1].dst
    buffer = located(state, viewed, frame)
    if buffer is None or not isinstance(viewed, nodes.AccessNode):
        return None
    if buffer.itemsize != desc.dtype.bytes:
        raise Uncountable(f"the view {node.data!r} reads {buffer.array!r} as elements of another size")
    memlet, viewed_desc = edge.data, viewed.desc(state.sdfg)
    subset = memlet.subset if memlet.data == viewed.data else memlet.other_subset or whole(viewed_desc, memlet)
    start = [frame.resolve(begin) for begin, _, _ in as_range(subset).ranges]
    return replace(buffer, offset=buffer.offset + offset(start, viewed_desc, frame))


def container(name: str, desc: data.Data, frame: Frame) -> Buffer | None:
    if name in frame.buffers:
        return frame.buffers[name]
    if (isinstance(desc, data.Scalar) and desc.transient) or desc.storage in LOCAL_STORAGE:
        return None
    if not isinstance(desc, (data.Scalar, data.Array)) or isinstance(desc, (data.View, data.Reference)):
        raise Uncountable(f"{name!r} is a {type(desc).__name__}")
    return Buffer(frame.prefix + name, sympy.Integer(0), desc.dtype.bytes)


def nested_frame(state: SDFGState, node: nodes.NestedSDFG, frame: Frame) -> Frame:
    """``frame`` inside ``node``: its symbols and connectors stand for the caller's. A connector is the caller's whole
    container, whatever part its memlet names (dace checks that the descriptors are the same)."""
    buffers: dict[str, Buffer | None] = {}
    for edge in state.all_edges(node):
        name = edge.dst_conn if edge.dst is node else edge.src_conn
        if name is None or name in buffers:
            continue
        path = state.memlet_path(edge)
        buffers[name] = located(state, path[0].src if edge.dst is node else path[-1].dst, frame)
    values, changing = {}, set()
    for name, value in node.symbol_mapping.items():
        try:
            values[str(name)] = frame.resolve(value)
        except Uncountable:
            changing.add(str(name))
    inner = Frame(frame.loops, values, frozenset(changing), buffers, f"{frame.prefix}{node.label}.")
    return inner.repeated(node.sdfg)


def touches_memory(block: ConditionalBlock, frame: Frame, like: Traffic) -> bool:
    """Whether a condition or a branch of ``block`` moves data beyond registers."""
    branches = [traffic for _, body in block.branches for _, traffic in region_traffic(body, frame, like)]
    return bool(block.get_meta_read_memlets()) or any(t.accesses or t.libraries or t.refused for t in branches)


def region_traffic(region: ControlFlowRegion, frame: Frame, like: Traffic) -> Iterator[tuple[str, Traffic]]:
    """The traffic of each block of ``region`` with its label, a loop's blocks in place of the loop, counted as
    ``like``."""

    def fresh() -> Traffic:
        return Traffic(like.line_bytes, like.sector_bytes, like.replayed)

    branches = [edge.src.label for edge in region.edges() if not edge.data.is_unconditional()]
    if branches:
        refused = fresh()
        refused.refused.append(f"{region.label}: which way {branches} go is not known")
        yield region.label, refused
        return
    for block in region.nodes():
        traffic = fresh()
        with traffic.refusing(block.label):
            if isinstance(block, SDFGState):
                traffic.state(block, frame)
            elif isinstance(block, LoopRegion):
                yield from region_traffic(block, loop_frame(block, frame), like)
            elif isinstance(block, ControlFlowRegion) and type(block) in PLAIN_REGIONS:
                yield from region_traffic(block, frame, like)
            elif not isinstance(block, ConditionalBlock) or touches_memory(block, frame, like):
                raise Uncountable(f"a {type(block).__name__} may not run")
        for edge in region.out_edges(block):
            with traffic.refusing(f"{block.label} -> {edge.dst.label}"):
                for memlet in edge.data.get_read_memlets(region.sdfg.arrays):
                    name = data_name(memlet)
                    desc = region.sdfg.arrays[name]
                    traffic.access(container(name, desc, frame), memlet.subset, desc, frame, edge, False)
        if isinstance(block, SDFGState) or traffic.accesses or traffic.refused:
            yield block.label, traffic
