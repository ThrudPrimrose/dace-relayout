# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""MPI library nodes on laid-out buffers: the transfer moves a packed copy in the logical order, so the
wire order is the original program's. Run under ``mpirun -n 2 pytest tests/test_sdfg_pack_mpi_buffers.py``;
the structure check runs anywhere."""

from collections.abc import Sequence

import numpy as np
import pytest

import dace
from tests.conftest import LAYOUT_CASES, mpi_or_skip, variant
from dace import nodes
from dace.sdfg.utils import distributed_compile
from dace.libraries.comm.nodes.bcast import Bcast
from dace.libraries.comm.nodes.node import CommNode
from relayout.passes.sdfg.pack_mpi_buffers import MpiBuffer, pack_mpi_buffers
from relayout.passes.sdfg.relayout_array import relayout_array
from relayout.passes.sdfg.zip_arrays import zip_arrays
from relayout.passes.sdfg.zip_complex import zip_complex
from relayout.passes.sdfg.apply_requests import apply_requests
from relayout.passes.sdfg.common import LayoutError
from relayout.requests import parse_requests
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from relayout.layout import IndexMap
from relayout.ops import ArraySpec, Block, Operation, Pad, Permute, Shuffle, run

P, N = (dace.symbol(s) for s in ("P", "N"))


@dace.program
def exchange(A: dace.float64[P, N], B: dace.float64[P, N]) -> None:
    dace.comm.Alltoall(A, B)


def laid_out_exchange() -> dace.SDFG:
    sdfg = exchange.to_sdfg(simplify=True)
    transposed = run([Permute("A", ("i1", "i0"))], [ArraySpec("A", 2)], (), "ops").layout("A", ["P", "N"])
    padded = run([Pad("A", "i1", "2"), Permute("A", ("i1", "i0"))], [ArraySpec("A", 2)], (), "ops").layout(
        "A", ["P", "N"]
    )
    relayout_array(sdfg, "A", transposed)
    relayout_array(sdfg, "B", padded)
    return sdfg


def test_a_transfer_of_a_laid_out_array_goes_through_a_packed_buffer() -> None:
    sdfg = laid_out_exchange()
    sdfg.validate()
    state = next(s for s in sdfg.states() if any(isinstance(n, nodes.LibraryNode) for n in s.nodes()))
    transfer = next(n for n in state.nodes() if isinstance(n, nodes.LibraryNode))
    buffers = {e.data.data for e in state.all_edges(transfer)}
    assert all(name is not None and name.startswith("packed_laid_") for name in buffers), buffers
    maps = sorted(n.label for n in state.nodes() if isinstance(n, nodes.MapEntry))
    assert maps == ["pack_packed_laid_A_map", "unpack_packed_laid_B_map"]


def check_exchange(sdfg: dace.SDFG, n: int) -> None:
    """``sdfg`` (the exchange, laid out) run on every rank moves row r of each rank's A to rank r."""
    comm = mpi_or_skip().COMM_WORLD
    size, rank = comm.Get_size(), comm.Get_rank()
    if size < 2:
        pytest.skip("needs mpirun -n >= 2")
    function = distributed_compile(sdfg, comm)
    a = np.arange(size * n, dtype=np.float64).reshape(size, n) + 100 * rank
    b = np.zeros((size, n))
    function(A=a, B=b, P=size, N=n)
    expected = np.stack([np.arange(rank * n, (rank + 1) * n) + 100.0 * source for source in range(size)])
    np.testing.assert_array_equal(b, expected)


def laid(ops: Sequence[Operation]) -> IndexMap:
    return run(ops, [ArraySpec("A", 2)], (), "ops").layout("A", ["P", "N"])


def movers(sdfg: dace.SDFG) -> tuple[list[str], int, set[str | None]]:
    """The pack / unpack maps, the copy nodes, and the arrays the Alltoall's edges name."""
    state = next(s for s in sdfg.states() if any(isinstance(n, nodes.LibraryNode) for n in s.nodes()))
    transfer = next(n for n in state.nodes() if isinstance(n, nodes.LibraryNode) and not isinstance(n, CopyLibraryNode))
    maps = sorted(n.label for n in state.nodes() if isinstance(n, nodes.MapEntry))
    copies = sum(isinstance(n, CopyLibraryNode) for n in state.nodes())
    return maps, copies, {e.data.data for e in state.all_edges(transfer)}


def test_one_layout_on_both_buffers_with_rows_outermost_moves_without_a_pack() -> None:
    """A shuffle inside each row on the send and the receive buffer: the wire carries the laid-out rows."""
    sdfg = exchange.to_sdfg(simplify=True)
    swizzle = laid([Block("A", "i1", "2", ("o", "f")), Shuffle("A", ("f",), ("1 - f",), ("1 - f",))])
    pending: list[MpiBuffer] = []
    relayout_array(sdfg, "A", swizzle, pending)
    relayout_array(sdfg, "B", swizzle, pending)
    pack_mpi_buffers(pending)
    sdfg.validate()
    assert movers(sdfg) == ([], 0, {"laid_A", "laid_B"})


def test_a_strided_box_in_logical_order_packs_through_a_copy_node() -> None:
    """A padded receive buffer (rows in order, with dead cells) packs by a copy node, a transposed one by a map."""
    sdfg = exchange.to_sdfg(simplify=True)
    relayout_array(sdfg, "B", laid([Pad("A", "i1", "2")]))
    sdfg.validate()
    maps, copies, _ = movers(sdfg)
    assert (maps, copies) == ([], 1)
    assert movers(laid_out_exchange())[1] == 0


@pytest.mark.mpi
def test_the_exchange_moves_the_logical_rows() -> None:
    check_exchange(laid_out_exchange(), 3)


@pytest.mark.mpi
@pytest.mark.parametrize("both", [True, False], ids=["both_buffers", "send_only"])
@pytest.mark.parametrize("case", LAYOUT_CASES)
def test_every_layout_case_moves_the_logical_rows(case: str, both: bool) -> None:
    """The Alltoall's buffers in one layout case (both, so the pack may be left out, or the send buffer
    alone, so it is packed) move the logical rows."""
    sdfg = exchange.to_sdfg(simplify=True)
    variant(sdfg, f"case_{case}_{both}")
    layout = laid(LAYOUT_CASES[case])
    pending: list[MpiBuffer] = []
    relayout_array(sdfg, "A", layout, pending)
    if both:
        relayout_array(sdfg, "B", layout, pending)
    pack_mpi_buffers(pending)
    check_exchange(sdfg, 6)


@dace.program
def broadcast(X: dace.float64[P, N], Y: dace.float64[P, N], Z: dace.float64[P, N]) -> None:
    dace.comm.Bcast(X, root=1)
    Z[:] = X + Y


@pytest.mark.mpi
@pytest.mark.parametrize("zipped", [False, True], ids=["permuted", "zipped"])
def test_a_broadcast_of_a_packed_buffer_arrives(zipped: bool) -> None:
    """Reproducer (never remove): a Bcast works in place, but a packed laid-out buffer got one transient to send
    from and another to receive into, so no rank but the root saw the data."""
    comm = mpi_or_skip().COMM_WORLD
    size, rank = comm.Get_size(), comm.Get_rank()
    if size < 2:
        pytest.skip("needs mpirun -n >= 2")
    sdfg = broadcast.to_sdfg(simplify=True)
    variant(sdfg, f"zipped_{zipped}")
    if zipped:
        zip_arrays(sdfg, ["X", "Y"], "XY")
    else:
        relayout_array(sdfg, "X", laid([Permute("A", ("i1", "i0"))]))
    function = distributed_compile(sdfg, comm)
    x = np.arange(size * 3, dtype=np.float64).reshape(size, 3) + 100 * rank
    y = np.ones((size, 3))
    z = np.zeros((size, 3))
    function(X=x, Y=y, Z=z, P=size, N=3)
    root = np.arange(size * 3, dtype=np.float64).reshape(size, 3) + 100
    np.testing.assert_array_equal(x, root)
    np.testing.assert_array_equal(z, root + 1)


@dace.program
def broadcast_parts(X: dace.complex128[P, N]) -> None:
    dace.comm.Bcast(X, root=1)


@dace.program
def pairwise(X: dace.complex128[P, N], Y: dace.complex128[P, N], peer: dace.int32) -> None:
    dace.comm.Send(X[:, 2], peer, 0)
    dace.comm.Recv(Y[:, 0], peer, 0)


@dace.program
def nonblocking(X: dace.complex128[P, N], peer: dace.int32) -> None:
    request = np.empty([1], dtype=np.int32)
    dace.comm.Isend(X[0, :], peer, 0, request[0])
    dace.comm.Waitall(request)


def split_parts(sdfg: dace.SDFG) -> None:
    apply_requests(sdfg, parse_requests({"operations": [{"action": "unzip_complex"}]}))


@pytest.mark.parametrize("program", [broadcast_parts, pairwise])
def test_a_blocking_exchange_splits_into_one_per_part(program: object) -> None:
    """Reproducer (never remove): the split refused every exchange with a root or a peer, as if it moved them."""
    sdfg = program.to_sdfg(simplify=True)  # type: ignore[attr-defined]
    split_parts(sdfg)
    sdfg.validate()
    moved = {
        e.data.data
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, CommNode)
        for e in state.all_edges(node)
        if str(e.dst_conn if e.dst is node else e.src_conn).endswith("buffer")
    }
    assert moved <= {"X_re", "X_im", "Y_re", "Y_im"}, moved


def chained_broadcasts() -> dace.SDFG:
    sdfg = dace.SDFG("chained_broadcasts")
    sdfg.add_array("X", [4], dace.complex128)
    sdfg.add_scalar("root", dace.int32)
    state = sdfg.add_state()
    source = state.add_read("X")
    for name in ("first", "second"):
        node = Bcast(name)
        state.add_node(node)
        state.add_edge(source, None, node, "_inbuffer", dace.Memlet("X[0:4]"))
        state.add_edge(state.add_read("root"), None, node, "_root", dace.Memlet("root[0]"))
        source = state.add_access("X")
        state.add_edge(node, "_outbuffer", source, None, dace.Memlet("X[0:4]"))
    return sdfg


@pytest.mark.parametrize("whole", ["X", "joined"])
def test_split_exchanges_zip_back_into_one_with_one_root(whole: str) -> None:
    """Reproducer (never remove): zip passed over an exchange with a root, whose two halves stayed apart, and named
    the value a split converts '' when it zips to a new name."""
    sdfg = chained_broadcasts()
    split_parts(sdfg)
    assert sum(isinstance(node, CommNode) for node, _ in sdfg.all_nodes_recursive()) == 4
    zip_complex(sdfg, {whole: ("X_re", "X_im")})
    sdfg.validate()
    held = [(node, state) for state in sdfg.states() for node in state.nodes() if isinstance(node, CommNode)]
    assert sorted(node.label for node, _ in held) == ["first", "second"]
    for node, state in held:
        assert sorted(str(e.dst_conn) for e in state.in_edges(node)) == ["_inbuffer", "_root"]
        assert {e.data.data for e in state.all_edges(node)} == {whole, "root"}


def test_zipped_exchanges_keep_the_order_of_their_halves() -> None:
    """Reproducer (never remove): the order between two exchanges went with the imaginary half that carried it."""
    sdfg = dace.SDFG("ordered_broadcasts")
    state = sdfg.add_state()
    last = None
    for array in ("A", "B"):
        for part in ("re", "im"):
            name = f"{array}_{part}"
            sdfg.add_transient(name, [4], dace.float64)
            node = Bcast(array)
            state.add_node(node)
            state.add_edge(state.add_read(name), None, node, "_inbuffer", dace.Memlet(f"{name}[0:4]"))
            state.add_edge(node, "_outbuffer", state.add_write(name), None, dace.Memlet(f"{name}[0:4]"))
            if last is not None:
                state.add_nedge(last, node, dace.Memlet())
            last = node
    zip_complex(sdfg, {"A": ("A_re", "A_im"), "B": ("B_re", "B_im")})
    ordered = [(e.src.label, e.dst.label) for e in state.edges() if e.data.is_empty()]
    assert ordered == [("A", "B")]


def test_a_nonblocking_exchange_of_a_split_array_is_refused() -> None:
    with pytest.raises(LayoutError, match="writes one request"):
        split_parts(nonblocking.to_sdfg(simplify=True))


@pytest.mark.mpi
def test_split_parts_reach_the_partner_that_sent_them() -> None:
    comm = mpi_or_skip().COMM_WORLD
    size, rank = comm.Get_size(), comm.Get_rank()
    if size != 2:
        pytest.skip("needs mpirun -n 2")
    sdfg = pairwise.to_sdfg(simplify=True)
    variant(sdfg, "split")
    split_parts(sdfg)
    function = distributed_compile(sdfg, comm)
    x = (np.arange(6) + 1j * np.arange(6, 12)).reshape(2, 3) * (rank + 1)
    y = np.zeros((2, 3), complex)
    function(X=x, Y=y, peer=1 - rank, P=2, N=3)
    np.testing.assert_array_equal(y[:, 0], x[:, 2] / (rank + 1) * (2 - rank))


if __name__ == "__main__":
    test_a_transfer_of_a_laid_out_array_goes_through_a_packed_buffer()
    test_one_layout_on_both_buffers_with_rows_outermost_moves_without_a_pack()
    test_a_strided_box_in_logical_order_packs_through_a_copy_node()
    try:
        test_the_exchange_moves_the_logical_rows()
        for name in LAYOUT_CASES:
            test_every_layout_case_moves_the_logical_rows(name, True)
            test_every_layout_case_moves_the_logical_rows(name, False)
    except pytest.skip.Exception as skipped:
        print(f"skipped: {skipped}")
