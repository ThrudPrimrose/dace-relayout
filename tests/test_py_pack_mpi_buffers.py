# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""mpi4py calls on laid-out buffers: the transfer moves a packed copy in the logical order, so the wire order is
the original function's; the counterpart of tests/test_sdfg_pack_mpi_buffers.py. A one-rank stand-in for the
communicator (raw byte copies of C-contiguous buffers, as mpi4py moves them; an ``Irecv`` lands at its ``Wait``)
checks every layout case anywhere; run ``mpirun -n 2 pytest -m mpi tests/test_py_pack_mpi_buffers.py`` for the
real exchange."""

import ast
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from relayout.layout import IndexMap
from relayout.ops import ArraySpec, Block, Operation, Pad, Permute, Shuffle, run
from relayout.passes.py.apply_requests import apply_requests
from relayout.passes.py.common import Array, LayoutError
from relayout.passes.py.pack_mpi_buffers import MpiBuffer, pack_mpi_buffers
from relayout.passes.py.common import kernel
from relayout.passes.py.relayout_array import relayout_array
from relayout.requests import parse_requests
from tests.conftest import LAYOUT_CASES, mpi_or_skip, rewritten


def laid(ops: Sequence[Operation]) -> IndexMap:
    return run(ops, [ArraySpec("A", 2)], (), "ops").layout("A", ["P", "N"])


class Request:
    def __init__(self, comm: "OneRank", buffer: np.ndarray) -> None:
        self.comm, self.buffer = comm, buffer

    def Wait(self) -> None:  # noqa: N802  # mpi4py's name
        self.comm.land(self.buffer)


class OneRank:
    """A communicator of one rank: every transfer copies the raw cells of C-contiguous buffers, as mpi4py does."""

    def __init__(self) -> None:
        self.mailbox: list[np.ndarray] = []

    @staticmethod
    def check(*buffers: np.ndarray) -> None:
        assert all(b.flags.c_contiguous for b in buffers), "mpi4py takes contiguous buffers only"

    def land(self, buffer: np.ndarray) -> None:
        self.check(buffer)
        buffer.reshape(-1)[...] = self.mailbox.pop(0)

    def Get_size(self) -> int:  # noqa: N802
        return 1

    def Get_rank(self) -> int:  # noqa: N802
        return 0

    def Alltoall(self, sendbuf: np.ndarray, recvbuf: np.ndarray) -> None:  # noqa: N802
        self.check(sendbuf, recvbuf)
        recvbuf.reshape(-1)[...] = sendbuf.reshape(-1)

    def Send(self, buf: np.ndarray, dest: int) -> None:  # noqa: N802
        self.check(buf)
        self.mailbox.append(buf.reshape(-1).copy())

    def Irecv(self, buf: np.ndarray, source: int) -> Request:  # noqa: N802
        return Request(self, buf)

    def Recv(self, buf: np.ndarray, source: int) -> None:  # noqa: N802
        self.land(buf)


def exchange(comm: Any, A: np.ndarray, B: np.ndarray, P: int, N: int) -> None:  # noqa: N803
    comm.Alltoall(A, B)


def posted(comm: Any, A: np.ndarray, B: np.ndarray, P: int, N: int) -> None:  # noqa: N803
    request = comm.Irecv(B[1, :], source=0)
    comm.Send(A[0, :], dest=0)
    request.Wait()


def unwaited(comm: Any, A: np.ndarray, B: np.ndarray, P: int, N: int) -> Any:  # the open request
    request = comm.Irecv(B[1, :], source=0)
    return request


TRANSPOSED = [Permute("A", ("i1", "i0"))]
PADDED = [Pad("A", "i1", "2"), Permute("A", ("i1", "i0"))]
SWIZZLED = [Block("A", "i1", "2", ("o", "f")), Shuffle("A", ("f",), ("1 - f",), ("1 - f",))]


def laid_out(
    function: Any, a_ops: Sequence[Operation], b_ops: Sequence[Operation] | None, together: bool = True
) -> Any:
    """``function`` with A (and B) laid out, the MPI buffers packed once both are (``together``) or each at once."""

    def transform(tree: ast.Module) -> None:
        pending: list[MpiBuffer] | None = [] if together else None
        relayout_array(tree, "A", laid(a_ops), pending=pending)
        if b_ops is not None:
            relayout_array(tree, "B", laid(b_ops), pending=pending)
        if pending is not None:
            pack_mpi_buffers(kernel(tree), pending)

    return rewritten(function, transform)


def run_exchange(function: Any, comm: Any, size: int, rank: int, n: int) -> None:
    """Row r of each rank's A lands on rank r."""
    a = np.arange(size * n, dtype=np.float64).reshape(size, n) + 100 * rank
    b = np.zeros((size, n))
    function(comm, a, b, P=size, N=n)
    expected = np.stack([np.arange(rank * n, (rank + 1) * n) + 100.0 * source for source in range(size)])
    np.testing.assert_array_equal(b, expected)


def test_a_transfer_of_a_laid_out_array_goes_through_a_packed_buffer() -> None:
    function = laid_out(exchange, TRANSPOSED, PADDED)
    assert "comm.Alltoall(relayout_packed_0, relayout_packed_1)" in function.source
    assert "relayout_packed_0 = np.ascontiguousarray(laid_A.transpose(1, 0)[0:P, 0:N])" in function.source
    assert "laid_B[:N, :].transpose(1, 0)[0:P, 0:N][...] = relayout_packed_1" in function.source
    assert "laid_A.transpose(1, 0)[0:P, 0:N][...]" not in function.source  # a send buffer is not unpacked
    assert "A[__r0, __r1] = laid_A" not in function.source  # nor converted out: the send writes nothing
    run_exchange(function.function, OneRank(), 1, 0, 3)


def test_one_layout_on_both_buffers_with_rows_outermost_moves_without_a_pack() -> None:
    """A shuffle inside each row on the send and the receive buffer: the wire carries the laid-out rows."""
    function = laid_out(exchange, SWIZZLED, SWIZZLED)
    assert "comm.Alltoall(laid_A, laid_B)" in function.source and "relayout_packed" not in function.source
    run_exchange(function.function, OneRank(), 1, 0, 4)
    packed_one_by_one = laid_out(exchange, SWIZZLED, SWIZZLED, together=False)
    assert "relayout_packed" in packed_one_by_one.source  # each array alone cannot see its partner's layout


def test_a_cut_layout_packs_through_loops_and_an_irecv_unpacks_after_its_wait() -> None:
    function = laid_out(posted, SWIZZLED, LAYOUT_CASES["block_ragged"])
    waited = function.source.index("request.Wait()")
    assert function.source.index("laid_B[1, ", waited) > waited  # the unpack comes after the wait
    a = np.random.default_rng(0).random((3, 6))
    b = np.zeros((3, 6))
    function.function(OneRank(), a, b, P=3, N=6)
    np.testing.assert_array_equal(b[1], a[0])
    with pytest.raises(LayoutError, match="no Wait for the request"):
        laid_out(unwaited, TRANSPOSED, TRANSPOSED)


def received_by_keyword(comm: Any, A: np.ndarray, B: np.ndarray, P: int, N: int) -> None:  # noqa: N803
    comm.Send(A, dest=0)
    comm.Recv(buf=B, source=0)


@pytest.mark.parametrize("case", ["permute", "block_ragged"])
def test_a_buffer_named_buf_receives_in_a_recv(case: str) -> None:
    """``buf`` is the first argument by name: received by ``Recv``, so it is unpacked after the call and converted
    out to the caller."""
    function = laid_out(received_by_keyword, LAYOUT_CASES[case], LAYOUT_CASES[case])
    a = np.random.default_rng(12).random((4, 6))
    b = np.zeros((4, 6))
    function.function(OneRank(), a, b, P=4, N=6)
    np.testing.assert_array_equal(b, a)


@pytest.mark.parametrize("both", [True, False], ids=["both_buffers", "send_only"])
@pytest.mark.parametrize("case", LAYOUT_CASES)
def test_every_layout_case_moves_the_logical_rows_on_one_rank(case: str, both: bool) -> None:
    """On one rank the Alltoall copies the whole buffer: of several rows, so a buffer in another order shows."""
    function = laid_out(exchange, LAYOUT_CASES[case], LAYOUT_CASES[case] if both else None)
    a = np.random.default_rng(11).random((4, 6))
    b = np.zeros((4, 6))
    function.function(OneRank(), a, b, P=4, N=6)
    np.testing.assert_array_equal(b, a)


def check_exchange(case: str, both: bool) -> None:
    comm = mpi_or_skip().COMM_WORLD
    size, rank = comm.Get_size(), comm.Get_rank()
    if size < 2:
        pytest.skip("needs mpirun -n >= 2")
    function = laid_out(exchange, LAYOUT_CASES[case], LAYOUT_CASES[case] if both else None)
    run_exchange(function.function, comm, size, rank, 6)


@pytest.mark.mpi
@pytest.mark.parametrize("both", [True, False], ids=["both_buffers", "send_only"])
@pytest.mark.parametrize("case", LAYOUT_CASES)
def test_every_layout_case_moves_the_logical_rows(case: str, both: bool) -> None:
    """The Alltoall's buffers in one layout case (both, so the pack may be left out, or the send buffer alone, so
    it is packed) move the logical rows between real ranks."""
    check_exchange(case, both)


def summed_in_place(comm: Any, mpi: Any, A: np.ndarray, B: np.ndarray, P: int, N: int) -> None:  # noqa: N803
    comm.Allreduce(mpi.IN_PLACE, A)


def gathered_on_the_root(comm: Any, mpi: Any, A: np.ndarray, B: np.ndarray, P: int, N: int) -> None:  # noqa: N803
    comm.Reduce(A, B, root=0)
    comm.Gather(A[1, :], B, root=0)


def listed(comm: Any, mpi: Any, A: np.ndarray, B: np.ndarray, P: int, N: int) -> None:  # noqa: N803
    comm.Allgather([A[1, :], N, mpi.DOUBLE], (B, mpi.DOUBLE))


def gathered_by_counts(comm: Any, mpi: Any, A: np.ndarray, B: np.ndarray, P: int, N: int) -> None:  # noqa: N803
    comm.Allgatherv(A[1, :], [B, mpi.DOUBLE])


class OffRoot:
    """A rank whose receive buffers no call fills: not the root, and in place its buffer holds the result."""

    IN_PLACE, DOUBLE = object(), object()

    def Allreduce(self, sendbuf: object, recvbuf: np.ndarray) -> None:  # noqa: N802
        assert sendbuf is self.IN_PLACE

    def Reduce(self, sendbuf: np.ndarray, recvbuf: np.ndarray, root: int) -> None:  # noqa: N802
        pass

    def Gather(self, sendbuf: np.ndarray, recvbuf: np.ndarray, root: int) -> None:  # noqa: N802
        pass


@pytest.mark.parametrize("case", ["permute", "block_ragged", "pad"])
@pytest.mark.parametrize("function", [summed_in_place, gathered_on_the_root])
def test_a_receive_buffer_the_call_leaves_keeps_its_cells(function: Any, case: str) -> None:
    """Reproducer (never remove): a receive-only buffer was packed as uninitialized memory, so ``MPI.IN_PLACE`` lost
    the array and a rank that is not the root had its receive buffer overwritten."""
    laid_function = laid_out(function, LAYOUT_CASES[case], LAYOUT_CASES[case], together=False)
    a, b = np.arange(1.0, 25.0).reshape(4, 6), np.arange(101.0, 125.0).reshape(4, 6)
    laid_function.function(OffRoot(), OffRoot, a, b, P=4, N=6)
    np.testing.assert_array_equal(a, np.arange(1.0, 25.0).reshape(4, 6))
    np.testing.assert_array_equal(b, np.arange(101.0, 125.0).reshape(4, 6))


def posted_exchange(comm: Any, mpi: Any, A: np.ndarray, B: np.ndarray, P: int, N: int) -> None:  # noqa: N803
    comm.Ialltoall(A, B).Wait()


def test_a_reordered_buffer_of_a_call_that_returns_early_is_refused() -> None:
    """Reproducer (never remove): mpi4py took the Fortran-ordered view of a permuted array and sent it transposed."""
    with pytest.raises(
        LayoutError, match="Ialltoall uses B after it returns, and the layout reorders the cells of 'B'"
    ):
        laid_out(posted_exchange, LAYOUT_CASES["pad"], TRANSPOSED)


@pytest.mark.mpi
@pytest.mark.parametrize(
    ("function", "case"),
    [(f, case) for f in (summed_in_place, gathered_on_the_root, listed) for case in ("permute", "block", "pad")]
    + [(gathered_by_counts, "permute"), (gathered_by_counts, "pad")],
)
def test_a_collective_leaves_every_rank_what_the_original_does(function: Any, case: str) -> None:
    """Reproducer (never remove): ``MPI.IN_PLACE``, the ranks that are not the root, and a ``[buffer, count, datatype]``
    list, whose permuted array arrived transposed, also from a call that is not packed (``Allgatherv``)."""
    mpi = mpi_or_skip()
    comm = mpi.COMM_WORLD
    size, rank = comm.Get_size(), comm.Get_rank()
    if size < 2:
        pytest.skip("needs mpirun -n >= 2")
    laid_function = laid_out(function, LAYOUT_CASES[case], LAYOUT_CASES[case])
    results = []
    for run_it in (function, laid_function.function):
        a = np.arange(size * 6, dtype=np.float64).reshape(size, 6) + 100 * rank + 1
        b = -a
        run_it(comm, mpi, a, b, P=size, N=6)
        results.append((a, b))
    np.testing.assert_array_equal(results[1][0], results[0][0])
    np.testing.assert_array_equal(results[1][1], results[0][1])


def gathered(comm: Any, mpi: Any, A: np.ndarray, B: np.ndarray, P: int, N: int) -> None:  # noqa: N803
    comm.Allgather(A[1, :], B)


def flat_receive(comm: Any, mpi: Any, A: np.ndarray, B: np.ndarray, P: int, N: int) -> None:  # noqa: N803
    doubled = A * 2.0
    comm.Allreduce(doubled, B.reshape(-1))


def sent_across(comm: Any, mpi: Any, A: np.ndarray, B: np.ndarray, P: int, N: int) -> None:  # noqa: N803
    request = comm.Irecv(B[0, :], source=comm.Get_size() - 1 - comm.Get_rank())
    comm.Send(A[1, :], dest=comm.Get_size() - 1 - comm.Get_rank())
    request.Wait()


def into_a_local(comm: Any, mpi: Any, A: np.ndarray, B: np.ndarray, P: int, N: int) -> None:  # noqa: N803
    whole = np.zeros((P, N))
    comm.Allreduce([A, mpi.DOUBLE], [whole, mpi.DOUBLE])
    B[:] = whole


def cast(function: Any, names: str, permuted: str = "") -> Any:
    operations: list[dict[str, Any]] = [{"action": "cast", "array": name, "to": "fp32"} for name in names]
    operations += [{"action": "permute", "array": name, "order": ["i1", "i0"]} for name in permuted]
    arrays = {name: Array(("P", "N"), "float64") for name in "AB"}
    request = parse_requests({"operations": operations})
    return rewritten(function, lambda tree: apply_requests(tree, request, arrays))


def test_an_exchange_moves_the_cast_type_only_between_cast_arrays() -> None:
    """Reproducer (never remove): the send buffer of a cast array went out as fp32 to an fp64 receive buffer."""
    assert "dtype=np.float64)" in cast(gathered, "A").source.split("Allgather")[0].splitlines()[-2]
    assert "float64" not in cast(gathered, "AB").source


def computed(comm: Any, mpi: Any, A: np.ndarray, B: np.ndarray, P: int, N: int) -> None:  # noqa: N803
    doubled = A * 2.0
    comm.Allgather(doubled[1, :], B)


def weighted(comm: Any, mpi: Any, A: np.ndarray, B: np.ndarray, P: int, N: int) -> None:  # noqa: N803
    halo = A * np.full((P, N), 1.5)
    ghost = np.zeros_like(A)
    comm.Allreduce(halo, ghost)
    B[:] = ghost


def by_rows(comm: Any, mpi: Any, A: np.ndarray, B: np.ndarray, P: int, N: int) -> None:  # noqa: N803
    k = 0
    for row in A:
        ghost = np.zeros(N)
        comm.Allreduce(row, ghost)
        B[k] = ghost
        k += 1


def in_other_orders(comm: Any, mpi: Any, A: np.ndarray, B: np.ndarray, P: int, N: int) -> None:  # noqa: N803
    comm.Allreduce(A.reshape(-1, order="F"), B)
    half = np.zeros((P, N), dtype=np.float32)
    comm.Allreduce(np.ascontiguousarray(A, dtype=np.float32), half)
    B += half
    turned = np.zeros((N, P))
    comm.Allreduce(A.T, turned)
    B += turned.T


def doubled_by(X: np.ndarray) -> Any:  # noqa: N803
    return X * 2.0


def by_a_function(comm: Any, mpi: Any, A: np.ndarray, B: np.ndarray, P: int, N: int) -> None:  # noqa: N803
    doubled = doubled_by(A)
    comm.Allreduce(doubled, B)


def test_a_buffer_whose_original_type_the_pass_does_not_know_is_refused() -> None:
    """Reproducer (never remove): fp32 cells arrived in an fp64 buffer."""
    with pytest.raises(LayoutError, match="takes doubled, whose element type the cast of 'A' may change"):
        cast(by_a_function, "A")


EXCHANGES = [gathered, sent_across, into_a_local, flat_receive, computed, gathered_by_counts]
EXCHANGES += [weighted, by_rows, in_other_orders]


@pytest.mark.mpi
@pytest.mark.parametrize(("casts", "permuted"), [("A", ""), ("B", ""), ("AB", ""), ("A", "AB"), ("", "AB")])
@pytest.mark.parametrize("function", EXCHANGES)
def test_an_exchange_of_cast_or_permuted_arrays_gives_the_original_values(
    function: Any, casts: str, permuted: str
) -> None:
    """Reproducer (never remove): the two sides of an exchange had other element types or cell orders."""
    mpi = mpi_or_skip()
    comm = mpi.COMM_WORLD
    size, rank = comm.Get_size(), comm.Get_rank()
    if size < 2:
        pytest.skip("needs mpirun -n >= 2")
    results = []
    for run_it in (function, cast(function, casts, permuted).function):
        a = np.arange(size * 6, dtype=np.float64).reshape(size, 6) + 100 * rank + 1
        b = -a
        run_it(comm, mpi, a, b, P=size, N=6)
        results.append(b)
    np.testing.assert_array_equal(results[1], results[0])


if __name__ == "__main__":
    test_a_transfer_of_a_laid_out_array_goes_through_a_packed_buffer()
    test_one_layout_on_both_buffers_with_rows_outermost_moves_without_a_pack()
    test_a_cut_layout_packs_through_loops_and_an_irecv_unpacks_after_its_wait()
    for name in ("permute", "block_ragged"):
        test_a_buffer_named_buf_receives_in_a_recv(name)
    for name in LAYOUT_CASES:
        test_every_layout_case_moves_the_logical_rows_on_one_rank(name, True)
        test_every_layout_case_moves_the_logical_rows_on_one_rank(name, False)
    try:
        for name in LAYOUT_CASES:
            test_every_layout_case_moves_the_logical_rows(name, True)
            test_every_layout_case_moves_the_logical_rows(name, False)
    except pytest.skip.Exception as skipped:
        print(f"skipped: {skipped}")
