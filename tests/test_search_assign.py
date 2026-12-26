# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The global assignment: the DP is the enumeration's optimum, the model prices a transposed reader's
layout lower, and every applied trajectory (permuted or blocked, with paid boundaries, read-only
returns and loop bodies) computes what the program computed."""

import itertools
import random

import dace
import numpy as np
import pytest
from dace.sdfg.state import LoopRegion
from tests.conftest import variant

from relayout.passes.sdfg.prepare import prepare
from relayout.search.assign import (
    ArrayTrajectory,
    AssignmentCosts,
    apply_assignment,
    eval_costs,
    greedy_assignment,
    model_costs,
    per_array_dp,
    trajectory_cost,
)
from relayout.search.cost import LogGP
from relayout.search.layouts import IDENTITY, Layout, blockings, permutations
from relayout.search.program import Kernel, kernel_per_state, line_graph, locked_transitions

pytestmark = pytest.mark.extended

N = dace.symbol("N")

CPU = LogGP(L=100e-9, o=0.0, g=5e-9, G=1e-11, line_bytes=64, sector_bytes=64, bw_saturated=1e11, bw_core=2e10)


@dace.program
def conflict(A: dace.float64[N, N], B: dace.float64[N, N], C: dace.float64[N, N], D: dace.float64[N, N]) -> None:
    for i, j in dace.map[0:N, 0:N]:
        B[i, j] = A[i, j] * 2.0
    for i, j in dace.map[0:N, 0:N]:
        # transposed and reversed: no loop interchange aligns this reader with B's writer, so it stays its own kernel
        C[i, j] = B[j, N - 1 - i] + A[i, j]
    for i, j in dace.map[0:N, 0:N]:
        D[i, j] = B[j, i] * 0.5 + C[i, N - 1 - j] + A[i, j]


def expected(a: np.ndarray) -> dict[str, np.ndarray]:
    b = 2.0 * a
    c = b[:, ::-1].T + a
    return {"B": b, "C": c, "D": 0.5 * b.T + c[:, ::-1] + a}


def kernels_of(name: str) -> tuple[dace.SDFG, list[Kernel]]:
    sdfg = prepare(conflict.to_sdfg(simplify=True))
    variant(sdfg, name)
    kernel_per_state(sdfg)
    return sdfg, line_graph(sdfg)


def run_and_check(sdfg: dace.SDFG, n: int = 16) -> None:
    a = np.random.default_rng(n).random((n, n))
    out = {k: np.zeros((n, n)) for k in "BCD"}
    sdfg(A=a, **out, N=n)
    for k, value in expected(a).items():
        np.testing.assert_allclose(out[k], value, err_msg=k)


ID = Layout(IDENTITY)


def perm(array: str) -> Layout:
    return permutations(array, 2)[1]


def block(array: str) -> Layout:
    return blockings(array, 2, (4,))[1]


def random_costs(rng: random.Random, kernels: int, tags: int) -> AssignmentCosts:
    layouts = {"X": [ID] + [Layout(f"t{k}", perm("X").operations) for k in range(1, tags)]}
    names = [layout.tag for layout in layouts["X"]]
    return AssignmentCosts(
        layouts,
        {("X", k, t): rng.random() for k in range(kernels) for t in names},
        {("X", a, b): rng.random() for a, b in itertools.permutations(names, 2)},
        {"X": rng.random() < 0.5},
        {"X": rng.randrange(kernels)},
    )


def cheapest_trajectory(costs: AssignmentCosts, kernels: int, changes: bool, locked: set[int]) -> ArrayTrajectory:
    """The optimum of array X by enumerating every trajectory."""
    tags = [layout.tag for layout in costs.layouts["X"]]
    options = itertools.product(tags, repeat=kernels) if changes else [(tag,) * kernels for tag in tags]
    allowed = [list(o) for o in options if all(o[k] == o[k - 1] for k in locked)]
    found = [ArrayTrajectory("X", option, trajectory_cost(costs, "X", option)) for option in allowed]
    return min(found, key=lambda trajectory: trajectory.cost)


def test_the_dp_is_the_enumerations_optimum_and_greedy_no_better() -> None:
    rng = random.Random(0)
    for _ in range(200):
        kernels = rng.randint(1, 5)
        costs = random_costs(rng, kernels, rng.randint(1, 3))
        locked = {k for k in range(1, kernels) if rng.random() < 0.3}
        for changes in (True, False):
            dp = per_array_dp(costs, kernels, changes, locked)["X"]
            oracle = cheapest_trajectory(costs, kernels, changes, locked)
            assert dp.cost == pytest.approx(oracle.cost) and dp.tags == oracle.tags
        assert (
            greedy_assignment(costs, kernels, locked)["X"].cost
            >= per_array_dp(costs, kernels, True, locked)["X"].cost - 1e-12
        )


def test_the_model_prices_the_transposed_readers_layout_lower() -> None:
    sdfg, kernels = kernels_of("model")
    layouts = {"B": permutations("B", 2)}
    costs = model_costs(sdfg, kernels, layouts, {"N": 256}, CPU, cores=1)
    perm = layouts["B"][1].tag
    assert costs.node_cost[("B", 0, IDENTITY)] < costs.node_cost[("B", 0, perm)]
    assert costs.node_cost[("B", 1, perm)] < costs.node_cost[("B", 1, IDENTITY)]
    assert costs.entry_needed == {"B": False} and costs.last_write == {"B": 0}
    greedy, chosen, single = (
        greedy_assignment(costs, len(kernels))["B"],
        per_array_dp(costs, len(kernels))["B"],
        per_array_dp(costs, len(kernels), allow_changes=False)["B"],
    )
    assert len(set(greedy.tags)) > 1 and chosen.cost <= min(greedy.cost, single.cost)


TRAJECTORIES = {
    # one paid boundary after B's only write: the readers work on the copy
    "boundary": ({"B": [ID, perm("B"), perm("B")]}, {"B": ["B", "B_perm10"]}, 1),
    # B written in its layout (no conversion in: the write covers it), converted back after it
    "exit": ({"B": [perm("B")] * 3}, {"B": ["B_perm10"]}, 1),
    # A is only read: one copy converted in, read again for free after the program's A
    "read_only": ({"A": [perm("A"), ID, perm("A")]}, {"A": ["A_perm10", "A", "A_perm10"]}, 1),
    # a blocked reader of B (the program's B still current after it), and C written in its own layout
    # and converted back for its reader
    "blocked": (
        {"B": [ID, block("B"), ID], "C": [ID, perm("C"), ID]},
        {"B": ["B", "B_block0x4", "B"], "C": ["C_perm10", "C"]},
        2,
    ),
}


@pytest.mark.parametrize("case", list(TRAJECTORIES))
def test_an_applied_trajectory_computes_the_program(case: str) -> None:
    trajectory, holders, conversions = TRAJECTORIES[case]
    sdfg, kernels = kernels_of(case)
    applied = apply_assignment(sdfg, kernels, trajectory)
    sdfg.validate()
    assert applied.holders == holders
    assert len(applied.conversions) == conversions
    for array in holders:
        for kernel, layout in zip(kernels, trajectory[array], strict=True):
            if kernel.touches(f"{array}_{layout.tag}") or not layout.is_identity:
                assert not kernel.touches(array)
    run_and_check(sdfg)


@dace.program
def looped(A: dace.float64[N, N], B: dace.float64[N, N]) -> None:
    for _ in range(3):
        for i, j in dace.map[0:N, 0:N]:
            B[i, j] = A[j, i] + B[i, j]
        for i, j in dace.map[0:N, 0:N]:
            A[i, j] = B[j, i] * 0.5


def test_a_loop_body_takes_one_layout() -> None:
    sdfg = looped.to_sdfg(simplify=True)
    kernel_per_state(sdfg)
    kernels = line_graph(sdfg)
    assert locked_transitions(kernels) == {1}
    with pytest.raises(ValueError, match="inside a loop body"):
        apply_assignment(sdfg, kernels, {"B": [ID, perm("B")]})
    apply_assignment(sdfg, kernels, {"B": [perm("B")] * 2})
    rng = np.random.default_rng(1)
    a, b = rng.random((8, 8)), rng.random((8, 8))
    want_a, want_b = a.copy(), b.copy()
    for _ in range(3):
        want_b += want_a.T
        want_a = 0.5 * want_b.T
    sdfg(A=a, B=b, N=8)
    np.testing.assert_allclose(b, want_b)
    np.testing.assert_allclose(a, want_a)


@dace.program
def maybe_overwritten(A: dace.float64[N, N], T: dace.int64) -> None:
    for t in range(T):
        for i, j in dace.map[0:N, 0:N]:
            A[i, j] = t


@pytest.mark.parametrize("trips", [0, 2])
def test_a_loop_that_may_run_no_iteration_keeps_the_array(trips: int) -> None:
    """Reproducer (never remove): the first kernel overwrites A, so A was not converted in, but its loop may run no
    iteration and the conversion back then wrote uninitialized memory over A."""
    sdfg = maybe_overwritten.to_sdfg(simplify=True)
    variant(sdfg, f"trips_{trips}")
    kernels = line_graph(sdfg)
    costs = model_costs(sdfg, kernels, {"A": permutations("A", 2)}, {"N": 4, "T": trips}, CPU, cores=1)
    assert costs.entry_needed == {"A": True}
    applied = apply_assignment(sdfg, kernels, {"A": [perm("A")]})
    assert len(applied.conversions) == 2
    a = np.arange(16.0).reshape(4, 4).copy()
    want = a.copy() if trips == 0 else np.full((4, 4), trips - 1.0)
    sdfg(A=a, T=trips, N=4)
    np.testing.assert_array_equal(a, want)


def test_a_loop_condition_that_reads_the_array_is_refused() -> None:
    """Reproducer (never remove): the body wrote the laid-out buffer while the loop condition kept reading A, so the
    loop never ended."""
    sdfg = dace.SDFG("doubled_until")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [N, N], dace.float64)
    loop = LoopRegion("until", "A[1, 2] < 100")
    sdfg.add_node(loop, is_start_block=True)
    loop.add_state(is_start_block=True).add_mapped_tasklet(
        "double",
        {"i": "0:N", "j": "0:N"},
        {"a": dace.Memlet("A[i, j]")},
        "o = a * 2",
        {"o": dace.Memlet("A[i, j]")},
        external_edges=True,
    )
    with pytest.raises(ValueError, match="a condition reads 'A'"):
        apply_assignment(sdfg, line_graph(sdfg), {"A": [perm("A")]})
    apply_assignment(sdfg, line_graph(sdfg), {"A": [ID]})


def test_measured_costs_fill_the_table() -> None:
    sdfg, kernels = kernels_of("measured")
    costs = eval_costs(sdfg, kernels, {"B": permutations("B", 2)}, {"N": 64}, CPU, reps=3, warmup=1)
    costs.check(len(kernels))
    assert all(v > 0 for (_, k, _), v in costs.node_cost.items())


@dace.program
def shadowed(A: dace.float64[N, N], A_perm10: dace.float64[N, N], B: dace.float64[N, N]) -> None:
    for i, j in dace.map[0:N, 0:N]:
        B[i, j] = A[i, j] + A_perm10[i, j]


def test_a_layout_buffer_never_takes_the_name_of_a_user_array() -> None:
    """Reproducer (never remove): the argument ``A_perm10`` became A's layout buffer and was overwritten."""
    sdfg = prepare(shadowed.to_sdfg(simplify=True))
    apply_assignment(sdfg, line_graph(sdfg), {"A": [perm("A")]})
    rng = np.random.default_rng(3)
    a, other, b = rng.random((6, 6)), rng.random((6, 6)), np.zeros((6, 6))
    kept = other.copy()
    sdfg(A=a, A_perm10=other, B=b, N=6)
    np.testing.assert_array_equal(other, kept)
    np.testing.assert_array_equal(b, a + kept)


@pytest.mark.parametrize("size", [60, 64])
def test_the_model_prices_a_blocked_layout(size: int) -> None:
    """Reproducer (never remove): the tiled maps of a blocked layout were refused as not affine. The transposed reader
    of an array in blocks of 8 rows reads a line per 8 elements."""
    sdfg, kernels = kernels_of(f"blocked_{size}")
    layouts = {"B": [ID, blockings("B", 2, (8,))[1]]}
    costs = model_costs(sdfg, kernels, layouts, {"N": size}, CPU, cores=1).node_cost
    assert costs[("B", 1, "block0x8")] < 0.3 * costs[("B", 1, IDENTITY)]


def test_a_kernel_in_a_loop_costs_every_iteration() -> None:
    """Reproducer (never remove): a loop body was priced once beside the relayouts outside it."""
    sdfg = maybe_overwritten.to_sdfg(simplify=True)
    kernels = line_graph(sdfg)
    once, often = (
        model_costs(sdfg, kernels, {"A": permutations("A", 2)}, {"N": 16, "T": trips}, CPU, cores=1).node_cost
        for trips in (1, 50)
    )
    assert often == pytest.approx({key: 50 * seconds for key, seconds in once.items()})


if __name__ == "__main__":
    test_the_dp_is_the_enumerations_optimum_and_greedy_no_better()
    test_the_model_prices_the_transposed_readers_layout_lower()
    test_an_applied_trajectory_computes_the_program("boundary")
    test_an_applied_trajectory_computes_the_program("exit")
    test_an_applied_trajectory_computes_the_program("read_only")
    test_an_applied_trajectory_computes_the_program("blocked")
    test_a_loop_body_takes_one_layout()
    test_measured_costs_fill_the_table()
