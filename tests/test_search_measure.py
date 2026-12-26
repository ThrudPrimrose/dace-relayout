# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Kernels cut out of a program and measured: what the cutout takes along, what fills its arguments, how a loop body
weighs, and which outputs count as correct."""

import copy

import dace
import numpy as np
import pytest

from relayout.search.measure import Candidate, compute_timer, evaluate_nest, sweep, time_call
from relayout.search.program import extract_nest, line_graph

pytestmark = pytest.mark.extended

N = dace.symbol("N")


@dace.program
def masked_scale(a: dace.float64[N], m: dace.bool_[N], alpha: dace.float64, b: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        b[i] = alpha * a[i] if m[i] else 0.0


def test_a_simplified_kernel_with_a_scalar_and_a_mask_is_measured() -> None:
    """Reproducer (never remove): the cutout lost the arrays outside the map, a scalar argument was filled with an
    array, and a mask was refused."""
    (kernel,) = line_graph(masked_scale.to_sdfg(simplify=True))
    assert set(extract_nest(kernel, "cut").arglist()) >= {"a", "m", "alpha", "b"}
    evaluation = evaluate_nest(kernel, {}, {"N": 16}, timer=time_call, reps=1, warmup=0)
    assert [(result.correct, result.error) for result in evaluation.results] == [(True, None)]


def test_work_beside_a_nest_is_refused() -> None:
    """Reproducer (never remove): a copy beside a map was left out of the kernel, and its costs with it."""
    sdfg = dace.SDFG("beside")
    for name in "abcd":
        sdfg.add_array(name, [N], dace.float64)
    state = sdfg.add_state("s")
    reads, writes = {"p": dace.Memlet("a[i]")}, {"q": dace.Memlet("b[i]")}
    state.add_mapped_tasklet("m", {"i": "0:N"}, reads, "q = p", writes, external_edges=True)
    assert len(line_graph(copy.deepcopy(sdfg))) == 1
    state.add_nedge(state.add_read("c"), state.add_write("d"), dace.Memlet("c[0:N]"))
    with pytest.raises(NotImplementedError, match="outside a map nest"):
        line_graph(sdfg)


@dace.program
def fifty_times(a: dace.float64[N]) -> None:
    for _ in range(50):
        for i in dace.map[0:N]:
            a[i] = a[i] + 1.0


def test_a_loop_body_weighs_all_its_iterations() -> None:
    """Reproducer (never remove): the sample was the mean of the 50 runs of the state, a fiftieth of the time."""
    sdfg = fifty_times.to_sdfg(simplify=True)

    def run(program: dace.SDFG) -> dict[str, np.ndarray]:
        a = np.zeros(64)
        program(a=a, N=64)
        return {"a": a}

    (sample,) = compute_timer(sdfg, run, reps=1, warmup=0).samples
    report = sdfg.get_latest_report()
    assert report is not None
    ((times,),) = [by.values() for name, by in report.durations[1, 0, -1].items()]
    assert len(times) == 50
    assert sample == pytest.approx(1e-3 * sum(times))


def test_integer_outputs_must_be_equal() -> None:
    """Reproducer (never remove): 1000007 passed for 1000000 within the relative tolerance of floating point."""
    candidates = [Candidate("only", lambda: dace.SDFG("nothing"))]
    for reference, correct in ((np.array([1000007]), True), (np.array([1000000]), False)):
        (result,) = sweep(
            candidates, lambda sdfg: {"a": np.array([1000007])}, {"a": reference}, time_call, reps=1, warmup=0
        )
        assert result.correct is correct
