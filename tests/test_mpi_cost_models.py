# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The pure cost-model arithmetic and error metrics, without an MPI launch."""

import pathlib
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from tests.conftest import load_example

EXPERIMENTS = pathlib.Path(__file__).parents[1] / "examples" / "initial_experiments"
MODELS = EXPERIMENTS / "mpi_cost_models.py"


def cost_models() -> ModuleType:
    """The analysis script as a module: examples/ is not an importable package."""
    return load_example(MODELS, "mpi_cost_models")


def microbenchmark_document(seconds: float) -> str:
    """The JSON ``mpi_microbenchmarks.py`` writes, built through its shared model."""
    shared = load_example(EXPERIMENTS / "records.py", "records")
    document = shared.MicrobenchmarkDocument(
        format=2,
        kind="measured",
        created_utc="2026-12-14T00:00:00+00:00",
        host="host",
        mpi="Open MPI",
        wtick_seconds=1e-9,
        wtime_is_global=False,
        processor="host",
        ranks=2,
        arguments={
            "operations": ["bcast"],
            "requested_operations": ["bcast"],
            "train_sizes": [8],
            "test_sizes": [32],
            "repeats": 1,
            "warmup": 0,
            "sample_us": 50.0,
            "max_calls": 1000,
            "seed": 0,
        },
        environment={"OMPI_MCA_pml": "", "python": "3.12.0"},
        records=[
            {
                "operation": "bcast",
                "message_bytes": 8,
                "ranks": 2,
                "time_seconds": seconds,
                "samples_seconds": [seconds],
                "calls_per_sample": 1,
                "repeats": 1,
                "contended": False,
                "role": "train",
            }
        ],
    )
    return str(document.model_dump_json(indent=1))


def sourced(
    models: ModuleType, operation: str, ranks: int, size: int, role: str, seconds: float, source: str = "run.json"
) -> Any:  # a SourcedRecord
    return models.SourcedRecord(
        operation=operation,
        ranks=ranks,
        message_bytes=size,
        role=role,
        time_seconds=seconds,
        samples_seconds=[seconds],
        calls_per_sample=1,
        repeats=1,
        contended=False,
        source=source,
    )


def test_each_operation_has_the_documented_critical_path_features() -> None:
    models = cost_models()
    n, p = 64, 4
    expected = {
        "pingpong": (128.0, 2.0, 2.0),
        "bcast": (128.0, 2.0, 2.0),
        "reduce": (128.0, 2.0, 2.0),
        "allreduce": (128.0, 2.0, 4.0),
        "allgather": (192.0, 2.0, 2.0),
        "alltoall": (48.0, 3.0, 6.0),
    }
    for operation, (bytes_moved, steps, messages) in expected.items():
        got = models.features(operation, n, p)
        assert (got.bytes, got.steps, got.messages) == (bytes_moved, steps, messages)


def test_an_unknown_operation_is_refused() -> None:
    models = cost_models()
    with pytest.raises(ValueError, match="unknown MPI operation"):
        models.features("neighborhood_collective", 8, 2)


def test_tied_values_share_their_rank_so_equal_orders_correlate_fully() -> None:
    models = cost_models()
    measured, predicted = np.array([3.0, 1.0, 3.0, 2.0]), np.array([4.0, 1.0, 4.0, 2.0])
    assert models.spearman(measured, predicted) == pytest.approx(1.0)
    assert models.kendall_tau_b(measured, predicted) == pytest.approx(1.0)


def test_a_constant_side_has_no_rank_correlation() -> None:
    models = cost_models()
    values = np.array([1.0, 2.0, 3.0])
    assert np.isnan(models.spearman(values, np.ones(3)))
    assert np.isnan(models.kendall_tau_b(np.ones(3), values))


def test_perfect_ordering_has_unit_correlation_and_reversed_has_minus_one() -> None:
    models = cost_models()
    values = np.array([1.0, 2.0, 3.0, 4.0])
    assert models.spearman(values, 2 * values) == pytest.approx(1.0)
    assert models.kendall_tau_b(values, -values) == pytest.approx(-1.0)


def test_a_hockney_sized_delay_is_recovered_on_held_out_sizes() -> None:
    models = cost_models()
    operations = ["pingpong", "bcast", "reduce", "allreduce", "allgather", "alltoall"]
    records = []
    for operation in operations:
        delay = 1e-6 + 0.1 * len(operation) * 1e-6
        bandwidth = 2e-9
        for role, sizes in (("train", (8, 128, 2048)), ("test", (32, 512))):
            for size in [s for s in sizes if s % 4 == 0]:
                nbytes = models.features(operation, size, 4).bytes
                records.append(sourced(models, operation, 4, size, role, delay + bandwidth * nbytes))
    fits = {fit.name: fit for fit in models.evaluate(records)}
    assert fits["hockney-per-op"].overall.mape < 1e-3
    assert all(np.isfinite(fit.overall.mape) for fit in fits.values())
    assert all(value >= 0.0 for fit in fits.values() for value in fit.coefficients.values())


def test_a_zero_prediction_is_an_infinite_worst_ratio() -> None:
    models = cost_models()
    measured = np.array([1.0, 2.0])
    predicted = np.array([1.0, 0.0])
    assert models.metrics(measured, predicted).worst_ratio == float("inf")


def test_merged_runs_with_one_name_keep_distinct_keys(tmp_path: pathlib.Path) -> None:
    models = cost_models()
    paths = [tmp_path / "run" / "measurements.json", tmp_path / "other" / "measurements.json"]
    for path, seconds in zip(paths, (1e-6, 2e-6), strict=True):
        path.parent.mkdir(parents=True)
        path.write_text(microbenchmark_document(seconds) + "\n")
    records = models.load_records(paths)
    assert len({record.key for record in records}) == 2
    assert [record.time_seconds for record in records] == [1e-6, 2e-6]


def test_select_relabels_without_touching_the_caller() -> None:
    models = cost_models()
    records = [sourced(models, "bcast", 2, 8, "test", 1e-6), sourced(models, "bcast", 4, 8, "test", 1e-6)]
    relabelled = models.select(records, test_ranks=(4,))
    assert [record.role for record in relabelled] == ["train", "test"]
    assert [record.role for record in records] == ["test", "test"]


def test_a_held_out_operation_drops_only_the_per_operation_fit() -> None:
    models = cost_models()
    records = []
    for operation in ("bcast", "reduce"):
        for role, size in (("train", 8), ("test", 32)):
            records.append(
                sourced(models, operation, 2, size, role, 1e-6 + 2e-9 * models.features(operation, size, 2).bytes)
            )
    records = [record for record in records if not (record.operation == "reduce" and record.role == "train")]
    fits = models.evaluate(records, test_operations=("reduce",))
    names = {fit.name for fit in fits}
    assert "hockney-per-op" not in names
    assert {"bytes", "hockney-global", "postal", "logp"} <= names
    assert all("reduce" in fit.by_operation for fit in fits)
