# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The pure cost-model arithmetic and error metrics, without an MPI launch."""

import importlib.util
import pathlib

import numpy as np
import pytest

MODELS = pathlib.Path(__file__).parents[1] / "examples" / "initial_experiments" / "mpi_cost_models.py"


def cost_models():
    """The analysis script as a module: examples/ is not an importable package."""
    spec = importlib.util.spec_from_file_location("mpi_cost_models", MODELS)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def test_average_ranks_share_the_tied_rank() -> None:
    models = cost_models()
    np.testing.assert_allclose(models.average_ranks(np.array([3.0, 1.0, 3.0, 2.0])), [3.5, 1.0, 3.5, 2.0])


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
                records.append(
                    {
                        "operation": operation,
                        "ranks": 4,
                        "message_bytes": size,
                        "role": role,
                        "time_seconds": delay + bandwidth * nbytes,
                    }
                )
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
    import json

    models = cost_models()
    first = tmp_path / "run" / "measurements.json"
    second = tmp_path / "other" / "measurements.json"
    first.parent.mkdir(parents=True)
    second.parent.mkdir(parents=True)
    for path in (first, second):
        path.write_text(json.dumps({"records": []}) + "\n")
    first.write_text(
        json.dumps(
            {"records": [{"operation": "bcast", "ranks": 2, "message_bytes": 8, "role": "train", "time_seconds": 1e-6}]}
        )
        + "\n"
    )
    second.write_text(
        json.dumps(
            {"records": [{"operation": "bcast", "ranks": 2, "message_bytes": 8, "role": "train", "time_seconds": 2e-6}]}
        )
        + "\n"
    )
    records = models.load_records([first, second])
    assert len({record["key"] for record in records}) == 2


def test_select_copies_instead_of_mutating_the_caller() -> None:
    models = cost_models()
    records = [
        {"operation": "bcast", "ranks": 2, "message_bytes": 8, "role": "test", "time_seconds": 1e-6},
        {"operation": "bcast", "ranks": 4, "message_bytes": 8, "role": "test", "time_seconds": 1e-6},
    ]
    relabelled = models.select(records, test_ranks=(4,))
    assert [record["role"] for record in relabelled] == ["train", "test"]
    assert [record["role"] for record in records] == ["test", "test"]


def test_a_held_out_operation_drops_only_the_per_operation_fit() -> None:
    models = cost_models()
    records = []
    for operation in ("bcast", "reduce"):
        for role, size in (("train", 8), ("test", 32)):
            records.append(
                {
                    "operation": operation,
                    "ranks": 2,
                    "message_bytes": size,
                    "role": role,
                    "time_seconds": 1e-6 + 2e-9 * models.features(operation, size, 2).bytes,
                }
            )
    records = [record for record in records if not (record["operation"] == "reduce" and record["role"] == "train")]
    fits = models.evaluate(records, test_operations=("reduce",))
    names = {fit.name for fit in fits}
    assert "hockney-per-op" not in names
    assert {"bytes", "hockney-global", "postal", "logp"} <= names
    assert all("reduce" in fit.by_operation for fit in fits)
