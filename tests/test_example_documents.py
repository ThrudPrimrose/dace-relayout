# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The JSON documents of the example scripts survive a dump and a validation unchanged."""

import pathlib
from typing import Any

import numpy as np
import pytest
from pydantic import BaseModel, ValidationError

from tests.conftest import load_example, mpi_or_skip

EXAMPLES = pathlib.Path(__file__).parents[1] / "examples"
EXPERIMENTS = EXAMPLES / "initial_experiments"

HEADER: dict[str, Any] = {
    "format": 2,
    "kind": "measured",
    "created_utc": "2026-12-14T00:00:00Z",
    "host": "host",
    "mpi": "Open MPI",
    "wtick_seconds": 1e-9,
    "wtime_is_global": False,
    "processor": "host",
    "ranks": 2,
}
PHASES = {name: [0.1, 0.2] for name in ("pack", "communication", "unpack", "stencil", "total")}


def round_trip(model: type[BaseModel], data: dict[str, Any]) -> BaseModel:
    document = model.model_validate(data)
    assert model.model_validate_json(document.model_dump_json(indent=1)) == document
    with pytest.raises(ValidationError):
        model.model_validate({**data, "unknown": 1})
    return document


def test_omen_transpose_document() -> None:
    mpi_or_skip()  # import guard: the script imports mpi4py at top level
    module = load_example(EXPERIMENTS / "omen_transpose.py", "omen_transpose")
    record = {"correct": True, "max_error": 0.0, "samples_seconds": [1.0, 2.0], "time_seconds": 1.5, "contended": False}
    round_trip(
        module.OmenDocument,
        {
            **HEADER,
            "size": {"Nkz": 2, "NE": 4},
            "payload_bytes_per_rank": 64,
            "configs": module.CONFIGS,
            "arguments": {
                "size": "S",
                "nkz": None,
                "ne": 8,
                "scale": 1,
                "requested_configs": ["identity"],
                "repeats": 2,
                "warmup": 1,
                "seed": 0,
            },
            "records": {"identity": record},
        },
    )


def test_microbenchmark_document_keeps_nan_and_infinity() -> None:
    shared = load_example(EXPERIMENTS / "records.py", "records")
    round_trip(
        shared.MicrobenchmarkRecord,
        {
            "operation": "bcast",
            "message_bytes": 8,
            "ranks": 2,
            "time_seconds": 1e-6,
            "samples_seconds": [1e-6, 2e-6],
            "calls_per_sample": 3,
            "repeats": 2,
            "contended": True,
            "role": "test",
        },
    )


def test_fit_document_keeps_nan_and_infinity() -> None:
    module = load_example(EXPERIMENTS / "mpi_cost_models.py", "mpi_cost_models")
    metrics = {
        "observations": 0,
        "mape": float("nan"),
        "median_ape": float("nan"),
        "log_rmse": float("nan"),
        "worst_ratio": float("inf"),
        "spearman": float("nan"),
        "kendall": float("nan"),
    }
    document = module.FitDocument.model_validate(
        {
            "format": 2,
            "kind": "fitted",
            "created_utc": "2026-12-14T00:00:00Z",
            "host": "host",
            "ranks": [2, 4],
            "sources": ["a.json"],
            "arguments": {"test_ranks": [4], "test_operations": []},
            "models": [
                {
                    "name": "bytes",
                    "coefficients": {"G": 1e-9},
                    "overall": metrics,
                    "by_operation": {"bcast": metrics},
                    "predictions": {"a.json:bcast:P2:8:test": 1e-6},
                }
            ],
        }
    )
    text = document.model_dump_json(indent=1)
    assert "NaN" in text and "Infinity" in text
    again = module.FitDocument.model_validate_json(text)
    assert again.models[0].overall.worst_ratio == float("inf")
    assert again.models[0].overall.mape != again.models[0].overall.mape


def test_icon_halo_stencil_document() -> None:
    module = load_example(EXAMPLES / "icon_halo_stencil.py", "icon_halo_stencil_documents")
    entity = {
        "owned": 4,
        "ghosts": 2,
        "logical_send_bytes": 64,
        "send_entries_by_peer": [0, 2],
        "receive_entries_by_peer": [0, 2],
    }
    record = {
        "kind": "measured",
        "pattern": "ICON-inspired",
        "layout": "horizontal",
        "core": "numpy",
        "rank": 0,
        "repetitions": 2,
        "levels": 3,
        "entities": {"cell": entity, "edge": entity, "vertex": entity},
        "conversion_seconds": [0.1, 0.2],
        "prepacked_transport_seconds": [0.1, 0.2],
        "phases_seconds": PHASES,
    }
    round_trip(
        module.HaloDocument,
        {
            "format": 1,
            "kind": "measured",
            "pattern": "ICON-inspired",
            "scope": "synthetic",
            "verification": {"independent_global_reference": True, "exact_owned_values": True, "steps": 2},
            "ranks": 2,
            "cells": 192,
            "levels": 16,
            "nproma": 32,
            "reverse_neighbors": False,
            "records_by_layout": {"horizontal": [record, record]},
        },
    )


def test_icon_cell_exchange_document() -> None:
    module = load_example(EXPERIMENTS / "icon_cell_exchange.py", "icon_cell_exchange_documents")
    record = {
        "kind": "measured",
        "pattern": "ICON-inspired",
        "layout": "lane-major",
        "physical_axis_order": ["block", "level", "lane"],
        "lane_padding": 0,
        "levels": 3,
        "repetitions": 2,
        "owned_cells": 4,
        "halo_cells": 2,
        "peers": [1],
        "send_entries_by_peer": {"1": 2},
        "receive_entries_by_peer": {"1": 2},
        "send_bytes": 48,
        "receive_bytes": 48,
        "conversion_seconds": [0.1, 0.2],
        "prepacked_transport_seconds": [0.1, 0.2],
        "phases_seconds": PHASES,
    }
    round_trip(
        module.CellDocument,
        {
            "format": 1,
            "kind": "measured",
            "pattern": "ICON-inspired",
            "scope": "synthetic",
            "source_revision": "abc",
            "ranks": 2,
            "cells": 960,
            "levels": 90,
            "nproma": 32,
            "correctness_steps": 2,
            "reverse_neighbors": False,
            "records": [record],
        },
    )


@pytest.mark.mpi
def test_every_halo_variant_moves_the_cells_it_documents() -> None:
    """Reproducer (never remove): ``bulk-slow-axis`` gathered the arbitrary cells instead of the contiguous range."""
    mpi_or_skip()  # import guard: the script imports mpi4py at top level
    module = load_example(EXAMPLES / "smoke" / "gather_vs_bulk.py", "gather_vs_bulk")
    field = np.arange(1.0, 25.0).reshape(3, 8)  # [level, cell]
    halo = np.array([1, 4, 6])
    for name, cells in (("bulk", [0, 1, 2]), ("gather", [1, 4, 6]), ("bulk-slow-axis", [0, 1, 2])):
        exchange = module.make_exchange(field, field.T.copy(), halo)
        ((pack, unpack),) = [steps for variant, *steps in exchange.variants if variant == name]
        pack()
        np.testing.assert_array_equal(exchange.send, field[:, cells])
        exchange.recv[...] = exchange.send
        unpack()
        moved = np.zeros_like(field)
        moved[:, cells] = field[:, cells]
        np.testing.assert_array_equal(exchange.dest_c.T if name == "bulk-slow-axis" else exchange.dest_k, moved)


def test_gather_vs_bulk_summary() -> None:
    mpi_or_skip()  # import guard: the script imports mpi4py at top level
    module = load_example(EXAMPLES / "smoke" / "gather_vs_bulk.py", "gather_vs_bulk")
    round_trip(
        module.Summary, {"cells": 4096, "levels": 90, "halo": 1024, "medians": {"bulk": {"pack": 1e-5, "unpack": 2e-5}}}
    )
