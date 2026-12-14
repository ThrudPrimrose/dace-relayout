# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""JSON documents shared by the MPI experiments: immutable pydantic models, one per record.

``mpi_microbenchmarks.py`` and ``omen_transpose.py`` write a :class:`RunHeader` followed by their own
fields, ``mpi_cost_models.py`` reads the microbenchmark document back through the same model.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

__all__ = [
    "Environment",
    "Frozen",
    "MicrobenchmarkArguments",
    "MicrobenchmarkDocument",
    "MicrobenchmarkRecord",
    "RunHeader",
]


class Frozen(BaseModel):
    """Base of every record: immutable, no unknown keys, NaN and infinity written as JSON constants."""

    model_config = ConfigDict(frozen=True, extra="forbid", ser_json_inf_nan="constants")


class RunHeader(Frozen):
    """The run description every measured document starts with."""

    format: Literal[2]
    kind: Literal["measured"]
    created_utc: datetime
    host: str
    mpi: str
    wtick_seconds: float
    wtime_is_global: bool
    processor: str
    ranks: int


class MicrobenchmarkRecord(Frozen):
    """One operation at one payload; ``time_seconds`` is the median make-span per call."""

    operation: str
    message_bytes: int
    ranks: int
    time_seconds: float
    samples_seconds: list[float]
    calls_per_sample: int
    repeats: int
    contended: bool
    role: Literal["train", "test"]


class MicrobenchmarkArguments(Frozen):
    operations: list[str]
    requested_operations: list[str]
    train_sizes: list[int]
    test_sizes: list[int]
    repeats: int
    warmup: int
    sample_us: float
    max_calls: int
    seed: int


class Environment(Frozen):
    OMPI_MCA_pml: str
    python: str


class MicrobenchmarkDocument(RunHeader):
    arguments: MicrobenchmarkArguments
    environment: Environment
    records: list[MicrobenchmarkRecord]
