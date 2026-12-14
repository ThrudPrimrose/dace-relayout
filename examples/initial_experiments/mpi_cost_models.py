# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fit MPI cost models to measurements and report their prediction and ranking error.

Run after :mod:`mpi_microbenchmarks`:

    python examples/initial_experiments/mpi_cost_models.py measurements-*.json

Several measurement files can be merged, so ranks measured in separate jobs can share a fit. Pass
``--test-ranks`` or ``--test-operations`` to hold out an entire rank count or operation; otherwise the
``train``/``test`` roles recorded by the benchmark are used.

The models are deliberately small and are fitted by relative-error least squares on the records marked
``train``. Their errors are then reported on ``test`` records:

- ``bytes``: one bandwidth term, ``G * B``;
- ``hockney-global``: one startup and one bandwidth term shared by every operation, ``L + G * B``;
- ``hockney-per-op``: the same form, fitted separately for each operation;
- ``postal``: a startup for every message on the critical path, ``L * H + G * B``;
- ``logp``: startup, per-message overhead and bandwidth, ``L * H + o * M + G * B``.

``H`` is the number of sequential communication steps, ``M`` the messages one active rank issues or
receives, and ``B`` the bytes on the critical path. The operation-specific derivation is in
:func:`features`.
"""

import argparse
import math
import pathlib
import socket
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import combinations
from typing import Literal

import numpy as np
from records import Frozen, MicrobenchmarkDocument, MicrobenchmarkRecord

__all__ = [
    "MODEL_NAMES",
    "FitArguments",
    "FitDocument",
    "Features",
    "Metrics",
    "ModelFit",
    "SourcedRecord",
    "average_ranks",
    "evaluate",
    "features",
    "kendall_tau_b",
    "spearman",
]

MODEL_NAMES = ("bytes", "hockney-global", "hockney-per-op", "postal", "logp")

#: Every model is fitted to time relative to the measured time, so small and large messages count alike.
RELATIVE_WEIGHTS = True


@dataclass(frozen=True, slots=True)
class Features:
    """The quantities an MPI cost model sees for one operation and message size."""

    bytes: float
    steps: float
    messages: float


def features(operation: str, message_bytes: int, ranks: int) -> Features:
    """The critical-path features of one blocking MPI operation.

    ``message_bytes`` is the payload of one rank per operation (for ``alltoall``, its total send
    volume). The derivations assume the common tree and recursive-doubling collectives; measuring
    a different implementation is exactly what makes a model's error informative.
    """
    if ranks < 2:
        raise ValueError(f"features need at least two ranks, got {ranks}")
    n, p, logp = float(message_bytes), float(ranks), float(math.ceil(math.log2(ranks)))
    if operation == "pingpong":
        return Features(bytes=2 * n, steps=2, messages=2)
    if operation == "bcast":
        return Features(bytes=logp * n, steps=logp, messages=logp)
    if operation == "reduce":
        return Features(bytes=logp * n, steps=logp, messages=logp)
    if operation == "allreduce":
        return Features(bytes=logp * n, steps=logp, messages=2 * logp)
    if operation == "allgather":
        return Features(bytes=(p - 1) * n, steps=logp, messages=logp)
    if operation == "alltoall":
        return Features(bytes=(p - 1) * n / p, steps=p - 1, messages=2 * (p - 1))
    raise ValueError(f"unknown MPI operation {operation!r}")


class Metrics(Frozen):
    """Prediction error and ordering fidelity on one set of held-out records."""

    observations: int
    mape: float
    median_ape: float
    log_rmse: float
    worst_ratio: float
    spearman: float
    kendall: float


class ModelFit(Frozen):
    """One model's coefficients and held-out errors, overall and per operation."""

    name: str
    coefficients: dict[str, float]
    overall: Metrics
    by_operation: dict[str, Metrics]
    predictions: dict[str, float]


class FitArguments(Frozen):
    test_ranks: list[int]
    test_operations: list[str]


class FitDocument(Frozen):
    format: Literal[2]
    kind: Literal["fitted"]
    created_utc: datetime
    host: str
    ranks: list[int]
    sources: list[str]
    arguments: FitArguments
    models: list[ModelFit]


class SourcedRecord(MicrobenchmarkRecord):
    """A measured record and the file it came from."""

    source: str

    @property
    def key(self) -> str:
        """Unique over merged runs, also when their files share a name."""
        return f"{self.source}:{self.operation}:P{self.ranks}:{self.message_bytes}:{self.role}"


def relative_metrics(measured: np.ndarray, predicted: np.ndarray) -> tuple[float, float, float]:
    """Mean and median absolute percentage error, and RMSE of the log ratio."""
    if measured.size == 0:
        return math.nan, math.nan, math.nan
    relative = np.abs(predicted - measured) / measured
    log_error = np.log(np.maximum(predicted, np.finfo(float).tiny) / measured)
    return float(relative.mean()), float(np.median(relative)), float(np.sqrt(np.mean(log_error**2)))


def average_ranks(values: np.ndarray) -> np.ndarray:
    """Ranks with ties receiving their average rank (the definition Spearman's rho needs)."""
    order = np.argsort(values, kind="stable")
    ranks = np.empty(values.size, dtype=float)
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2 + 1
        start = end
    return ranks


def correlation(left: np.ndarray, right: np.ndarray) -> float:
    if left.size < 2 or np.ptp(left) == 0 or np.ptp(right) == 0:
        return math.nan
    return float(np.corrcoef(left, right)[0, 1])


def spearman(measured: np.ndarray, predicted: np.ndarray) -> float:
    """Spearman rank correlation, with average ranks for ties."""
    return correlation(average_ranks(measured), average_ranks(predicted))


def kendall_tau_b(measured: np.ndarray, predicted: np.ndarray) -> float:
    """Kendall's tau-b, including the tie corrections that the naive tau omits."""
    n = measured.size
    concordant = discordant = ties_measured = ties_predicted = 0
    for i, j in combinations(range(n), 2):
        dm = measured[i] - measured[j]
        dp = predicted[i] - predicted[j]
        if dm == 0 and dp == 0:
            ties_measured += 1
            ties_predicted += 1
        elif dm == 0:
            ties_measured += 1
        elif dp == 0:
            ties_predicted += 1
        elif dm * dp > 0:
            concordant += 1
        else:
            discordant += 1
    denominator = math.sqrt((concordant + discordant + ties_measured) * (concordant + discordant + ties_predicted))
    return (concordant - discordant) / denominator if denominator else math.nan


def metrics(measured: np.ndarray, predicted: np.ndarray) -> Metrics:
    mape, median_ape, log_rmse = relative_metrics(measured, predicted)
    if not bool(np.all(predicted > 0)):
        worst = math.inf
    else:
        worst = float(np.max(np.maximum(predicted / measured, measured / predicted)))
    return Metrics(
        observations=int(measured.size),
        mape=mape,
        median_ape=median_ape,
        log_rmse=log_rmse,
        worst_ratio=worst,
        spearman=spearman(measured, predicted),
        kendall=kendall_tau_b(measured, predicted),
    )


def weighted_least_squares(design: np.ndarray, times: np.ndarray) -> np.ndarray:
    weights = 1.0 / times if RELATIVE_WEIGHTS else np.ones_like(times)
    weighted = design * weights[:, None]
    target = times * weights
    coefficients, *_ = np.linalg.lstsq(weighted, target, rcond=None)
    return coefficients


def nonnegative_fit(design: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Least squares with nonnegative coefficients, by enumerating the active feature subsets."""
    best_loss = math.inf
    best = np.zeros(design.shape[1])
    for size in range(design.shape[1] + 1):
        for active in combinations(range(design.shape[1]), size):
            coefficients = np.zeros(design.shape[1])
            if active:
                candidate = weighted_least_squares(design[:, active], times)
                if np.any(candidate < -1e-12):
                    continue
                coefficients[list(active)] = np.maximum(candidate, 0.0)
            predicted = design @ coefficients
            relative_error = (predicted - times) / times
            loss = float(relative_error @ relative_error)
            if loss < best_loss:
                best_loss, best = loss, coefficients
    return best


def design_matrix(records: list[SourcedRecord], model: str) -> np.ndarray:
    rows = []
    for record in records:
        count = float(record.message_bytes)
        rank_count = int(record.ranks)
        feature = features(record.operation, int(count), rank_count)
        if model == "bytes":
            rows.append([feature.bytes])
        elif model == "hockney-global":
            rows.append([1.0, feature.bytes])
        elif model == "postal":
            rows.append([feature.steps, feature.bytes])
        elif model == "logp":
            rows.append([feature.steps, feature.messages, feature.bytes])
        elif model == "hockney-per-op":
            rows.append([1.0, feature.bytes])
        else:
            raise ValueError(f"unknown model {model!r}")
    return np.asarray(rows, dtype=float)


def coefficient_names(model: str) -> tuple[str, ...]:
    return {
        "bytes": ("G",),
        "hockney-global": ("L", "G"),
        "hockney-per-op": ("L", "G"),
        "postal": ("L", "G"),
        "logp": ("L", "o", "G"),
    }[model]


def predicted_times(
    records: list[SourcedRecord], model: str, group_fits: dict[str, np.ndarray], global_fit: np.ndarray
) -> np.ndarray:
    predictions = []
    for record in records:
        feature = features(record.operation, int(record.message_bytes), int(record.ranks))
        if model == "bytes":
            predictions.append(global_fit[0] * feature.bytes)
        elif model == "hockney-global":
            predictions.append(global_fit[0] + global_fit[1] * feature.bytes)
        elif model == "postal":
            predictions.append(global_fit[0] * feature.steps + global_fit[1] * feature.bytes)
        elif model == "logp":
            predictions.append(
                global_fit[0] * feature.steps + global_fit[1] * feature.messages + global_fit[2] * feature.bytes
            )
        elif model == "hockney-per-op":
            coefficients = group_fits[record.operation]
            predictions.append(coefficients[0] + coefficients[1] * feature.bytes)
        else:
            raise ValueError(f"unknown model {model!r}")
    return np.maximum(np.asarray(predictions, dtype=float), 0.0)


def fit_model(train: list[SourcedRecord], test: list[SourcedRecord], model: str) -> ModelFit:
    times = np.asarray([record.time_seconds for record in train], dtype=float)
    global_fit = np.zeros(len(coefficient_names(model)))
    group_fits: dict[str, np.ndarray] = {}
    if model == "hockney-per-op":
        for operation in sorted({record.operation for record in train}):
            subset = [record for record in train if record.operation == operation]
            group_fits[operation] = nonnegative_fit(
                design_matrix(subset, model), np.asarray([record.time_seconds for record in subset], dtype=float)
            )
        missing = sorted({record.operation for record in test} - set(group_fits))
        if missing:
            raise ValueError(f"test operations {missing} have no training records")
    else:
        global_fit = nonnegative_fit(design_matrix(train, model), times)

    measured = np.asarray([record.time_seconds for record in test], dtype=float)
    predicted = predicted_times(test, model, group_fits, global_fit)
    prediction_keys = {record.key: float(value) for record, value in zip(test, predicted, strict=True)}
    by_operation: dict[str, Metrics] = {}
    for operation in sorted({record.operation for record in test}):
        indices = [index for index, record in enumerate(test) if record.operation == operation]
        by_operation[operation] = metrics(measured[indices], predicted[indices])

    if model == "hockney-per-op":
        coefficients = {
            f"{operation}.{name}": float(value)
            for operation, fit in sorted(group_fits.items())
            for name, value in zip(coefficient_names(model), fit, strict=True)
        }
    else:
        coefficients = {name: float(value) for name, value in zip(coefficient_names(model), global_fit, strict=True)}
    return ModelFit(
        name=model,
        coefficients=coefficients,
        overall=metrics(measured, predicted),
        by_operation=by_operation,
        predictions=prediction_keys,
    )


def evaluate(
    records: list[SourcedRecord], test_ranks: Sequence[int] = (), test_operations: Sequence[str] = ()
) -> list[ModelFit]:
    """Fit every model on ``train`` records and score it on ``test`` records.

    A per-operation fit cannot predict an operation with no training records, so it is omitted when an
    operation is held out entirely.
    """
    records = select(records, test_ranks, test_operations)
    train = [record for record in records if record.role == "train"]
    test = [record for record in records if record.role == "test"]
    if not train or not test:
        raise ValueError("evaluate needs both train and test records")
    if any(record.time_seconds <= 0 for record in train + test):
        raise ValueError("every measured time must be positive")
    trained = {record.operation for record in train}
    tested = {record.operation for record in test}
    models = [model for model in MODEL_NAMES if model != "hockney-per-op" or tested <= trained]
    return [fit_model(train, test, model) for model in models]


def load_records(paths: Sequence[pathlib.Path]) -> list[SourcedRecord]:
    """Merge the measurement documents of several runs, tagging each record by its source."""
    return [
        SourcedRecord(**record.model_dump(), source=str(path))
        for path in paths
        for record in MicrobenchmarkDocument.model_validate_json(path.read_text()).records
    ]


def select(
    records: list[SourcedRecord], test_ranks: Sequence[int] = (), test_operations: Sequence[str] = ()
) -> list[SourcedRecord]:
    """``records`` with held-out ranks or operations relabelled as test, everything else as train.

    Ranks and operations keep the roles the benchmark recorded unless a hold-out is requested; a rank
    hold-out then promotes the other ranks' original test sizes into training, which rank
    extrapolation needs.
    """
    if not test_ranks and not test_operations:
        return list(records)
    held_out_ranks, held_out_operations = set(test_ranks), set(test_operations)
    return [
        record.model_copy(
            update={
                "role": "test" if record.ranks in held_out_ranks or record.operation in held_out_operations else "train"
            }
        )
        for record in records
    ]


def markdown(fits: list[ModelFit], records: list[SourcedRecord]) -> str:
    """A paper-ready table of held-out error and a per-operation breakdown."""
    test = [record for record in records if record.role == "test"]
    ranks = sorted({record.ranks for record in test})
    operations = sorted({record.operation for record in test})
    lines = [
        f"Held-out prediction on {len(test)} records, ranks {', '.join(map(str, ranks))}.",
        "",
        "| model | MAPE | median APE | log RMSE | worst ratio | Spearman | Kendall tau-b | parameters |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for fit in fits:
        overall = fit.overall
        parameters = ", ".join(f"{name}={value:.4g}" for name, value in fit.coefficients.items())
        lines.append(
            f"| {fit.name} | {overall.mape:.1%} | {overall.median_ape:.1%} | {overall.log_rmse:.3f} | "
            f"{overall.worst_ratio:.2f}x | {overall.spearman:.3f} | {overall.kendall:.3f} | {parameters} |"
        )
    lines += ["", "| operation | " + " | ".join(fit.name for fit in fits) + " |"]
    lines.append("|---|" + "---:|" * len(fits))
    for operation in operations:
        lines.append(f"| {operation} | " + " | ".join(f"{fit.by_operation[operation].mape:.1%}" for fit in fits) + " |")
    lines += [
        "",
        "Each operation column is MAPE on that operation's held-out records, not a refit.",
        "The per-operation rows show whether a global algorithm-aware model transfers across MPI operations.",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("measurements", nargs="+", type=pathlib.Path, help="JSON written by mpi_microbenchmarks.py")
    parser.add_argument("--out", type=pathlib.Path, help="write the full fits and predictions here as JSON")
    parser.add_argument("--test-ranks", nargs="+", type=int, default=(), help="hold out these rank counts")
    parser.add_argument(
        "--test-operations", nargs="+", default=(), help="hold out these operations (global models only)"
    )
    args = parser.parse_args()
    records = load_records(args.measurements)
    fits = evaluate(records, args.test_ranks, args.test_operations)
    report = markdown(fits, records)
    print(report)
    if args.out is not None:
        document = FitDocument(
            format=2,
            kind="fitted",
            created_utc=datetime.now(UTC),
            host=socket.gethostname(),
            ranks=sorted({record.ranks for record in records}),
            sources=[str(path) for path in args.measurements],
            arguments=FitArguments(test_ranks=list(args.test_ranks), test_operations=list(args.test_operations)),
            models=fits,
        )
        args.out.write_text(document.model_dump_json(indent=1) + "\n")


if __name__ == "__main__":
    main()
