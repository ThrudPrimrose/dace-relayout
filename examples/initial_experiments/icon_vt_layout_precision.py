# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""ICON's velocity tendencies: layout x precision, lowered through FP-Arena.

The kernel is ``corpus/icon_one_loop.py`` (ICON's ``one_loop`` half-level edge nest): a vertical
backward difference of ``vn`` and a level difference of ``vt - wgtfac_e``. ``klon`` is ICON's own
``(nblock, nlev, nproma)`` order; ``klev`` makes each level column contiguous, which the ``jk`` and
``jk - 1`` reads stream. Each layout is combined with fp64, fp32 and fp16; FP-Arena's
``change_and_propagate_fp_types`` lowers the arrays and the arithmetic, and every point is checked
against the numpy oracle before it is timed.

Run:

    python examples/initial_experiments/icon_vt_layout_precision.py --target gpu --out icon_vt.json

``--target cpu`` validates the six points without a GPU (the layout effects are GPU effects; the CPU
timings are only a smoke test). On a GPU the kernel's maps are instrumented with GPU events and the
median of :func:`relayout.search.measure.compute_timer` is reported.
"""

import argparse
import contextlib
import itertools
import json
import pathlib
import socket
import traceback
from datetime import UTC, datetime

import dace
import numpy as np
from dace import symbolic
from dace.transformation.passes.canonicalize.finalize import finalize_for_target, offload_to_gpu
from dace.transformation.passes.canonicalize.pipeline import canonicalize

from relayout.corpus import icon_one_loop
from relayout.ops import Permute, Requests
from relayout.passes.sdfg.apply_requests import apply_requests
from relayout.passes.sdfg.canonicalize_schedule import canonicalize_schedule
from relayout.search.measure import Timing, compute_timer, one_stream

__all__ = ["LAYOUTS", "PRECISIONS", "build", "run"]

#: Storage order of the fields, as relayout digits of ``[NB, NLEV, NPROMA]``.
LAYOUTS = {"klon": ("i0", "i1", "i2"), "klev": ("i0", "i2", "i1")}
#: ``klon``/``klev`` on every field, or ``vn:klev`` alone (the vertical-stride-sensitive field).
CONFIGS = ("klon", "klev", "vn-klev")
PRECISIONS = {"fp64": dace.float64, "fp32": dace.float32, "fp16": dace.float16}
#: Normalized max error each precision is checked to (inputs and arithmetic rounded to it).
TOLERANCE = {"fp64": 1e-12, "fp32": 1e-5, "fp16": 1e-2}

FIELDS = ("vn", "vt", "wgtfac_e", "vn_ie", "zkh")


def order_of(config: str) -> dict[str, tuple[str, ...]]:
    """Every field's storage order for one configuration (``klon`` is the identity)."""
    if config == "klon":
        return {field: LAYOUTS["klon"] for field in FIELDS}
    if config == "klev":
        return {field: LAYOUTS["klev"] for field in FIELDS}
    if config == "vn-klev":
        return {field: LAYOUTS["klev"] if field == "vn" else LAYOUTS["klon"] for field in FIELDS}
    raise ValueError(f"unknown configuration {config!r}")


def sequential_to_parallel(sdfg: dace.SDFG) -> None:
    """The corpus kernel is Sequential so its layout tests stay single-threaded; time it as a GPU map."""
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.MapEntry) and node.map.schedule == dace.ScheduleType.Sequential:
            node.map.schedule = dace.ScheduleType.Default


def build(config: str, precision: str, nblks: int, target: str) -> dace.SDFG:
    """One configuration: layout, FP-Arena precision, and (for ``gpu``) the offload pipeline."""
    sdfg = icon_one_loop.one_loop.to_sdfg(simplify=True)
    sdfg.name = f"icon_vt_{config.replace('-', '_')}_{precision}_{target}"
    orders = order_of(config)
    laid_out = [field for field, order in orders.items() if order != LAYOUTS["klon"]]
    if laid_out:
        requests = Requests(operations=tuple(Permute(field, orders[field]) for field in laid_out))
        apply_requests(sdfg, requests, convert=False)
        canonicalize_schedule(sdfg, set(laid_out))
    if target == "gpu":
        sequential_to_parallel(sdfg)
        sdfg.set_symbol_scale("NB", symbolic.Scale.SMALL)
        sdfg.specialize({"NB": nblks})
        canonicalize(sdfg, validate=True, validate_all=False, target="gpu")
        offload_to_gpu(sdfg)
        finalize_for_target(sdfg, "gpu", validate=True)
    elif target == "cpu":
        sdfg.specialize({"NB": nblks})
    else:
        raise ValueError(f"unknown target {target!r}")
    if precision != "fp64":
        # FP-Arena is an optional group; only a lowered point needs it.
        from fp_arena.transformations import change_and_propagate_fp_types

        lowered = PRECISIONS[precision]
        pins = {
            name: lowered for name, desc in sdfg.arrays.items() if not desc.transient and desc.dtype == dace.float64
        }
        change_and_propagate_fp_types(sdfg, pins, preserve_interface=False)
    sdfg.validate()
    return sdfg


def permutation_of(config: str, field: str) -> tuple[int, ...]:
    """The numpy transpose that maps the field's logical order to its storage order."""
    return tuple(int(digit[1:]) for digit in order_of(config)[field])


def physical_shape(config: str, field: str, nblks: int, nlev: int, nproma: int) -> list[int]:
    """The argument shape of one laid-out field."""
    logical = [nblks, nlev, nproma]
    return [logical[digit] for digit in permutation_of(config, field)]


def arguments(config: str, precision: str, inputs: dict, nblks: int, nlev: int, nproma: int) -> dict:
    """The laid-out input and output buffers of one configuration, in numpy order."""
    numpy_dtype = PRECISIONS[precision].as_numpy_dtype()
    lowered = {}
    for name, value in inputs.items():
        permutation = permutation_of(config, name)
        # DaCe refuses numpy views; an identity permutation still needs a real copy.
        lowered[name] = np.array(value.transpose(permutation), dtype=numpy_dtype, order="C", copy=True)
    for name in ("vn_ie", "zkh"):
        lowered[name] = np.zeros(physical_shape(config, name, nblks, nlev, nproma), dtype=numpy_dtype)
    return lowered


def max_error(output: np.ndarray, config: str, field: str, expected: np.ndarray) -> float:
    """Max absolute difference of a laid-out ``output`` from the logical ``expected``."""
    permutation = permutation_of(config, field)
    logical = output.transpose(np.argsort(permutation))
    return float(np.max(np.abs(logical.astype(np.float64) - expected)))


def run(args: argparse.Namespace) -> list[dict]:
    """Build, check and time every configuration; a failed configuration is a row, not an abort."""
    inputs = icon_one_loop.make_inputs(args.nblks, args.nlev, args.nproma, seed=args.seed)
    expected = icon_one_loop.oracle(inputs["vn"], inputs["wgtfac_e"], inputs["vt"])
    scale = max(float(np.max(np.abs(value))) for value in expected.values())
    rows = []
    for config, precision in itertools.product(args.configs, args.precisions):
        row = {"config": config, "precision": precision, "target": args.target, "correct": False}
        try:
            # GPU events only time every kernel when the SDFG compiles onto one stream.
            context = one_stream() if args.target == "gpu" else contextlib.nullcontext()
            with context:
                sdfg = build(config, precision, args.nblks, args.target)
                layout_args = arguments(config, precision, inputs, args.nblks, args.nlev, args.nproma)

                def call(program: dace.SDFG, values=layout_args) -> None:
                    program(NLEV=args.nlev, NPROMA=args.nproma, **values)

                call(sdfg)
                error = max(
                    max_error(layout_args[field], config, field, expected[field]) / scale for field in ("vn_ie", "zkh")
                )
                row["max_error"] = error
                row["correct"] = bool(error <= TOLERANCE[precision])
                if row["correct"]:
                    timing: Timing = compute_timer(sdfg, call, reps=args.reps, warmup=args.warmup)
                    row["median_seconds"] = timing.median
                    row["samples_seconds"] = list(timing.samples)
                    row["contended"] = timing.contended
        except Exception as failure:  # noqa: BLE001  # one configuration's failure is a result
            traceback.print_exc()
            row["failed"] = f"{type(failure).__name__}: {failure}"
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


def markdown(rows: list[dict]) -> str:
    """A table with each point's time and its speedup over the default fp64 layout."""
    baseline = next(
        (
            row["median_seconds"]
            for row in rows
            if row.get("correct") and row["config"] == "klon" and row["precision"] == "fp64"
        ),
        None,
    )
    lines = [
        "| configuration | precision | median (ms) | vs klon/fp64 | max error (normalized) | checked |",
        "|---|---|---:|---:|---:|---|",
    ]
    for row in rows:
        if "median_seconds" in row:
            elapsed = row["median_seconds"] * 1e3
            speedup = baseline / row["median_seconds"] if baseline else float("nan")
            lines.append(
                f"| {row['config']} | {row['precision']} | {elapsed:.4f} | {speedup:.2f}x | "
                f"{row['max_error']:.2e} | {'yes' if row['correct'] else 'no'} |"
            )
        else:
            lines.append(f"| {row['config']} | {row['precision']} | failed | - | - | no: {row.get('failed', '')} |")
    lines += [
        "",
        (
            "``klon`` is ICON's ``(nblock, nlev, nproma)`` order; ``klev`` makes a level column contiguous. "
            "``vn-klev`` lays out only ``vn``, the field read at both ``jk`` and ``jk - 1``."
        ),
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("icon_vt.json"))
    parser.add_argument("--target", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    parser.add_argument("--precisions", nargs="+", default=list(PRECISIONS), choices=list(PRECISIONS))
    parser.add_argument("--nblks", type=int, default=1)
    parser.add_argument("--nlev", type=int, default=90)
    parser.add_argument("--nproma", type=int, default=20480)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rows = run(args)
    document = {
        "format": 1,
        "kind": "measured",
        "created_utc": datetime.now(UTC).isoformat(),
        "host": socket.gethostname(),
        "ranks": 1,
        "arguments": vars(args) | {"out": str(args.out)},
        "rows": rows,
    }
    args.out.write_text(json.dumps(document, indent=1, default=str) + "\n")
    print(markdown(rows))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
