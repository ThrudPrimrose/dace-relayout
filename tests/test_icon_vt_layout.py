# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The ICON layout bookkeeping and argument construction, without building an SDFG."""

import importlib.util
import pathlib

import numpy as np
import pytest

ICON = pathlib.Path(__file__).parents[1] / "examples" / "initial_experiments" / "icon_vt_layout_precision.py"


def icon():
    """The experiment script as a module: examples/ is not an importable package."""
    spec = importlib.util.spec_from_file_location("icon_vt_layout_precision", ICON)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_each_configuration_permutes_exactly_the_documented_fields() -> None:
    module = icon()
    assert module.order_of("klon") == {field: ("i0", "i1", "i2") for field in module.FIELDS}
    assert module.order_of("klev") == {field: ("i0", "i2", "i1") for field in module.FIELDS}
    assert module.order_of("vn-klev") == {
        field: ("i0", "i2", "i1") if field == "vn" else ("i0", "i1", "i2") for field in module.FIELDS
    }
    with pytest.raises(ValueError, match="unknown configuration"):
        module.order_of("klevish")


def test_a_laid_out_argument_is_a_contiguous_copy_in_the_requested_shape() -> None:
    module = icon()
    inputs = module.icon_one_loop.make_inputs(nb=2, nlev=3, nproma=5)
    for config in module.CONFIGS:
        lowered = module.arguments(config, "fp64", inputs, 2, 3, 5)
        for field, logical in inputs.items():
            argument = lowered[field]
            permutation = module.permutation_of(config, field)
            assert argument.flags.c_contiguous
            assert argument.base is None
            assert list(argument.shape) == module.physical_shape(config, field, 2, 3, 5)
            np.testing.assert_array_equal(argument.transpose(np.argsort(permutation)), logical)


def test_max_error_undoes_the_storage_permutation() -> None:
    module = icon()
    inputs = module.icon_one_loop.make_inputs(nb=2, nlev=3, nproma=5)
    expected = module.icon_one_loop.oracle(inputs["vn"], inputs["wgtfac_e"], inputs["vt"])
    for config in module.CONFIGS:
        lowered = module.arguments(config, "fp64", inputs, 2, 3, 5)
        for field in ("vn_ie", "zkh"):
            permutation = module.permutation_of(config, field)
            lowered[field][...] = expected[field].transpose(permutation)
            assert module.max_error(lowered[field], config, field, expected[field]) == 0.0
