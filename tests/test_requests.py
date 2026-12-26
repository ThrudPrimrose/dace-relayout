# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The JSON form of a request: one object per operation, mapped one to one onto the operation classes,
its refusals, and the JSON Schema generated from the registry."""

from collections.abc import Mapping

import pytest

from relayout.ops import OPERATIONS, ArraySpec, Block, Cast, Distribute, Precision, Requests, Scheme, Startup
from relayout.requests import operation_json, parse_operation, parse_requests, requests_json, requests_schema

REQUEST = {
    "startup": {"load": ["openblas"], "grid": ["P"]},
    "operations": [
        {"action": "cast", "array": "A", "to": "fp32"},
        {"action": "unzip", "array": "Z", "into": ["Z_re", "Z_im"]},
        {"action": "zip", "arrays": ["Z_im", "B"], "into": "W"},
        {"action": "block", "array": "A", "digit": "i0", "factor": "32*P0", "into": ["i0", "c"]},
        {"action": "block", "array": "A", "digit": "c", "factor": 32, "into": ["r", "b"]},
        {"action": "distribute", "array": "A", "grid_dim": 0, "digit": "r"},
        {"action": "distribute", "array": "W", "grid_dim": 0, "dim": 0, "scheme": "block"},
        {"action": "replicate", "array": "x"},
        {"action": "place", "array": "A", "on": "device"},
        {"action": "format", "array": "M", "to": "csr"},
    ],
}

#: One sample per action, so every registered operation is round-tripped.
SAMPLES = {
    "cast": {"action": "cast", "array": "A", "to": "bf16"},
    "format": {"action": "format", "array": "M", "to": "bsr:4"},
    "zip": {"action": "zip", "arrays": ["u", "v"], "into": "uv"},
    "unzip": {"action": "unzip", "array": "z", "into": ["re", "im"]},
    "unzip_complex": {"action": "unzip_complex", "arrays": ["z"], "compute": "complex"},
    "zip_complex": {"action": "zip_complex", "arrays": ["z"]},
    "block": {"action": "block", "array": "A", "digit": "i0", "factor": "2*P0", "into": ["o", "f"]},
    "unblock": {"action": "unblock", "array": "A", "digits": ["o", "f"], "factor": 2, "into": "i0"},
    "split": {"action": "split", "array": "A", "digit": "i0", "parts": "P0", "into": ["r", "l"]},
    "unsplit": {"action": "unsplit", "array": "A", "digits": ["r", "l"], "parts": "P0", "into": "i0"},
    "permute": {"action": "permute", "array": "A", "order": ["i1", "i0"]},
    "pad": {"action": "pad", "array": "A", "digit": "i1", "amount": "P0 - 1"},
    "unpad": {"action": "unpad", "array": "A", "digit": "i1", "amount": 3},
    "shuffle": {"action": "shuffle", "array": "A", "digits": ["i1"], "f": ["(i1 + 3) % 8"], "f_inv": ["(i1 + 5) % 8"]},
    "linear_shuffle": {
        "action": "linear_shuffle",
        "array": "A",
        "digits": ["i0", "i1"],
        "bits": [1, 1],
        "matrix": [[1, 0], [1, 1]],
    },
    "distribute": {
        "action": "distribute",
        "array": "A",
        "grid_dim": 0,
        "dim": 1,
        "scheme": "block_cyclic",
        "block_size": 8,
    },
    "replicate": {"action": "replicate", "array": "x"},
    "place": {"action": "place", "array": "A", "on": "host"},
}


def test_a_request_is_its_operation_classes() -> None:
    requests = parse_requests(REQUEST)
    assert requests.startup == Startup(("openblas",), ("P",))
    assert requests.operations[0] == Cast("A", Precision.FP32)
    assert requests.operations[3] == Block("A", "i0", "32*P0", ("i0", "c"))
    assert requests.operations[6] == Distribute("W", 0, dim=0, scheme=Scheme.BLOCK)
    assert requests_json(requests) == REQUEST
    assert requests_json(Requests()) == {}
    assert requests_json(parse_requests({"schedule_cleanup": True})) == {"schedule_cleanup": True}


def test_every_registered_action_round_trips_through_json() -> None:
    """Adding an operation is one class: its JSON comes from its fields."""
    assert {action.value for action in OPERATIONS.entries} == set(SAMPLES)
    for raw in SAMPLES.values():
        assert operation_json(parse_operation(raw, "t")) == raw


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ({"action": "bogus"}, r"operations\[0\].action must be one of"),
        ({"action": "cast", "array": "A", "to": "fp42"}, r"operations\[0\]: (?s:.*)\nto\n  Input should be 'fp64'"),
        ({"action": "block", "array": "A", "digit": "P0", "factor": 2, "into": ["a", "b"]}, "other than P, P0"),
        ({"action": "block", "array": "A", "digit": "i0", "factor": 2, "into": ["a"]}, "two digits the cut leaves"),
        (
            {"action": "block", "array": "A", "digit": "i0", "factor": 4, "into": ["a", "b"], "dim": 1},
            r"operations\[0\]: (?s:.*)\ndim\n  Unexpected keyword argument",
        ),
        ({"action": "shuffle", "array": "A", "digits": ["i0"], "f": ["i0 ** 2"], "f_inv": ["i0"]}, "uses Pow"),
        ({"action": "distribute", "array": "A", "grid_dim": 0}, r"operations\[0\]: (?s:.*)name either the digit"),
        ({"action": "zip", "arrays": ["u"], "into": "uv"}, "two or more names"),
        ({"action": "place", "array": "A", "on": "gpu"}, r"\non\n  Input should be 'host' or 'device'"),
    ],
)
def test_a_malformed_operation_is_refused_by_its_entry(raw: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        parse_requests({"operations": [raw]})


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ({"startup": {"grid": []}}, r"startup.grid\n  Tuple should have at least 1 item"),
        ({"startup": {"grid": ["P ** 2"]}}, "uses Pow"),
        ({"startup": {"load": "openblas"}}, r"startup.load\n  Input should be a valid tuple"),
        ({"startup": {"compiler": "gcc"}}, r"startup.compiler\n  Unexpected keyword argument"),
        ({"layout": {}}, r"\nlayout\n  Unexpected keyword argument"),
        ({"operations": {}}, r"\noperations\n  Input should be a valid tuple"),
    ],
)
def test_a_malformed_request_is_refused(raw: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        parse_requests(raw)


def test_the_json_schema_has_one_branch_per_action() -> None:
    schema = requests_schema()
    branches = schema["properties"]["operations"]["items"]["oneOf"]  # type: ignore[index]
    by_action = {branch["properties"]["action"]["const"]: branch for branch in branches}
    assert set(by_action) == set(SAMPLES)
    assert by_action["cast"]["properties"]["to"] == {"$ref": "#/$defs/Precision"}
    assert schema["$defs"]["Precision"]["enum"] == ["fp64", "fp32", "fp16", "bf16", "fp8_e4m3", "fp8_e5m2"]  # type: ignore[index]
    assert by_action["distribute"]["required"] == ["action", "array", "grid_dim"]
    assert by_action["block"]["additionalProperties"] is False


# Reproducer: an int32 pair named x_re, x_im made a default zip_complex fail for every array (0.6.0 review)
def test_a_default_zip_complex_takes_only_the_pairs_a_complex_type_holds() -> None:
    elements = {
        "a_re": "float64",
        "a_im": "float64",
        "n_re": "int32",
        "n_im": "int32",
        "m_re": "float32",
        "m_im": "float64",
    }
    requests = parse_requests({"operations": [{"action": "zip_complex"}]})

    state = requests.run([ArraySpec(name, 1, element=element) for name, element in elements.items()])

    assert set(state.arrays) == {"a", "n_re", "n_im", "m_re", "m_im"}


if __name__ == "__main__":
    test_a_request_is_its_operation_classes()
    test_every_registered_action_round_trips_through_json()
    test_a_malformed_operation_is_refused_by_its_entry({"action": "bogus"}, r"operations\[0\].action must be one of")
    test_a_malformed_request_is_refused({"layout": {}}, r"\nlayout\n  Unexpected keyword argument")
    test_the_json_schema_has_one_branch_per_action()


def refusal(*operations: Mapping[str, object], grid: list[str] | None = None, ranks: int | None = None) -> str:
    """What a request on a 2-d array ``A`` refuses, through the public request interface."""
    raw = {"operations": list(operations)} | ({} if grid is None else {"startup": {"grid": grid}})
    with pytest.raises(ValueError) as refused:
        parse_requests(raw).run([ArraySpec("A", 2)], ranks)
    return str(refused.value)


def block(factor: str, digit: str = "i0") -> dict[str, object]:
    return {"action": "block", "array": "A", "digit": digit, "factor": factor, "into": ["o", "f"]}


def linear_shuffle(digit: str, bits: int = 2) -> dict[str, object]:
    matrix = [[int(row == column) for column in range(bits)] for row in range(bits)]
    return {"action": "linear_shuffle", "array": "A", "digits": [digit], "bits": [bits], "matrix": matrix}


def test_an_array_size_in_a_factor_says_what_to_pass() -> None:
    """Reproducer (never remove): the refusal read "'N' names 'N', which is not bound here ([])"."""
    said = refusal(block("N"))
    assert "operations[0] (block): array 'A': factor 'N' names 'N'" in said and 'as a number such as "4"' in said
    pad = {"action": "pad", "array": "A", "digit": "i0", "amount": "N - 1"}
    assert "array 'A': amount 'N - 1' names 'N'" in refusal(pad)
    assert "grid extents ['P0']" in refusal(block("N"), grid=["P"], ranks=2)
    assert "startup.grid[0]: 'N' names 'N'" in refusal(block("2"), grid=["N"], ranks=2)


def test_a_linear_shuffle_of_a_digit_of_unknown_or_other_extent_says_what_to_block() -> None:
    """Reproducer (never remove): the refusal read "'i0' has extent None, not 2**2"."""
    said = refusal(linear_shuffle("i0"))
    assert "array 'A': the extent of digit 'i0' is not known" in said and "block 'i0' by 4 first" in said
    assert "pass bits 3 for it" in refusal(block("8"), linear_shuffle("f"))
    assert "needs a power of two" in refusal(block("6"), linear_shuffle("f"))


def test_digit_refusals_name_the_array_and_what_to_pass() -> None:
    unblock = {"action": "unblock", "array": "A", "digits": ["o", "f"], "factor": "2", "into": "i0"}
    assert "array 'A': 'f' has extent 4, not the factor 2; pass factor \"4\"" in refusal(block("4"), unblock)
    swapped = unblock | {"digits": ["f", "o"]}
    assert "pass digits as the [coarse, fine] pair" in refusal(block("4"), swapped)
    shuffle = {"action": "shuffle", "array": "A", "digits": ["f"], "f": ["N - 1 - f"], "f_inv": ["N - 1 - f"]}
    assert "array 'A': 'N - 1 - f' names 'N'" in refusal(block("4"), shuffle)
