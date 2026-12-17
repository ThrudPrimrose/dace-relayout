# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Complex arithmetic of a Python tasklet written as real arithmetic on real and imaginary parts.

A complex value is a pair of real expressions, either one absent where it is zero (a real operand has no
imaginary part, ``1j`` no real one). Every complex result of an operation is stored in temporaries, so an
operand is never computed twice. Each real operation then has real operands only, which a precision pass
types one by one (FP-Arena's narrowest type holding both operands).
"""

import ast
from collections.abc import Collection
from dataclasses import dataclass

from relayout.passes.sdfg.common import LayoutError

__all__ = ["lower_complex"]

#: Casts to a complex type: one argument is the value, two are its real and imaginary part.
COMPLEX_CASTS = frozenset(
    f"{prefix}{name}"
    for prefix in ("", "dace.", "np.", "numpy.")
    for name in ("complex", "complex64", "complex128")
    if not (prefix in ("np.", "numpy.") and name == "complex")
)

#: Calls of one complex argument that conjugate it.
CONJUGATES = frozenset({"conj", "conjugate", "np.conj", "numpy.conj", "np.conjugate", "numpy.conjugate"})


@dataclass(frozen=True, slots=True)
class Pair:
    """A complex value: its real and imaginary part, None where the part is zero."""

    re: ast.expr | None
    im: ast.expr | None


def part_name(name: str, k: int) -> str:
    """The name of part ``k`` (0 real, 1 imaginary) of complex ``name``: a connector or a local."""
    return f"{name}__{('re', 'im')[k]}"


def zero() -> ast.expr:
    return ast.Constant(0.0)


def binary(left: ast.expr | None, op: ast.operator, right: ast.expr | None) -> ast.expr | None:
    """``left op right`` for ``+``, ``-`` and ``*`` with None as zero."""
    if isinstance(op, ast.Mult):
        return None if left is None or right is None else ast.BinOp(left, ast.Mult(), right)
    if right is None:
        return left
    if left is None:
        return right if isinstance(op, ast.Add) else ast.UnaryOp(ast.USub(), right)
    return ast.BinOp(left, op, right)


def negate(value: ast.expr | None) -> ast.expr | None:
    return None if value is None else ast.UnaryOp(ast.USub(), value)


class Lowering:
    """The statements of one tasklet, its complex names (inputs, outputs, locals) held as part names."""

    def __init__(self, inputs: Collection[str], outputs: Collection[str]) -> None:
        self.env = {name: Pair(ast.Name(part_name(name, 0)), ast.Name(part_name(name, 1))) for name in inputs}
        self.outputs = set(outputs)
        self.body: list[ast.stmt] = []
        self.count = 0

    def temporary(self, value: Pair) -> Pair:
        """``value`` stored in fresh locals, so a later use reads it instead of computing it again."""
        names = []
        for k, part in enumerate((value.re, value.im)):
            if part is None or isinstance(part, (ast.Name, ast.Constant)):
                names.append(part)
                continue
            name = part_name(f"__z{self.count}", k)
            self.body.append(ast.Assign([ast.Name(name, ast.Store())], part, lineno=0))
            names.append(ast.Name(name))
        self.count += 1
        return Pair(names[0], names[1])

    def statement(self, node: ast.stmt) -> None:
        if isinstance(node, ast.AugAssign):
            target = ast.Name(node.target.id) if isinstance(node.target, ast.Name) else node.target
            node = ast.Assign([node.target], ast.BinOp(target, node.op, node.value), lineno=0)
        if not isinstance(node, ast.Assign) or len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            if self.touches(node):
                raise LayoutError(f"a complex value reaches {ast.unparse(node)!r}, which is no assignment to a name")
            self.body.append(node)
            return
        target = node.targets[0].id
        value = self.expression(node.value)
        if target in self.outputs:
            for k, part in enumerate((value.re, value.im)):
                self.body.append(ast.Assign([ast.Name(part_name(target, k), ast.Store())], part or zero(), lineno=0))
            self.env[target] = Pair(ast.Name(part_name(target, 0)), ast.Name(part_name(target, 1)))
        elif value.im is not None or target in self.env:
            stored = []
            for k, part in enumerate((value.re, value.im)):
                name = part_name(target, k)
                self.body.append(ast.Assign([ast.Name(name, ast.Store())], part or zero(), lineno=0))
                stored.append(ast.Name(name))
            self.env[target] = Pair(stored[0], stored[1])
        else:
            self.body.append(ast.Assign([ast.Name(target, ast.Store())], value.re or zero(), lineno=0))

    def touches(self, node: ast.AST) -> bool:
        return any(isinstance(n, ast.Name) and (n.id in self.env or n.id in self.outputs) for n in ast.walk(node))

    def expression(self, node: ast.expr) -> Pair:
        if isinstance(node, ast.Name):
            return self.env.get(node.id, Pair(node, None))
        if isinstance(node, ast.Constant):
            if isinstance(node.value, complex):
                re, im = node.value.real, node.value.imag
                return Pair(ast.Constant(re) if re else None, ast.Constant(im) if im else None)
            return Pair(node, None)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = self.expression(node.operand)
            if isinstance(node.op, ast.UAdd):
                return value
            return Pair(negate(value.re), negate(value.im))
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            return self.operation(node)
        if isinstance(node, ast.Attribute) and node.attr in ("real", "imag"):
            value = self.expression(node.value)
            part = value.re if node.attr == "real" else value.im
            return Pair(part or zero(), None)
        if isinstance(node, ast.Call):
            return self.call(node)
        if self.touches(node):
            raise LayoutError(f"no real form of the complex expression {ast.unparse(node)!r}")
        return Pair(node, None)

    def operation(self, node: ast.BinOp) -> Pair:
        left, right = self.expression(node.left), self.expression(node.right)
        if left.im is None and right.im is None:
            return Pair(ast.BinOp(left.re or zero(), node.op, right.re or zero()), None)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            return self.temporary(Pair(binary(left.re, node.op, right.re), binary(left.im, node.op, right.im)))
        if isinstance(node.op, ast.Mult):
            re = binary(binary(left.re, ast.Mult(), right.re), ast.Sub(), binary(left.im, ast.Mult(), right.im))
            im = binary(binary(left.re, ast.Mult(), right.im), ast.Add(), binary(left.im, ast.Mult(), right.re))
            return self.temporary(Pair(re, im))
        if right.im is None:  # complex over real
            divisor = right.re or zero()
            return self.temporary(
                Pair(
                    None if left.re is None else ast.BinOp(left.re, ast.Div(), divisor),
                    None if left.im is None else ast.BinOp(left.im, ast.Div(), divisor),
                )
            )
        right = self.temporary(right)
        square = binary(binary(right.re, ast.Mult(), right.re), ast.Add(), binary(right.im, ast.Mult(), right.im))
        denominator = self.temporary(Pair(square, None)).re
        assert denominator is not None
        re = binary(binary(left.re, ast.Mult(), right.re), ast.Add(), binary(left.im, ast.Mult(), right.im))
        im = binary(binary(left.im, ast.Mult(), right.re), ast.Sub(), binary(left.re, ast.Mult(), right.im))
        return self.temporary(
            Pair(
                None if re is None else ast.BinOp(re, ast.Div(), denominator),
                None if im is None else ast.BinOp(im, ast.Div(), denominator),
            )
        )

    def call(self, node: ast.Call) -> Pair:
        name = ast.unparse(node.func)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "conjugate" and not node.args:
            value = self.expression(node.func.value)
            return Pair(value.re, negate(value.im))
        if name in COMPLEX_CASTS and node.args and len(node.args) <= 2 and not node.keywords:
            values = [self.expression(a) for a in node.args]
            if len(values) == 1:
                return values[0]
            if any(v.im is not None for v in values):
                raise LayoutError(f"{ast.unparse(node)!r} builds a complex value from complex parts")
            return Pair(values[0].re, values[1].re)
        if name in CONJUGATES and len(node.args) == 1:
            value = self.expression(node.args[0])
            return Pair(value.re, negate(value.im))
        if name == "abs" and len(node.args) == 1:
            value = self.temporary(self.expression(node.args[0]))
            if value.im is None:
                return Pair(ast.Call(ast.Name("abs"), [value.re or zero()], []), None)
            square = binary(binary(value.re, ast.Mult(), value.re), ast.Add(), binary(value.im, ast.Mult(), value.im))
            return Pair(ast.Call(ast.Name("sqrt"), [square], []), None)
        arguments = [self.expression(a) for a in node.args]
        if any(a.im is not None for a in arguments):
            raise LayoutError(f"no real form of the complex call {ast.unparse(node)!r}")
        return Pair(ast.Call(node.func, [a.re or zero() for a in arguments], node.keywords), None)


def lower_complex(code: str, inputs: Collection[str], outputs: Collection[str]) -> str:
    """``code`` with the complex inputs ``inputs`` read as their parts (``x__re``, ``x__im``) and the complex
    outputs ``outputs`` written as theirs, all complex arithmetic in between real."""
    lowering = Lowering(inputs, outputs)
    for statement in ast.parse(code).body:
        lowering.statement(statement)
    module = ast.Module(lowering.body, type_ignores=[])
    return ast.unparse(ast.fix_missing_locations(module))
