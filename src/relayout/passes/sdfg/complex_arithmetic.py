# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Complex arithmetic of a Python tasklet written as real arithmetic on real and imaginary parts.

A complex value is a pair of real expressions, either one absent where it is zero (a real operand has no
imaginary part, ``1j`` no real one). Every complex result of an operation is stored in temporaries, so an
operand is never computed twice. Each real operation then has real operands only, which a precision pass
types one by one (FP-Arena's narrowest type holding both operands).
"""

import ast
from collections.abc import Collection, Mapping
from dataclasses import dataclass

from relayout.passes.sdfg.common import LayoutError

__all__ = ["lower_complex", "raise_complex"]

#: Casts to a complex type: one argument is the value, two are its real and imaginary part.
COMPLEX_CASTS = frozenset(
    f"{prefix}{name}"
    for prefix in ("", "dace.", "np.", "numpy.")
    for name in ("complex", "complex64", "complex128")
    if not (prefix in ("np.", "numpy.") and name == "complex")
)

#: Calls of one complex argument that give its real part, its imaginary part, its magnitude and its exponential.
REALS = frozenset({"real", "np.real", "numpy.real"})
IMAGS = frozenset({"imag", "np.imag", "numpy.imag"})
ABSOLUTES = frozenset({"abs", "Abs", "np.abs", "np.absolute", "numpy.abs", "numpy.absolute"})
EXPONENTIALS = frozenset({"exp", "np.exp", "numpy.exp", "cmath.exp"})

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
            read = ast.Name(node.target.id) if isinstance(node.target, ast.Name) else node.target
            node = ast.Assign([node.target], ast.BinOp(read, node.op, node.value), lineno=0)
        if not isinstance(node, ast.Assign) or len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            if self.touches(node):
                raise LayoutError(f"a complex value reaches {ast.unparse(node)!r}, which is no assignment to a name")
            self.body.append(node)
            return
        target = node.targets[0].id
        value = self.expression(node.value)
        if target in self.outputs:
            value = self.before_assigning(target, value)
            for k, part in enumerate((value.re, value.im)):
                self.body.append(ast.Assign([ast.Name(part_name(target, k), ast.Store())], part or zero(), lineno=0))
            self.env[target] = Pair(ast.Name(part_name(target, 0)), ast.Name(part_name(target, 1)))
        elif value.im is not None or target in self.env:
            value = self.before_assigning(target, value)
            stored = []
            for k, part in enumerate((value.re, value.im)):
                name = part_name(target, k)
                self.body.append(ast.Assign([ast.Name(name, ast.Store())], part or zero(), lineno=0))
                stored.append(ast.Name(name))
            self.env[target] = Pair(stored[0], stored[1])
        else:
            self.body.append(ast.Assign([ast.Name(target, ast.Store())], value.re or zero(), lineno=0))

    def before_assigning(self, target: str, value: Pair) -> Pair:
        """``value`` with its imaginary part computed ahead of the two assignments to ``target``, when it reads the
        real part that the first of them overwrites."""
        overwritten = part_name(target, 0)
        if value.im is None or not any(isinstance(n, ast.Name) and n.id == overwritten for n in ast.walk(value.im)):
            return value
        name = part_name(f"__z{self.count}", 1)
        self.count += 1
        self.body.append(ast.Assign([ast.Name(name, ast.Store())], value.im, lineno=0))
        return Pair(value.re, ast.Name(name))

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
        if name in REALS | IMAGS and len(node.args) == 1:
            value = self.expression(node.args[0])
            return Pair((value.re if name in REALS else value.im) or zero(), None)
        if name in EXPONENTIALS and len(node.args) == 1:
            value = self.temporary(self.expression(node.args[0]))
            if value.im is None:
                return Pair(ast.Call(node.func, [value.re or zero()], []), None)
            scale = self.temporary(Pair(ast.Call(ast.Name("exp"), [value.re or zero()], []), None)).re
            cosine = ast.Call(ast.Name("cos"), [value.im], [])
            sine = ast.Call(ast.Name("sin"), [value.im], [])
            return self.temporary(Pair(binary(scale, ast.Mult(), cosine), binary(scale, ast.Mult(), sine)))
        if name in ABSOLUTES and len(node.args) == 1:
            value = self.temporary(self.expression(node.args[0]))
            if value.im is None:
                return Pair(ast.Call(ast.Name("abs"), [value.re or zero()], []), None)
            square = binary(binary(value.re, ast.Mult(), value.re), ast.Add(), binary(value.im, ast.Mult(), value.im))
            return Pair(ast.Call(ast.Name("sqrt"), [square or zero()], []), None)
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


#: Casts that build a complex value from its real and imaginary part (``zip_complex`` writes them).
BUILDERS = frozenset({"dace.complex64", "dace.complex128"})


class Part(ast.expr):
    """Part ``k`` (0 real, 1 imaginary) of the complex name ``name``: a leaf of a real expression tree."""

    _fields = ("name", "k")

    def __init__(self, name: str, k: int) -> None:
        super().__init__()
        self.name = name
        self.k = k


class Expand(ast.NodeTransformer):
    """Each name read as its :class:`Part` (``parts``) or its definition (``locals``)."""

    def __init__(self, parts: Mapping[str, "Part"], definitions: Mapping[str, ast.expr]) -> None:
        self.parts = parts
        self.definitions = definitions

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id in self.parts:
            return self.parts[node.id]
        return self.definitions.get(node.id, node)


class Raising:
    """Real arithmetic recognized as complex: each real local expanded into an expression tree over the
    parts of the complex names (:class:`Part` leaves), and the pair of trees a builder joins matched
    against the real forms :class:`Lowering` gives each complex operation."""

    def __init__(self) -> None:
        self.parts: dict[str, Part] = {}
        self.locals: dict[str, ast.expr] = {}

    def tree(self, node: ast.expr) -> ast.expr:
        """``node`` with every real local replaced by its definition and every part read as its :class:`Part`."""

        result: ast.expr = Expand(self.parts, self.locals).visit(ast.parse(ast.unparse(node), mode="eval").body)
        return result

    def match(self, re: ast.expr | None, im: ast.expr | None) -> ast.expr | None:
        """The complex expression whose real form is ``(re, im)`` (None: zero), or None when there is none."""
        if im is None or is_zero(im):
            return None if re is None or has_part(re) else re
        if re is None or is_zero(re):
            return None
        whole = atom(re, 0)
        if whole is not None and atom(im, 1) == whole:
            return ast.Name(whole)
        if isinstance(re, ast.UnaryOp) and isinstance(re.op, ast.USub):
            if isinstance(im, ast.UnaryOp) and isinstance(im.op, ast.USub):
                inner = self.match(re.operand, im.operand)
                return None if inner is None else ast.UnaryOp(ast.USub(), inner)
            inner = self.match(re.operand, negated(im))
            return None if inner is None else ast.UnaryOp(ast.USub(), inner)
        if isinstance(im, ast.UnaryOp) and isinstance(im.op, ast.USub):
            inner = self.match(re, im.operand)
            return None if inner is None else ast.Call(ast.Name("conj"), [inner], [])
        if isinstance(re, ast.BinOp) and isinstance(im, ast.BinOp):
            matched = self.binary(re, im)
            if matched is not None:
                return matched
        return self.real_term(re, im)

    def real_term(self, re: ast.expr, im: ast.expr) -> ast.expr | None:
        """``z + r``, ``r + z`` or ``z - r`` from ``re = zr + r`` (or ``r + zr``, ``zr - r``) and ``im = zi``: ``r``
        is real, its parts of complex names read through ``real`` and ``imag``."""
        if not (isinstance(re, ast.BinOp) and isinstance(re.op, (ast.Add, ast.Sub))):
            return None
        inner = self.match(re.left, im)
        if inner is not None:
            return ast.BinOp(inner, re.op, re.right)
        if isinstance(re.op, ast.Add):
            inner = self.match(re.right, im)
            if inner is not None:
                return ast.BinOp(re.left, ast.Add(), inner)
        return None

    def binary(self, re: ast.BinOp, im: ast.BinOp) -> ast.expr | None:
        if isinstance(re.op, (ast.Add, ast.Sub)) and type(re.op) is type(im.op):
            product = self.product(re, im) if isinstance(re.op, ast.Sub) and isinstance(im.op, ast.Add) else None
            if product is not None:
                return product
            for left, right in (
                ((im.left, im.right), (im.right, im.left)) if isinstance(re.op, ast.Add) else ((im.left, im.right),)
            ):
                a, b = self.match(re.left, left), self.match(re.right, right)
                if a is not None and b is not None:
                    return ast.BinOp(a, re.op, b)
        if isinstance(re.op, ast.Sub) and isinstance(im.op, ast.Add):
            return self.product(re, im)
        if isinstance(re.op, (ast.Mult, ast.Div)) and type(re.op) is type(im.op) and same(re.right, im.right):
            if not has_part(re.right):
                inner = self.match(re.left, im.left)
                return None if inner is None else ast.BinOp(inner, re.op, re.right)
            if isinstance(re.op, ast.Div):
                return self.quotient(re, im)
        return None

    def quotient(self, re: ast.BinOp, im: ast.BinOp) -> ast.expr | None:
        """``x / y`` from ``re = (xr yr + xi yi) / d`` and ``im = (xi yr - xr yi) / d`` with ``d = yr yr + yi yi``."""
        d, top, bottom = re.right, re.left, im.left
        if not (isinstance(d, ast.BinOp) and isinstance(d.op, ast.Add)):
            return None
        if not (isinstance(top, ast.BinOp) and isinstance(top.op, ast.Add)):
            return None
        if not (isinstance(bottom, ast.BinOp) and isinstance(bottom.op, ast.Sub)):
            return None
        for yr, yi in ((d.left, d.right), (d.right, d.left)):
            if not (isinstance(yr, ast.BinOp) and isinstance(yi, ast.BinOp) and same(yr.left, yr.right)):
                continue
            if not same(yi.left, yi.right):
                continue
            yr, yi = yr.left, yi.left
            for first, second in ((top.left, top.right), (top.right, top.left)):
                for xr in (first.left, first.right) if isinstance(first, ast.BinOp) else ():
                    xi = (
                        next((t for t in (second.left, second.right) if not same(t, yi)), None)
                        if isinstance(second, ast.BinOp)
                        else None
                    )
                    if xi is None or not (same_product(first, xr, yr) and same_product(second, xi, yi)):
                        continue
                    if same_product(bottom.left, xi, yr) and same_product(bottom.right, xr, yi):
                        x, y = self.match(xr, xi), self.match(yr, yi)
                        if x is not None and y is not None:
                            return ast.BinOp(x, ast.Div(), y)
        return None

    def product(self, re: ast.BinOp, im: ast.BinOp) -> ast.expr | None:
        """``x y`` from ``re = xr yr - xi yi`` and ``im = xr yi + xi yr`` (the terms of ``im`` in either order)."""
        terms = [re.left, re.right, im.left, im.right]
        if not all(isinstance(t, ast.BinOp) and isinstance(t.op, ast.Mult) for t in terms):
            return None
        rr, ii, a, b = (t for t in terms if isinstance(t, ast.BinOp))
        for ri, ir in ((a, b), (b, a)):
            for xr, yr in ((rr.left, rr.right), (rr.right, rr.left)):
                for xi, yi in ((ii.left, ii.right), (ii.right, ii.left)):
                    if same_product(ri, xr, yi) and same_product(ir, xi, yr):
                        x, y = self.match(xr, xi), self.match(yr, yi)
                        if x is not None and y is not None:
                            return ast.BinOp(x, ast.Mult(), y)
        return None


def call_name(node: ast.expr) -> str:
    return ast.unparse(node.func) if isinstance(node, ast.Call) else ""


def is_zero(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and node.value == 0


def atom(node: ast.expr, k: int) -> str | None:
    """The complex name whose part ``k`` ``node`` is, else None."""
    if isinstance(node, Part) and node.k == k:
        return node.name
    return None


def has_part(node: ast.expr) -> bool:
    return any(isinstance(n, Part) for n in ast.walk(node))


def negated(node: ast.expr) -> ast.expr:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return node.operand
    return ast.UnaryOp(ast.USub(), node)


def same(a: ast.expr, b: ast.expr) -> bool:
    return ast.dump(a) == ast.dump(b)


def same_product(term: ast.expr, x: ast.expr, y: ast.expr) -> bool:
    """Whether ``term`` is ``x * y`` in either order."""
    if not (isinstance(term, ast.BinOp) and isinstance(term.op, ast.Mult)):
        return False
    return (same(term.left, x) and same(term.right, y)) or (same(term.left, y) and same(term.right, x))


def with_parts(node: ast.expr) -> ast.expr:
    """A matched expression with its remaining :class:`Part` leaves read through ``real`` and ``imag``."""

    class Read(ast.NodeTransformer):
        def generic_visit(self, node: ast.AST) -> ast.AST:
            if isinstance(node, Part):
                return ast.Call(ast.Name(("real", "imag")[node.k]), [ast.Name(node.name)], [])
            return super().generic_visit(node)

    result: ast.expr = Read().visit(node)
    return result


def raise_complex(code: str, real_outputs: Collection[str] = ()) -> str:
    """``code`` with its complex arithmetic recognized: when every statement either reads a part of a complex
    name (``x = real(z)``, ``y = imag(z)``), defines a real local, or builds a complex output from two real
    values (``c = dace.complex128(r, i)``), and each built pair is the real form of a complex expression
    (:func:`lower_complex`), the code becomes one complex assignment per output (and one per real output in
    ``real_outputs``). Otherwise ``code`` unchanged: the real form computes the same."""
    raising = Raising()
    outputs: list[tuple[str, ast.expr]] = []
    body = ast.parse(code).body
    stored = [n.id for s in body for n in ast.walk(s) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]
    if len(set(stored)) != len(stored):  # a name assigned twice has no one definition to expand
        return code
    for statement in body:
        if not (
            isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
        ):
            return code
        target, value = statement.targets[0].id, statement.value
        call = call_name(value)
        arguments = value.args if isinstance(value, ast.Call) else []
        # A part of a value the tasklet computes itself stays: the raised code keeps no local to name
        if call in ("real", "imag") and len(arguments) == 1 and isinstance(arguments[0], ast.Name):
            if arguments[0].id in stored:
                return code
            raising.parts[target] = Part(arguments[0].id, 0 if call == "real" else 1)
        elif isinstance(value, ast.Call) and call in BUILDERS and len(arguments) == 2:
            re, im = (raising.tree(a) for a in arguments)
            matched = raising.match(re, im)
            if matched is None:
                return code
            outputs.append((target, ast.Call(value.func, [with_parts(matched)], [])))
        elif target in real_outputs:
            outputs.append((target, with_parts(raising.tree(value))))
        else:
            raising.locals[target] = raising.tree(value)
    if not any(call_name(value) in BUILDERS for _, value in outputs):
        return code
    raised: list[ast.stmt] = [ast.Assign([ast.Name(target, ast.Store())], value, lineno=0) for target, value in outputs]
    return ast.unparse(ast.fix_missing_locations(ast.Module(raised, type_ignores=[])))
