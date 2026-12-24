"""
Differentiate ``numba.hip`` device functions for AMD GPUs.

``numba.hip`` lowers a device function with llvmlite, as Numba's CPU target
does, and only then hands the IR to ROCm's LLVM. So the IR Enzyme needs is
there for the taking, in the dialect the LLVM 15 tools read, and this module
differentiates the device's own code:

1. ``entry(out, *args)``, which calls the function and stores what it
   returns, compiles as a device function for float64 scalars and 1-D
   float64 arrays. Its module and those of everything it calls are
   numba.hip's, unprocessed.
2. The device library's maths (``NUMBA_HIP__ZL3sind``) is renamed to the libm
   names Enzyme has derivatives for, and the stack address space is taken
   out of the data layout, so that Enzyme's own allocas need no casts.
   LLVM's ``O3`` then runs over the function (:data:`PREPASSES`).
3. A driver states which arguments move, and ``opt -passes=enzyme`` writes
   the sweep. Each higher order is Enzyme again over the order below
   (:func:`numba_enzyme.inkernel.next_level_ir`).
4. The result goes back to the device's conventions: maths to the device
   library, with LLVM's intrinsics for the functions AMD's backend has no
   instruction for; every alloca to address space 5 behind a cast; the data
   layout and the architecture's function attributes restored; definitions
   renamed apart and made internal.
5. The module is serialised as bitcode, which ROCm's newer LLVM upgrades as
   it reads, and added to the code library of the device function that
   calls the sweep. numba.hip links it with the kernel.

A sweep is called ``(out, *args, *directions)`` from device code, and
``jvp(jvp(f))`` composes as it does for the other backends. A sweep is taken
in double precision. A float32 value inside the function keeps its own maths
functions (``sinf``), which go to and from the device library the same way.
"""

from __future__ import annotations

import importlib
import os
import re
import sys
import time
from collections.abc import Callable
from typing import Any

from numba_enzyme import inkernel
from numba_enzyme.inkernel import EnzymeBuildError, Lazy, Shape

_WRAPPER = "NUMBA_HIP__ZL"
"""How numba.hip names a device-library function: this, then its C++ mangling."""

_LIBM = frozenset(
    [
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "atan2",
        "sinh",
        "cosh",
        "tanh",
        "asinh",
        "acosh",
        "atanh",
        "exp",
        "exp2",
        "exp10",
        "expm1",
        "log",
        "log2",
        "log10",
        "log1p",
        "pow",
        "sqrt",
        "cbrt",
        "hypot",
        "erf",
        "erfc",
        "lgamma",
        "tgamma",
        "fabs",
        "floor",
        "ceil",
        "trunc",
        "round",
        "rint",
        "nearbyint",
        "fmod",
        "remainder",
        "copysign",
        "fmin",
        "fmax",
        "fdim",
        "fma",
    ]
)
"""The device-library functions renamed for Enzyme, which knows their libm names."""

_NOT_INSTRUCTIONS = frozenset(
    [
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "sinh",
        "cosh",
        "tanh",
        "exp",
        "exp2",
        "exp10",
        "log",
        "log2",
        "log10",
        "pow",
    ]
)
"""LLVM intrinsics AMD's backend cannot select."""

PREPASSES = "default<O3>,function(sroa,instcombine)"
"""
What runs over the lowered function before Enzyme.

As Numba lowers it, a function keeps its tuples in memory and indexes them
through integers Enzyme's type analysis cannot place, and it then refuses an
integer ``add`` as an "unknown binary operator". ``NUMBA_ENZYME_PREPASSES``
replaces the pipeline, and an empty value runs none.
"""

_ARRAY = "i8*, i8*, i64, i64, double*, i64, i64"
"""A 1-D float64 array as Numba passes it, the data pointer fifth."""

_STACK = 5
"""AMD's address space for a thread's stack."""

# Dead loads of the activity markers and the declarations they leave would
# otherwise reach the device linker as undefined symbols. Enzyme also zeroes
# a double on the stack a byte at a time, and at the next order its own type
# analysis refuses a slot written as integers and read as a double: sroa
# folds the slot away.
_PASSES = "enzyme,function(sroa,dce),globaldce"

POWER_KINDS = {2: "float", 3: "float|double"}
"""
The divisions spelled as powers before Enzyme, by the order of the sweep.

Enzyme's rule for a quotient divides by the divisor squared, and each order
applies it again: two orders divide by the divisor's fourth power and three
by its eighth. In float32 the fourth power is zero or infinite for divisors
outside ``6e-12`` to ``4e9``, and the eighth outside ``2e-6`` to ``6e4``. A
function taken in double still holds float32 values wherever it stores one
in a float32 array. On an MI300X the second derivatives of one such
function, a 50-state stiff system, were not numbers until its float32
divisions were rewritten from the second order. A double's fourth power
stays in range, and the other spelling moves a double result in its last
bits, so doubles are rewritten from the third order only, as the CUDA
backend rewrites both.
"""

_POWER = {"float": "powf", "double": "pow"}


def _power_kinds(depth: int) -> str:
    """
    Name the divisions to rewrite for a sweep of one order.

    Parameters
    ----------
    depth : int
        Order of the sweep.

    Returns
    -------
    str
        Alternatives of a regular expression over ``float`` and ``double``,
        or nothing for the first order.
    """
    return POWER_KINDS.get(min(depth, 3), "")


_ALLOCA = re.compile(r'^(\s*)(%(?:"[^"]*"|[^\s=]+)) = alloca (.*)$')


def hip_module(name: str = "") -> Any:
    """
    Import ``numba.hip`` or one of its submodules.

    Parameters
    ----------
    name : str, optional
        Dotted name of the submodule, or nothing for the package.

    Returns
    -------
    module
        The imported module.
    """
    return importlib.import_module("numba.hip" + (f".{name}" if name else ""))


def is_hip_device_function(func: Any) -> bool:
    """
    Tell whether an object is a ``numba.hip`` dispatcher.

    Parameters
    ----------
    func : object
        The object to test.

    Returns
    -------
    bool
        `True` for a dispatcher of a process that has imported numba.hip.
    """
    module = sys.modules.get("numba.hip.dispatcher")
    return module is not None and isinstance(func, module.HIPDispatcher)


def current_arch() -> str:
    """
    Name the architecture of the current AMD device.

    Returns
    -------
    str
        A name such as ``gfx942``.
    """
    return str(hip_module().get_current_device().amdgpu_arch)


# --- lowering -----------------------------------------------------------------------------


def _libm_name(symbol: str) -> str | None:
    """
    Translate a device-library maths function to its libm name.

    Parameters
    ----------
    symbol : str
        A declared function, such as ``NUMBA_HIP__ZL3sind``.

    Returns
    -------
    str or None
        The libm name (``sin``, or ``sinf`` for the float32 overload), or
        `None` for any other function.
    """
    if not symbol.startswith(_WRAPPER):
        return None
    found = re.match(r"(\d+)", symbol[len(_WRAPPER) :])
    if found is None:
        return None
    start = len(_WRAPPER) + len(found.group(1))
    name = symbol[start : start + int(found.group(1))]
    arguments = symbol[start + int(found.group(1)) :]
    if name in _LIBM and arguments and set(arguments) == {"d"}:
        return name
    if name in _LIBM and arguments and set(arguments) == {"f"}:
        return name + "f"
    return None


def _device_name(symbol: str, n_arguments: int) -> str | None:
    """
    Translate a declaration Enzyme left to its device-library function.

    Parameters
    ----------
    symbol : str
        A declared function: a libm name or an LLVM intrinsic.
    n_arguments : int
        How many arguments it takes.

    Returns
    -------
    str or None
        The device-library name, or `None` when the device needs none.
    """
    name, letter = symbol, "d"
    found = re.fullmatch(r"llvm\.(\w+)\.f(32|64)", symbol)
    if found is not None:
        if found.group(1) not in _NOT_INSTRUCTIONS:
            return None
        name, letter = found.group(1), "f" if found.group(2) == "32" else "d"
    elif symbol not in _LIBM:
        # a float32 function carries libm's suffix: sinf, powf
        if not (symbol.endswith("f") and symbol[:-1] in _LIBM):
            return None
        name, letter = symbol[:-1], "f"
    return f"{_WRAPPER}{len(name)}{name}{letter * n_arguments}"


def _entry(func: Any, shape: Shape) -> Any:
    """
    Compile the function Enzyme differentiates.

    Parameters
    ----------
    func : callable
        A numba.hip device function, or a Python function to make one of.
    shape : Shape
        Its arguments and results.

    Returns
    -------
    numba.hip.dispatcher.HIPDispatcher
        ``entry(out, *args)``, which stores the function's values in ``out``.
    """
    hip = hip_module()
    if not is_hip_device_function(func):
        func = hip.jit(device=True)(func)
    names = ", ".join(f"a{i}" for i in range(len(shape.kinds)))
    lines = [f"def entry(out, {names}):", f"    r = func({names})"]
    if shape.scalar_return:
        lines.append("    out[0] = r")
    else:
        lines += [f"    out[{j}] = r[{j}]" for j in range(shape.n_out)]
    scope: dict[str, Any] = {"func": func}
    exec("\n".join(lines) + "\n", scope)  # noqa: S102
    return hip.jit(device=True)(scope["entry"])


def _lowered(func: Any, shape: Shape, label: str) -> tuple[str, str, str]:
    """
    Take numba.hip's IR of a function and all it calls.

    Parameters
    ----------
    func : callable
        The function to differentiate.
    shape : Shape
        Its arguments and results.
    label : str
        Name of the function, for messages.

    Returns
    -------
    text : str
        One module, with the maths under libm names and the stack address
        space out of the data layout.
    symbol : str
        The entry's symbol.
    layout : str
        The device's own data layout.

    Raises
    ------
    EnzymeBuildError
        If the function links code that numba.hip did not compile from
        Python.
    """
    import llvmlite.binding as llvm
    from numba.core import types

    HIPCodeLibrary = hip_module("codegen").HIPCodeLibrary
    array = types.Array(types.float64, 1, "C")
    arguments = [array if kind == "array" else types.float64 for kind in shape.kinds]
    compiled = _entry(func, shape).compile_device((array, *arguments))
    libraries, seen = [compiled.library], {id(compiled.library)}
    for library in HIPCodeLibrary._walk_linking_dependencies(compiled.library):
        if not isinstance(library, HIPCodeLibrary):
            raise EnzymeBuildError(
                f"{label}: it links {library!r}, and Enzyme differentiates only "
                "what numba.hip compiled from Python"
            )
        if id(library) not in seen:
            seen.add(id(library))
            libraries.append(library)
    linked, layout = None, ""
    for library in libraries:
        text = str(library._module)
        found = re.search(r'^target datalayout = "(.*)"$', text, flags=re.MULTILINE)
        if found:
            layout = found.group(1)
            # Enzyme allocates with the layout's stack address space and
            # then uses the pointer as an ordinary one
            text = text.replace(layout, layout.replace(f"-A{_STACK}", ""))
        module = llvm.parse_assembly(text)
        if linked is None:
            linked = module
        else:
            linked.link_in(module)
    assert linked is not None
    for function in linked.functions:
        if function.is_declaration:
            name = _libm_name(function.name)
            if name is not None:
                function.name = name
    return str(linked), compiled.fndesc.llvm_func_name, layout


def _array_arguments(data: str, shadow: str, count: str) -> str:
    """
    Spell an array argument of the entry for Enzyme.

    Parameters
    ----------
    data : str
        The value holding the array's data pointer.
    shadow : str
        The value holding its direction.
    count : str
        The value holding its length.

    Returns
    -------
    str
        The seven fields of the array, the data moving and the rest constant.
    """
    return (
        "i32 %con, i8* null, i32 %con, i8* null, "
        f"i32 %con, i64 {count}, i32 %con, i64 8, "
        f"i32 %dup, double* {data}, double* {shadow}, "
        f"i32 %con, i64 {count}, i32 %con, i64 8"
    )


def _first_driver(symbol: str, entry: str, shape: Shape) -> str:
    """
    Write the driver of the first-order sweep.

    The scratch array receives the function's own result. Numba's calling
    convention returns through the first argument, and a function that
    returns `None` still stores a null there, so the driver gives it a slot
    of its own. A null pointer there made that store a write to address
    zero, which the device's compiler is free to treat as unreachable: the
    first kernels to call such a sweep on an MI300X hung or rejected every
    step.

    Parameters
    ----------
    symbol : str
        Symbol of the lowered ``entry(out, *args)``.
    entry : str
        Symbol to define.
    shape : Shape
        The function differentiated.

    Returns
    -------
    str
        A module to link with the lowered function.
    """
    count = len(shape.kinds)
    kinds = [_ARRAY if kind == "array" else "double" for kind in shape.kinds]
    kind = f"i32 (i8*, {', '.join([_ARRAY, *kinds])})"
    passed = [_array_arguments("%s0", "%out", "%nout")]
    lengths = iter(range(shape.n_arrays))
    for i, argument in enumerate(shape.kinds):
        if argument == "array":
            passed.append(
                _array_arguments(f"%a{i}", f"%a{count + i}", f"%n{next(lengths)}")
            )
        else:
            passed.append(f"i32 %dup, double %a{i}, double %a{count + i}")
    header = inkernel.entry_header(entry, shape, 1, 1)
    arguments = ",\n      ".join(passed)
    return f"""{inkernel.MARKERS}
declare i32 @"{symbol}"(i8*, {", ".join([_ARRAY, *kinds])})
declare void @__enzyme_fwddiff(i8*, ...)

{header} {{
entry:
  %dup = load i32, i32* @enzyme_dup, align 4
  %con = load i32, i32* @enzyme_const, align 4
  %returned = alloca i8*, align 8
  %slot = bitcast i8** %returned to i8*
  call void (i8*, ...) @__enzyme_fwddiff(i8* bitcast ({kind}* @"{symbol}" to i8*),
      i32 %con, i8* %slot,
      {arguments})
  ret void
}}
"""


def build_first_order(func: Any, shape: Shape, powers: str) -> tuple[str, str]:
    """
    Lower a function for the device and run Enzyme over it.

    Parameters
    ----------
    func : callable
        The function to differentiate.
    shape : Shape
        Its arguments and results.
    powers : str
        The types whose divisions are spelled as products with a power
        first (:data:`POWER_KINDS`), or nothing.

    Returns
    -------
    text : str
        IR defining the first-order entry, ``numba_enzyme_order1``.
    layout : str
        The device's data layout, to restore when the sweep is linked.
    """
    inkernel.require()
    label = inkernel.label_of(inkernel.python_function(func))
    record: dict[str, Any] = {
        "what": "first order (hip)",
        "function": label,
        "n_out": shape.n_out,
    }
    started = time.perf_counter()
    primal, symbol, layout = _lowered(func, shape, label)
    record["lower_s"] = time.perf_counter() - started
    found = inkernel.tools()
    prepasses = os.environ.get(inkernel.PREPASSES_ENV_VAR, PREPASSES)
    with inkernel.Work(label + ".hip") as work:
        (work / "primal.ll").write_text(primal)
        if prepasses:
            inkernel.run(
                [
                    str(found.opt),
                    f"-passes={prepasses}",
                    "-S",
                    str(work / "primal.ll"),
                    "-o",
                    str(work / "primal_opt.ll"),
                ],
                "prepasses",
                label,
                record,
            )
            (work / "primal_opt.ll").replace(work / "primal.ll")
        if powers:
            from numba_enzyme.cuda import _divisions_as_powers

            text = _divisions_as_powers(
                (work / "primal.ll").read_text(), _POWER, powers
            )
            (work / "primal.ll").write_text(text)
        (work / "driver.ll").write_text(
            _first_driver(symbol, "numba_enzyme_order1", shape)
        )
        inkernel.run(
            [
                str(found.llvm_link),
                str(work / "primal.ll"),
                str(work / "driver.ll"),
                "-S",
                "-o",
                str(work / "combined.ll"),
            ],
            "llvm-link",
            label,
            record,
        )
        text = inkernel.run_enzyme(
            (work / "combined.ll").read_text(),
            label,
            "first order (hip)",
            passes=_PASSES,
            record=record,
        )
    record["total_s"] = time.perf_counter() - started
    inkernel.BUILDS.append(record)
    return text, layout


# --- back to the device -------------------------------------------------------------------


def _stack_allocas(text: str) -> str:
    """
    Move every alloca of a module to the stack address space.

    Parameters
    ----------
    text : str
        LLVM IR whose allocas are in the default address space.

    Returns
    -------
    str
        The module with each alloca in address space 5, behind a cast to
        the ordinary pointer its users expect.
    """
    import llvmlite.binding as llvm

    kinds: dict[str, str] = {}
    for function in llvm.parse_assembly(text).functions:
        for block in function.blocks:
            for instruction in block.instructions:
                if instruction.opcode == "alloca":
                    kinds[str(instruction).strip()] = str(instruction.type)
    out = []
    for line in text.splitlines():
        kind = kinds.get(line.strip())
        found = _ALLOCA.match(line) if kind is not None else None
        if found is None or kind is None:
            out.append(line)
            continue
        indent, name, rest = found.groups()
        bare = name[2:-1] if name.startswith('%"') else name[1:]
        moved = f'%"enzyme.stack.{bare}"'
        pointee = kind[:-1]
        out.append(f"{indent}{moved} = alloca {rest}, addrspace({_STACK})")
        out.append(
            f"{indent}{name} = addrspacecast {pointee} addrspace({_STACK})* "
            f"{moved} to {kind}"
        )
    return "\n".join(out) + "\n"


def _to_device_library(text: str, renames: dict[str, str]) -> str:
    """
    Call each renamed function by its device-library name.

    The renaming is done in the text. ``sin`` and ``llvm.sin.f64`` can both
    be declared, they become one function, and llvmlite renames a second
    declaration of a name apart.

    Parameters
    ----------
    text : str
        LLVM IR.
    renames : dict
        Device-library name for each declared function to rename.

    Returns
    -------
    str
        The module, each device-library function declared once.
    """
    for old, new in renames.items():
        text = re.sub(rf"@{re.escape(old)}(?![\w.$-])", f"@{new}", text)
    seen: set[str] = set()
    lines = []
    for line in text.splitlines():
        found = re.match(r"declare [^@]*@([\w.$-]+)\(", line)
        if found is not None and found.group(1) in renames.values():
            if found.group(1) in seen:
                continue
            seen.add(found.group(1))
        lines.append(line)
    return "\n".join(lines) + "\n"


def _retarget(
    text: str, symbol: str, layout: str, arch: str, label: str
) -> tuple[bytes, str]:
    """
    Turn a sweep into bitcode numba.hip can link.

    Parameters
    ----------
    text : str
        Enzyme's output, defining `symbol`.
    symbol : str
        The entry to export.
    layout : str
        The device's data layout.
    arch : str
        The architecture to compile for, such as ``gfx942``.
    label : str
        Name of the function differentiated, for messages.

    Returns
    -------
    bitcode : bytes
        The module, serialised.
    exported : str
        The new name of `symbol`.

    Raises
    ------
    EnzymeBuildError
        If the sweep calls a maths function the device library lacks.
    """
    import llvmlite.binding as llvm

    comgrutils = hip_module("util.comgrutils")
    library = bytes(hip_module("typing_lowering.hipdevicelib").get_llvm_bc(arch))
    module = llvm.parse_assembly(text)
    suffix = f".numba_enzyme{next(inkernel._counter)}"
    exported = symbol + suffix
    renames: dict[str, str] = {}
    for function in module.functions:
        if function.is_declaration:
            name = _device_name(function.name, len(list(function.arguments)))
            if name is None:
                continue
            if name.encode() not in library:
                raise EnzymeBuildError(
                    f"{label}: its derivative calls {function.name}, and "
                    f"numba.hip's device library has no {name}"
                )
            renames[function.name] = name
            continue
        keep = function.name == symbol
        function.name = function.name + suffix
        # One copy when two device functions link the same sweep. Not
        # linkonce: numba.hip links its inputs last to first, so the sweep
        # arrives before its caller, and LLVM drops a linkonce definition
        # nothing has referenced yet.
        function.linkage = "weak_odr" if keep else "internal"
    for variable in module.global_variables:
        if not variable.is_declaration:
            variable.name = variable.name + suffix
            variable.linkage = "internal"
    text = _stack_allocas(_to_device_library(str(module), renames))
    stripped = layout.replace(f"-A{_STACK}", "")
    text = text.replace(f'"{stripped}"', f'"{layout}"', 1)
    attributes = " ".join(comgrutils.get_target_specific_attributes(arch))
    text = re.sub(
        r"^(define [^\n]*?)( \{)$",
        lambda found: f"{found.group(1)} {attributes}{found.group(2)}",
        text,
        flags=re.MULTILINE,
    )
    retargeted = llvm.parse_assembly(text)
    retargeted.verify()
    return retargeted.as_bitcode(), exported


def _attach(context: Any, bitcode: bytes) -> None:
    """
    Link a sweep's bitcode into the device function being compiled.

    Parameters
    ----------
    context : numba.core.base.BaseContext
        The target context at the call site.
    bitcode : bytes
        The sweep's module.
    """
    context.active_code_library.add_linking_dependency((bitcode, len(bitcode)))


# --- what device code calls ---------------------------------------------------------------

_TEXTS: dict[tuple[Any, Any, int, str], Lazy] = {}
_DERIVATIVES: dict[tuple[Any, Any, int, Any], Any] = {}


def _text(func: Any, signature: Any, shape: Shape, level: int, powers: str) -> Lazy:
    """
    Return the lazily built module of one order's sweep.

    Parameters
    ----------
    func : callable
        The function to differentiate.
    signature : numba.core.typing.Signature
        The specialisation differentiated.
    shape : Shape
        The same, as a shape.
    level : int
        Order of the sweep.
    powers : str
        The types whose divisions the chain is built with as powers.

    Returns
    -------
    Lazy
        Gives the IR that defines ``numba_enzyme_order<level>`` and the
        device's data layout.
    """
    from numba.core.compiler_lock import global_compiler_lock

    key = (inkernel.python_function(func), signature, level, powers)
    with global_compiler_lock:
        if key in _TEXTS:
            return _TEXTS[key]
        if level == 1:
            _TEXTS[key] = Lazy(lambda: build_first_order(func, shape, powers))
            return _TEXTS[key]
        below = _text(func, signature, shape, level - 1, powers)
        label = inkernel.label_of(key[0])

        def build() -> tuple[str, str]:
            """
            Run Enzyme over the order below.

            Returns
            -------
            tuple of str
                IR that defines this order's entry, and the data layout.
            """
            text, layout = below.get()
            driver = inkernel.next_level_ir(
                f"numba_enzyme_order{level - 1}",
                f"numba_enzyme_order{level}",
                shape,
                level,
                inkernel.scratch_count(1, level - 1),
            )
            out = inkernel.run_enzyme(
                inkernel.with_markers(text) + driver,
                label,
                f"order {level} (hip)",
                passes=_PASSES,
            )
            return out, layout

        _TEXTS[key] = Lazy(build)
        return _TEXTS[key]


def lazy_derivative(
    func: Callable[..., Any], mode: str, signature: Any, cc: Any, depth: int
):
    """
    Return the sweep of a function for numba.hip device code.

    Nothing is built until numba.hip types the first call of the sweep.

    Parameters
    ----------
    func : callable
        A ``numba.hip`` device function.
    mode : str
        Name of the derivative. Only ``"jvp"`` is provided here.
    signature : numba.core.typing.Signature
        Arguments that are float64 scalars and C-contiguous 1-D float64
        arrays, and a float64 or homogeneous tuple result.
    cc : str or None
        The architecture to compile for, such as ``gfx942``. The current
        device's when `None`.
    depth : int
        Order of the sweep: 1 for ``jvp(f)``, 2 for ``jvp(jvp(f))``.

    Returns
    -------
    callable
        A device function called ``(out, *slots)``.

    Raises
    ------
    TypeError
        If `mode` is not ``"jvp"``, no signature is given, or the signature
        holds a type a sweep does not take.
    """
    if mode != "jvp":
        raise TypeError(
            f"{mode} is not provided for numba.hip; only jvp is, and it "
            "composes with itself"
        )
    if signature is None:
        raise TypeError("a sweep for numba.hip needs a signature")
    py = inkernel.python_function(func)
    key = (py, signature, depth, cc)
    if key in _DERIVATIVES:
        return _DERIVATIVES[key]
    hip = hip_module()
    shape = inkernel.shape_of(signature)
    powers = _power_kinds(depth)
    text = _text(func, signature, shape, depth, powers)
    entry = f"numba_enzyme_order{depth}"
    label = inkernel.label_of(py)

    def link() -> tuple[bytes, str]:
        """
        Build the sweep and retarget it.

        Returns
        -------
        tuple
            The bitcode and the symbol it exports.
        """
        built, layout = text.get()
        started = time.perf_counter()
        if powers:
            from numba_enzyme.cuda import _powers_as_reciprocals

            built = _powers_as_reciprocals(built, "powf?")
        linked = _retarget(built, entry, layout, cc or current_arch(), label)
        inkernel.BUILDS.append(
            {
                "what": f"retarget order {depth} (hip)",
                "function": label,
                "total_s": time.perf_counter() - started,
            }
        )
        return linked

    n_scratch = inkernel.scratch_count(1, depth)
    sweep = inkernel.make_sweep(Lazy(link), shape, depth, n_scratch, _attach, label)
    derivative = inkernel.make_derivative(
        sweep,
        shape,
        depth,
        n_scratch,
        hip.jit(device=True),
        "hip.local.array",
        {"hip": hip},
    )
    derivative._numba_enzyme_primal = func
    derivative._numba_enzyme_mode = "jvp"
    derivative._numba_enzyme_depth = depth
    derivative._numba_enzyme_backend = "hip"
    derivative._numba_enzyme_signature = signature
    derivative._numba_enzyme_cc = cc
    _DERIVATIVES[key] = derivative
    return derivative


def clear_caches() -> None:
    """
    Forget every build.

    Sweeps already linked into device functions stay there.
    """
    _TEXTS.clear()
    _DERIVATIVES.clear()
