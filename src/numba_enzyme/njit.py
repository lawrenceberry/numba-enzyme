"""
Differentiate plain-Numba functions for callers inside nopython code.

:func:`numba_enzyme.jvp` of a Python function returns a callable for the
host. Given a `signature` as well, it returns a function that other
``numba.njit`` code calls, with the sweep linked into the caller's own code,
where LLVM can inline it. That is what a kernel needs when it takes a
derivative at every step of a loop.

The function is compiled for float64 scalars and C-contiguous 1-D float64
arrays, and returns a float64 or a homogeneous tuple of them. Its sweep is
called ``(out, *args, *directions)`` and writes ``Df(args)[directions]``
into ``out``. A sweep is a valid primal: ``jvp(jvp(f))`` is the sweep of the
sweep, called ``(out, x, u, v, w)`` for ``D2f(x)[u, v] + Df(x)[w]``, and so
on for every order.

The pieces are :func:`numba_enzyme.lowering.lower`, which compiles the
function and checks its ABI, the forward driver of
:func:`numba_enzyme.driver.synthesise_forward`, and the Enzyme pass. Each
higher order is Enzyme again over the order below
(:func:`numba_enzyme.inkernel.next_level_ir`). The result is renamed apart
and added to a Numba code library that the calling function links.

Enzyme cannot differentiate through Numba's allocator, so a function that
needs scratch takes it from :data:`stack_array`.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from numba_enzyme import inkernel
from numba_enzyme.inkernel import EnzymeBuildError, Lazy, Shape

_NRT_CALL = re.compile(r"\bcall\b[^\n]*@(NRT_\w+)")
_NRT_ALLOWED = frozenset({"NRT_incref", "NRT_decref", "NRT_MemInfo_call_dtor"})


# --- stack arrays -------------------------------------------------------------------------


def _literal_dims(shape: Any) -> tuple[int, ...] | None:
    """
    Read a shape Numba sees as constant.

    Parameters
    ----------
    shape : numba.core.types.Type
        The type of the shape argument.

    Returns
    -------
    tuple of int or None
        The dimensions, or `None` when one is not a literal.
    """
    from numba.core import types

    if isinstance(shape, types.IntegerLiteral):
        return (int(shape.literal_value),)
    if isinstance(shape, types.BaseTuple) and all(
        isinstance(s, types.IntegerLiteral) for s in shape
    ):
        return tuple(int(s.literal_value) for s in shape)
    return None


def _dtype_of(dtype: Any) -> Any:
    """
    Read the element type a dtype argument names.

    Parameters
    ----------
    dtype : numba.core.types.Type
        The type of the dtype argument.

    Returns
    -------
    numba.core.types.Type or None
        The element type, or `None` when the argument names none.
    """
    from numba.core import types

    if isinstance(dtype, types.NumberClass):
        return dtype.instance_type
    if isinstance(dtype, types.DType):
        return dtype.dtype
    if isinstance(dtype, types.Number):
        return dtype
    return None


def make_stack_array(fill: float = 0.0) -> Callable[..., Any]:
    """
    Make an intrinsic that puts an array on the caller's stack.

    Called ``(shape, dtype)`` in nopython code. The array owns no memory and
    nothing is allocated from Numba's heap, so Enzyme can differentiate a
    function that uses one. The shape must be an integer or a tuple of
    integers Numba sees as constants (a literal, or a closed-over int). Any
    other shape falls back to ``numpy.zeros``, which a differentiated
    function cannot contain.

    Parameters
    ----------
    fill : float, optional
        What every element starts as: zero, or NaN to find a read of an
        element nothing has written. An array of integers starts as zeros
        either way.

    Returns
    -------
    callable
        The intrinsic.
    """
    from llvmlite import ir
    from numba.core import cgutils, types
    from numba.extending import intrinsic

    poison = fill != 0.0

    @intrinsic(prefer_literal=True)
    def stack_array(typingctx, shape, dtype):
        """
        Type one stack array.

        Parameters
        ----------
        typingctx : numba.core.typing.Context
            The typing context.
        shape : numba.core.types.Type
            Type of the shape argument.
        dtype : numba.core.types.Type
            Type of the dtype argument.

        Returns
        -------
        tuple or None
            The call's signature and the function that lowers it, or `None`
            for arguments this intrinsic does not take.
        """
        dims, element = _literal_dims(shape), _dtype_of(dtype)
        if element is None:
            return None
        if dims is None:
            if isinstance(shape, types.Integer):
                ndim = 1
            elif isinstance(shape, types.BaseTuple) and all(
                isinstance(s, types.Integer) for s in shape
            ):
                ndim = len(shape)
            else:
                return None
            heap_type = types.Array(element, ndim, "C")

            def heap(context, builder, signature, args):
                """
                Lower a shape that is not constant to a heap array.

                Parameters
                ----------
                context : numba.core.base.BaseContext
                    The target context.
                builder : llvmlite.ir.IRBuilder
                    Where the call is written.
                signature : numba.core.typing.Signature
                    The call's signature.
                args : sequence
                    The lowered arguments.

                Returns
                -------
                llvmlite.ir.Value
                    The array.
                """
                if poison:
                    source = (
                        "def make(s, d):\n"
                        "    array = np.empty(s, d)\n"
                        "    array.reshape(-1)[:] = np.nan\n"
                        "    return array\n"
                    )
                else:
                    source = "def make(s, d):\n    return np.zeros(s, d)\n"
                scope: dict[str, Any] = {"np": np}
                exec(source, scope)  # noqa: S102
                return context.compile_internal(builder, scope["make"], signature, args)

            return heap_type(shape, dtype), heap
        array_type = types.Array(element, len(dims), "C")

        def codegen(context, builder, signature, args):
            """
            Lower a constant shape to an alloca.

            Parameters
            ----------
            context : numba.core.base.BaseContext
                The target context.
            builder : llvmlite.ir.IRBuilder
                Where the call is written.
            signature : numba.core.typing.Signature
                The call's signature.
            args : sequence
                The lowered arguments.

            Returns
            -------
            llvmlite.ir.Value
                The array.
            """
            from numba.np.arrayobj import populate_array

            count = int(np.prod(dims)) if dims else 1
            item_type = context.get_data_type(element)
            itemsize = context.get_abi_sizeof(item_type)
            data = cgutils.alloca_once(builder, item_type, size=max(count, 1))
            if poison and isinstance(element, types.Float):
                nan = context.get_constant(element, float("nan"))
                with cgutils.for_range(
                    builder, context.get_constant(types.intp, count)
                ) as loop:
                    builder.store(nan, builder.gep(data, [loop.index]))
            else:
                cgutils.memset(
                    builder, data, ir.Constant(ir.IntType(64), count * itemsize), 0
                )
            array = context.make_array(array_type)(context, builder)
            strides, step = [], itemsize
            for d in reversed(dims):
                strides.append(step)
                step *= d
            intp = types.intp
            populate_array(
                array,
                data=data,
                shape=cgutils.pack_array(
                    builder, [context.get_constant(intp, d) for d in dims]
                ),
                strides=cgutils.pack_array(
                    builder, [context.get_constant(intp, s) for s in reversed(strides)]
                ),
                itemsize=context.get_constant(intp, itemsize),
                meminfo=None,
            )
            return array._getvalue()

        return array_type(shape, dtype), codegen

    return stack_array


stack_array = make_stack_array()
"""A zeroed array on the caller's stack, ``stack_array(shape, dtype)`` in nopython code."""


# --- one build ----------------------------------------------------------------------------


def _allocation_error(label: str, called: list[str]) -> EnzymeBuildError:
    """
    Build the error for a function that allocates.

    Parameters
    ----------
    label : str
        Name of the function.
    called : list of str
        The allocator functions it calls.

    Returns
    -------
    EnzymeBuildError
        The error to raise.
    """
    return EnzymeBuildError(
        f"{label}: Enzyme cannot differentiate a function that allocates from "
        f"numba's heap (it calls {', '.join(called)}). numpy.zeros and "
        "numpy.empty always allocate. Take scratch from "
        "numba_enzyme.njit.stack_array, whose size must be a constant numba "
        "can see (a literal or a closed-over int)."
    )


def _lower(py: Callable[..., Any], arg_types: tuple, label: str) -> Any:
    """
    Compile a function to LLVM IR, with clearer errors.

    Parameters
    ----------
    py : callable
        The Python function.
    arg_types : tuple
        Numba types of its arguments.
    label : str
        Name of the function, for messages.

    Returns
    -------
    numba_enzyme.lowering.LoweredKernel or None
        The lowered function, or `None` for one that returns a one-tuple,
        which the lowering does not take.

    Raises
    ------
    EnzymeBuildError
        If the function allocates or cannot be lowered.
    """
    from numba_enzyme.lowering import LoweringError, lower

    try:
        return lower(py, arg_types)
    except LoweringError as exc:
        message = str(exc)
        if "at least two values" in message:
            return None
        if "unsupported kernel body" in message:
            called = re.findall(r"'(NRT_\w+)'", message) or ["numba's allocator"]
            raise _allocation_error(label, called) from exc
        raise EnzymeBuildError(f"{label}: it cannot be lowered: {message}") from exc


def _adapter_ir(sweep: str, entry: str, shape: Shape, scalar: bool) -> str:
    """
    Write the first-order entry around the driver's sweep.

    The driver's sweep takes each array as a pointer, its direction and four
    integers that describe it, and returns one value bare. The entry gives
    it the convention every order shares.

    Parameters
    ----------
    sweep : str
        Symbol of the driver's forward sweep.
    entry : str
        Symbol to define.
    shape : Shape
        The function differentiated.
    scalar : bool
        Whether the sweep returns its one value and takes no result pointer.

    Returns
    -------
    str
        IR to append to the module that defines `sweep`.
    """
    count = len(shape.kinds)
    passed, lengths = [], iter(range(shape.n_arrays))
    for i, kind in enumerate(shape.kinds):
        if kind == "scalar":
            passed.append(f"double %a{i}, double %a{count + i}")
            continue
        j = next(lengths)
        passed.append(
            f"double* %a{i}, double* %a{count + i}, i64 %n{j}, i64 8, i64 %n{j}, i64 8"
        )
    header = inkernel.entry_header(entry, shape, 1, 0)
    arguments = ", ".join(passed)
    if scalar:
        body = (
            f'  %r = call double @"{sweep}"({arguments})\n'
            "  store double %r, double* %out, align 8"
        )
    else:
        kind = f"[{shape.n_out} x double]*"
        body = (
            f"  %o = bitcast double* %out to {kind}\n"
            f'  call void @"{sweep}"({arguments}, {kind} %o)'
        )
    return f"""
{header} {{
entry:
{body}
  ret void
}}
"""


def build_first_order(py: Callable[..., Any], shape: Shape) -> str:
    """
    Lower a function and run Enzyme over it.

    Parameters
    ----------
    py : callable
        The Python function.
    shape : Shape
        Its arguments and results.

    Returns
    -------
    str
        IR defining the first-order entry, ``numba_enzyme_order1``.

    Raises
    ------
    EnzymeBuildError
        If the function allocates, cannot be lowered, or returns another
        number of values than its signature declares.
    """
    import numba
    from numba.core import types

    from numba_enzyme import driver

    inkernel.require()
    label = inkernel.label_of(py)
    record: dict[str, Any] = {
        "what": "first order",
        "function": label,
        "n_out": shape.n_out,
    }
    started = time.perf_counter()
    array = types.Array(types.float64, 1, "C")
    arg_types = tuple(
        array if kind == "array" else types.float64 for kind in shape.kinds
    )
    kernel = _lower(py, arg_types, label)
    if kernel is None:
        # the lowering takes no one-tuple return: differentiate its element
        names = ", ".join(f"a{i}" for i in range(len(shape.kinds)))
        scope: dict[str, Any] = {"inner": numba.njit(error_model="numpy")(py)}
        exec(  # noqa: S102
            f"def element({names}):\n    return inner({names})[0]\n", scope
        )
        kernel = _lower(scope["element"], arg_types, label)
    record["lower_s"] = time.perf_counter() - started
    if kernel.n_outputs != shape.n_out:
        raise EnzymeBuildError(
            f"{label}: returns {kernel.n_outputs} values where its signature "
            f"declares {shape.n_out}"
        )
    synthesised = driver.synthesise_forward(kernel)
    found = inkernel.tools()
    with inkernel.Work(label) as work:
        (work / "lowered.ll").write_text(kernel.ir)
        inkernel.run(
            [
                str(found.llvm_extract),
                f"--func={kernel.entry_symbol}",
                "--recursive",
                "--keep-const-init",
                str(work / "lowered.ll"),
                "-S",
                "-o",
                str(work / "primal.ll"),
            ],
            "llvm-extract",
            label,
            record,
        )
        called = sorted(
            {m.group(1) for m in _NRT_CALL.finditer((work / "primal.ll").read_text())}
            - _NRT_ALLOWED
        )
        if called:
            raise _allocation_error(label, called)
        prepasses = os.environ.get(inkernel.PREPASSES_ENV_VAR, "")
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
        (work / "driver.ll").write_text(synthesised.ir)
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
            (work / "combined.ll").read_text(), label, "first order", record=record
        )
    record["total_s"] = time.perf_counter() - started
    inkernel.BUILDS.append(record)
    return text + _adapter_ir(
        synthesised.jvp_symbol, "numba_enzyme_order1", shape, kernel.n_outputs == 1
    )


# --- linking into numba -------------------------------------------------------------------


def _library(ir_text: str, keep: str) -> tuple[Any, str]:
    """
    Put a module in a Numba code library.

    Every definition is renamed apart and all but `keep` made internal. Two
    sweeps linked into one function would otherwise collide on the helpers
    and constants Numba emits for every function.

    Parameters
    ----------
    ir_text : str
        LLVM IR defining `keep`.
    keep : str
        The symbol to export.

    Returns
    -------
    library : numba.core.codegen.CodeLibrary
        The finalised library.
    symbol : str
        The new name of `keep`.
    """
    import llvmlite.binding as llvm
    from numba.core.registry import cpu_target

    suffix = f".numba_enzyme{next(inkernel._counter)}"
    module = llvm.parse_assembly(ir_text)
    for function in module.functions:
        if function.is_declaration:
            continue
        exported = function.name == keep
        function.name = function.name + suffix
        if not exported:
            function.linkage = "internal"
    for variable in module.global_variables:
        if variable.is_declaration:
            continue
        variable.name = variable.name + suffix
        variable.linkage = "internal"
    module.verify()
    symbol = keep + suffix
    library = cpu_target.target_context.codegen().create_library(symbol)
    library.add_llvm_module(module)
    library.finalize()
    return library, symbol


def _attach(context: Any, library: Any) -> None:
    """
    Link a sweep's library into the function being compiled.

    Parameters
    ----------
    context : numba.core.base.BaseContext
        The target context at the call site.
    library : numba.core.codegen.CodeLibrary
        The sweep's library.
    """
    context.active_code_library.add_linking_library(library)


_TEXTS: dict[tuple[Any, Any, int], Lazy] = {}
_DERIVATIVES: dict[tuple[Any, Any, int], Any] = {}


def _text(py: Callable[..., Any], signature: Any, shape: Shape, level: int) -> Lazy:
    """
    Return the lazily built module of one order's sweep.

    Parameters
    ----------
    py : callable
        The Python function.
    signature : numba.core.typing.Signature
        The specialisation differentiated.
    shape : Shape
        The same, as a shape.
    level : int
        Order of the sweep.

    Returns
    -------
    Lazy
        Gives IR that defines ``numba_enzyme_order<level>``.
    """
    from numba.core.compiler_lock import global_compiler_lock

    key = (py, signature, level)
    with global_compiler_lock:
        if key in _TEXTS:
            return _TEXTS[key]
        if level == 1:
            _TEXTS[key] = Lazy(lambda: build_first_order(py, shape))
            return _TEXTS[key]
        below = _text(py, signature, shape, level - 1)
        label = inkernel.label_of(py)

        def build() -> str:
            """
            Run Enzyme over the order below.

            Returns
            -------
            str
                IR that defines this order's entry.
            """
            driver = inkernel.next_level_ir(
                f"numba_enzyme_order{level - 1}",
                f"numba_enzyme_order{level}",
                shape,
                level,
                inkernel.scratch_count(0, level - 1),
            )
            return inkernel.run_enzyme(
                inkernel.with_markers(below.get()) + driver, label, f"order {level}"
            )

        _TEXTS[key] = Lazy(build)
        return _TEXTS[key]


def lazy_derivative(func: Callable[..., Any], mode: str, signature: Any, depth: int):
    """
    Return the sweep of a plain-Numba function for nopython callers.

    Nothing is built until Numba types the first call of the sweep.

    Parameters
    ----------
    func : callable
        A Python function or a ``numba.njit`` dispatcher of one.
    mode : str
        Name of the derivative. Only ``"jvp"`` is provided here.
    signature : numba.core.typing.Signature
        Arguments that are float64 scalars and C-contiguous 1-D float64
        arrays, and a float64 or homogeneous tuple result.
    depth : int
        Order of the sweep: 1 for ``jvp(f)``, 2 for ``jvp(jvp(f))``.

    Returns
    -------
    callable
        An inlined ``numba.njit`` function called ``(out, *slots)``.

    Raises
    ------
    TypeError
        If `mode` is not ``"jvp"``, no signature is given, or the signature
        holds a type a sweep does not take.
    """
    import numba

    if mode != "jvp":
        raise TypeError(
            f"{mode} is not provided inside plain-Numba code; only jvp is, "
            "and it composes with itself"
        )
    if signature is None:
        raise TypeError("a sweep for nopython callers needs a signature")
    py = inkernel.python_function(func)
    key = (py, signature, depth)
    if key in _DERIVATIVES:
        return _DERIVATIVES[key]
    shape = inkernel.shape_of(signature)
    text = _text(py, signature, shape, depth)
    entry = f"numba_enzyme_order{depth}"
    n_scratch = inkernel.scratch_count(0, depth)
    sweep = inkernel.make_sweep(
        Lazy(lambda: _library(text.get(), entry)),
        shape,
        depth,
        n_scratch,
        _attach,
        inkernel.label_of(py),
    )
    derivative = inkernel.make_derivative(
        sweep,
        shape,
        depth,
        n_scratch,
        numba.njit(inline="always"),
        "stack_array",
        {"stack_array": stack_array},
    )
    derivative._numba_enzyme_primal = func
    derivative._numba_enzyme_mode = "jvp"
    derivative._numba_enzyme_depth = depth
    derivative._numba_enzyme_backend = "njit"
    derivative._numba_enzyme_signature = signature
    _DERIVATIVES[key] = derivative
    return derivative


def clear_caches() -> None:
    """
    Forget every build.

    Sweeps already linked into compiled functions stay there.
    """
    _TEXTS.clear()
    _DERIVATIVES.clear()
