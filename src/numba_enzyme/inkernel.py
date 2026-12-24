"""
Build forward sweeps that link into compiled kernels.

The plain-Numba backend (:mod:`numba_enzyme.njit`) and the numba.hip backend
(:mod:`numba_enzyme.hip`) both differentiate a function whose arguments are
real scalars and contiguous 1-D arrays, and both hand the caller a function
that compiled code calls. This module holds what they share:

* the tools, which are LLVM 15's ``opt``, ``llvm-link`` and ``llvm-extract``
  with the Enzyme plugin (no ``clang``);
* the layout of a sweep's arguments at every order (:class:`Shape`);
* the driver that makes one order's sweep from the order below
  (:func:`next_level_ir`);
* the call site, an intrinsic that passes arrays by their data pointers
  (:func:`make_sweep`), and the function around it that owns the scratch
  arrays (:func:`make_derivative`).

A sweep of order ``k`` is called ``(out, *slots)``. The slots are the primal
arguments followed by their directions, and each order doubles them: the
first order takes ``(x, u)`` and returns ``Df(x)[u]``, the second takes
``(x, u, v, w)`` with ``v`` and ``w`` the directions of ``x`` and ``u``, and
so on. Inside, every order is one symbol with one convention::

    void entry(double* out, <slots>, <one i64 length per array argument>,
               <scratch arrays>, i64 n_out)

Arrays are passed by their data pointers, and the scratch arrays hold
``n_out`` values each. An order needs twice the scratch of the order below
and one more, since Enzyme writes the lower sweep's own result and scratch
beside their directions.
"""

from __future__ import annotations

import itertools
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from numba_enzyme.toolchain import _DEV_VENDOR_DIR, _PLUGIN_PATH_ENV_VAR, _VENDOR_DIR

TOOLS_ENV_VAR = "NUMBA_ENZYME_TOOLS"
KEEP_ENV_VAR = "NUMBA_ENZYME_KEEP"
PREPASSES_ENV_VAR = "NUMBA_ENZYME_PREPASSES"
_TOOL_NAMES = ("opt", "llvm-link", "llvm-extract")
_PLUGIN_NAMES = ("LLVMEnzyme-15.dylib", "LLVMEnzyme-15.so")

MARKERS = """@enzyme_dup = external global i32
@enzyme_const = external global i32
"""

BUILDS: list[dict] = []
"""One record per build in this process: what was built and how long each step took."""

_counter = itertools.count()


class EnzymeUnavailable(ImportError):
    """
    Report that Enzyme cannot run here.

    A package, a version or a tool is missing. The message names it.
    """


class EnzymeBuildError(RuntimeError):
    """
    Report that a derivative could not be built.

    The message names the function and the step that failed.
    """


# --- the tools ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Tools:
    """
    Hold the paths of the LLVM 15 tools a sweep is built with.

    Attributes
    ----------
    opt : pathlib.Path
        The ``opt`` executable.
    llvm_link : pathlib.Path
        The ``llvm-link`` executable.
    llvm_extract : pathlib.Path
        The ``llvm-extract`` executable.
    plugin : pathlib.Path
        The Enzyme plugin, ``LLVMEnzyme-15``.
    origin : str
        Where the tools were found, for messages.
    """

    opt: Path
    llvm_link: Path
    llvm_extract: Path
    plugin: Path
    origin: str


def _tools_under(root: Path, origin: str) -> tuple[Tools | None, list[str]]:
    """
    Look for the tools under one directory.

    Parameters
    ----------
    root : pathlib.Path
        Directory with the tools in ``bin`` or ``llvm15/bin`` and the plugin
        in ``root``, ``root/enzyme`` or ``root/lib``.
    origin : str
        How to name the directory in messages.

    Returns
    -------
    tools : Tools or None
        The tools, or `None` when one is missing.
    missing : list of str
        What is missing, and where it was looked for.
    """
    bins = [root / "bin", root / "llvm15" / "bin"]
    found: dict[str, Path] = {}
    for name in _TOOL_NAMES:
        for directory in bins:
            if (directory / name).is_file():
                found[name] = directory / name
                break
    plugin = next(
        (
            directory / name
            for directory in (root, root / "enzyme", root / "lib")
            for name in _PLUGIN_NAMES
            if (directory / name).is_file()
        ),
        None,
    )
    missing = [
        f"{name} (not in {' or '.join(map(str, bins))})"
        for name in _TOOL_NAMES
        if name not in found
    ]
    if plugin is None:
        missing.append(
            f"the Enzyme plugin LLVMEnzyme-15 (not in {root}, {root}/enzyme "
            f"or {root}/lib)"
        )
    if missing or plugin is None:
        return None, missing
    return (
        Tools(found["opt"], found["llvm-link"], found["llvm-extract"], plugin, origin),
        [],
    )


def find_tools() -> Tools:
    """
    Find the LLVM 15 tools and the Enzyme plugin.

    The places are tried in this order: ``$NUMBA_ENZYME_TOOLS``, a directory
    holding them, and nothing else when it is set; the ``_vendor`` directory
    of an installed wheel; the development toolchain of a source checkout;
    ``opt-15``, ``llvm-link-15`` and ``llvm-extract-15`` on ``PATH`` with the
    plugin at ``$NUMBA_ENZYME_PLUGIN_PATH``.

    Returns
    -------
    Tools
        The tools that were found.

    Raises
    ------
    EnzymeUnavailable
        If no place holds all of them. The message lists what each lacked.
    """
    configured = os.environ.get(TOOLS_ENV_VAR, "").strip()
    if configured:
        tools, missing = _tools_under(
            Path(configured).expanduser(), f"${TOOLS_ENV_VAR}"
        )
        if tools is None:
            raise EnzymeUnavailable(
                f"{TOOLS_ENV_VAR}={configured} lacks " + "; ".join(missing)
            )
        return tools
    tried: list[str] = []
    for vendor, origin in (
        (_VENDOR_DIR, "the numba-enzyme-cuda wheel"),
        (_DEV_VENDOR_DIR, "the development toolchain"),
    ):
        tools, _ = _tools_under(vendor, origin)
        if tools is not None:
            return tools
        tried.append(f"no tools in {vendor}")
    on_path = {name: shutil.which(f"{name}-15") for name in _TOOL_NAMES}
    plugin = os.environ.get(_PLUGIN_PATH_ENV_VAR, "")
    if all(on_path.values()) and plugin and Path(plugin).is_file():
        return Tools(
            Path(str(on_path["opt"])),
            Path(str(on_path["llvm-link"])),
            Path(str(on_path["llvm-extract"])),
            Path(plugin),
            "PATH",
        )
    tried.append(
        "no opt-15, llvm-link-15 and llvm-extract-15 on PATH with "
        f"${_PLUGIN_PATH_ENV_VAR}; set {TOOLS_ENV_VAR} to a directory holding "
        "them"
    )
    raise EnzymeUnavailable("; ".join(tried))


_TOOLS: Tools | None = None


def tools() -> Tools:
    """
    Find the tools once and remember them.

    Returns
    -------
    Tools
        What :func:`find_tools` returned the first time.
    """
    global _TOOLS
    if _TOOLS is None:
        _TOOLS = find_tools()
    return _TOOLS


def run(command: list[str], step: str, label: str, record: dict) -> None:
    """
    Run one tool and time it.

    Parameters
    ----------
    command : list of str
        The command line.
    step : str
        Name of the step, for the record and for messages.
    label : str
        Name of the function being differentiated, for messages.
    record : dict
        Timings of this build. The step's seconds are added under
        ``<step>_s``.

    Raises
    ------
    EnzymeBuildError
        If the tool cannot start or exits with an error.
    """
    started = time.perf_counter()
    try:
        done = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise EnzymeBuildError(f"{label}: {step} could not run ({exc})") from exc
    record[f"{step}_s"] = record.get(f"{step}_s", 0.0) + time.perf_counter() - started
    if done.returncode != 0:
        raise EnzymeBuildError(
            f"{label}: {step} failed with status {done.returncode}\n"
            f"  {' '.join(command)}\n{done.stderr[-4000:]}"
        )


def check_tools(found: Tools) -> None:
    """
    Run ``opt`` with the plugin on an empty module.

    A tool that cannot run here, or is not LLVM 15, then says so before any
    build needs it.

    Parameters
    ----------
    found : Tools
        The tools to try.

    Raises
    ------
    EnzymeUnavailable
        If ``opt`` does not run, rejects the plugin, or is not LLVM 15.
    """
    with tempfile.TemporaryDirectory(prefix="numba-enzyme-") as work:
        empty = Path(work) / "empty.ll"
        empty.write_text("")
        try:
            done = subprocess.run(
                [
                    str(found.opt),
                    f"-load-pass-plugin={found.plugin}",
                    "-passes=enzyme",
                    "-S",
                    str(empty),
                    "-o",
                    os.devnull,
                ],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            version = subprocess.run(
                [str(found.opt), "--version"],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise EnzymeUnavailable(
                f"{found.opt} (from {found.origin}) does not run: {exc}"
            ) from exc
    if done.returncode != 0:
        raise EnzymeUnavailable(
            f"{found.opt} with {found.plugin} (from {found.origin}) fails: "
            f"{done.stderr.strip()[-500:]}"
        )
    if "LLVM version 15." not in version.stdout:
        raise EnzymeUnavailable(f"{found.opt} (from {found.origin}) is not LLVM 15")


def unavailable() -> str | None:
    """
    Say why a sweep cannot be built here.

    The LLVM 15 tools read the typed-pointer IR of numba 0.61 with llvmlite
    0.44, and need the Enzyme plugin.

    Returns
    -------
    str or None
        What is missing, or `None` when a sweep can be built.
    """
    import llvmlite
    import numba

    if not numba.__version__.startswith("0.61.") or not llvmlite.__version__.startswith(
        "0.44."
    ):
        return (
            f"numba {numba.__version__} / llvmlite {llvmlite.__version__} is "
            "installed, and the LLVM 15 tools read the IR of numba 0.61 / "
            "llvmlite 0.44"
        )
    try:
        check_tools(tools())
    except EnzymeUnavailable as exc:
        return str(exc)
    return None


_REASON: list[str | None] = []


def require() -> None:
    """
    Raise where a sweep cannot be built.

    The check runs once a process, when the first sweep is built, so that
    importing this package and compiling code with no derivative need no
    tools.

    Raises
    ------
    EnzymeUnavailable
        If :func:`unavailable` names something missing.
    """
    if not _REASON:
        _REASON.append(unavailable())
    if _REASON[0] is not None:
        raise EnzymeUnavailable(
            f"a derivative inside compiled code needs Enzyme, which cannot run "
            f"here: {_REASON[0]}"
        )


# --- one build ----------------------------------------------------------------------------


def label_of(func: Callable[..., Any]) -> str:
    """
    Name a function for messages and records.

    Parameters
    ----------
    func : callable
        The Python function.

    Returns
    -------
    str
        Its module and qualified name.
    """
    module = getattr(func, "__module__", None) or "?"
    return f"{module}.{getattr(func, '__qualname__', '?')}"


def python_function(func: Any) -> Callable[..., Any]:
    """
    Return the Python function behind a dispatcher.

    Parameters
    ----------
    func : callable
        A Python function or a Numba dispatcher of one.

    Returns
    -------
    callable
        The dispatcher's ``py_func``, or `func` itself.
    """
    return getattr(func, "py_func", func)


class Work:
    """
    Provide a scratch directory for one build's IR files.

    The directory is removed afterwards, or kept under
    ``$NUMBA_ENZYME_KEEP`` when that names a directory.

    Parameters
    ----------
    label : str
        Name of the build, which a kept directory carries.
    """

    def __init__(self, label: str):
        keep = os.environ.get(KEEP_ENV_VAR, "").strip()
        if keep:
            name = re.sub(r"[^A-Za-z0-9_.]", "_", label)[-60:]
            self.path = Path(keep) / f"{next(_counter):04d}_{name}"
            self.path.mkdir(parents=True, exist_ok=True)
            self._temporary = None
        else:
            self._temporary = tempfile.TemporaryDirectory(prefix="numba-enzyme-")
            self.path = Path(self._temporary.name)

    def __enter__(self) -> Path:
        """
        Enter the build.

        Returns
        -------
        pathlib.Path
            The scratch directory.
        """
        return self.path

    def __exit__(self, *exc: object) -> None:
        """
        Leave the build and remove a temporary directory.

        Parameters
        ----------
        *exc : object
            The exception that ended the build, if any.
        """
        if self._temporary is not None:
            self._temporary.cleanup()


class Lazy:
    """
    Hold a value that is built on first use.

    The build runs under Numba's compiler lock, which every build in the
    process already takes, so two threads never build one value twice.

    Parameters
    ----------
    build : callable
        Makes the value. Called once, with no arguments.
    """

    def __init__(self, build: Callable[[], Any]):
        self._build = build
        self._value: Any = None

    def get(self) -> Any:
        """
        Return the value, building it the first time.

        Returns
        -------
        object
            What `build` returned.
        """
        from numba.core.compiler_lock import global_compiler_lock

        if self._value is None:
            with global_compiler_lock:
                if self._value is None:
                    self._value = self._build()
        return self._value


def run_enzyme(
    text: str, label: str, what: str, passes: str = "enzyme", record: dict | None = None
) -> str:
    """
    Run the Enzyme pass over one module.

    Parameters
    ----------
    text : str
        LLVM IR holding the function to differentiate and a driver that
        calls ``__enzyme_fwddiff`` on it.
    label : str
        Name of the function being differentiated.
    what : str
        Name of this build, for the record.
    passes : str, optional
        The ``opt -passes=`` pipeline. It must contain ``enzyme``.
    record : dict, optional
        Timings to extend. A new record is appended to :data:`BUILDS`
        otherwise.

    Returns
    -------
    str
        The module with the sweep written in.
    """
    own = record is None
    record = {"what": what, "function": label} if record is None else record
    started = time.perf_counter()
    found = tools()
    with Work(f"{label}.{what}") as work:
        (work / "driver.ll").write_text(text)
        run(
            [
                str(found.opt),
                f"-load-pass-plugin={found.plugin}",
                f"-passes={passes}",
                "-S",
                str(work / "driver.ll"),
                "-o",
                str(work / "enzyme.ll"),
            ],
            "enzyme",
            label,
            record,
        )
        out = (work / "enzyme.ll").read_text()
    if own:
        record["total_s"] = time.perf_counter() - started
        BUILDS.append(record)
    return out


def with_markers(text: str) -> str:
    """
    Declare Enzyme's activity markers in a module that lacks them.

    Parameters
    ----------
    text : str
        LLVM IR. Dead-code elimination may have removed the markers.

    Returns
    -------
    str
        The module with ``@enzyme_dup`` and ``@enzyme_const`` declared after
        its target lines.
    """
    if "@enzyme_dup" in text:
        return text
    lines = text.splitlines(keepends=True)
    last = max(
        (
            k
            for k, line in enumerate(lines)
            if line.startswith(("target ", "source_filename"))
        ),
        default=-1,
    )
    return "".join(lines[: last + 1]) + "\n" + MARKERS + "".join(lines[last + 1 :])


# --- the layout of a sweep ----------------------------------------------------------------


@dataclass(frozen=True)
class Shape:
    """
    Describe the function a sweep differentiates.

    Attributes
    ----------
    kinds : tuple of str
        ``"array"`` or ``"scalar"`` for each argument, in order.
    n_out : int
        How many values the function returns.
    scalar_return : bool
        Whether it returns one value bare, and not in a tuple.
    """

    kinds: tuple[str, ...]
    n_out: int
    scalar_return: bool = False

    @property
    def n_arrays(self) -> int:
        """
        Count the array arguments.

        Returns
        -------
        int
            How many lengths a sweep takes.
        """
        return self.kinds.count("array")

    def slots(self, level: int) -> tuple[str, ...]:
        """
        List the kinds of a sweep's slots.

        Parameters
        ----------
        level : int
            Order of the sweep, from 1.

        Returns
        -------
        tuple of str
            The arguments' kinds, repeated once per group of the sweep.
        """
        return self.kinds * (2**level)


def shape_of(signature: Any) -> Shape:
    """
    Read a Numba signature as the shape of a differentiable function.

    Parameters
    ----------
    signature : numba.core.typing.Signature
        Arguments that are each a float64 or a C-contiguous 1-D float64
        array, and a result that is a float64 or a homogeneous tuple of them.

    Returns
    -------
    Shape
        The kinds of the arguments and the number of results.

    Raises
    ------
    TypeError
        If an argument or the result has another type.
    """
    from numba.core import types

    kinds = []
    for position, argument in enumerate(signature.args):
        if argument == types.float64:
            kinds.append("scalar")
        elif (
            isinstance(argument, types.Array)
            and argument.ndim == 1
            and argument.dtype == types.float64
            and argument.layout == "C"
        ):
            kinds.append("array")
        else:
            raise TypeError(
                f"argument {position} is {argument}: a sweep inside compiled "
                "code takes float64 scalars and C-contiguous 1-D float64 arrays"
            )
    result = signature.return_type
    if result == types.float64:
        return Shape(tuple(kinds), 1, True)
    if isinstance(result, types.UniTuple) and result.dtype == types.float64:
        return Shape(tuple(kinds), result.count)
    raise TypeError(
        f"the result is {result}: a sweep inside compiled code returns a "
        "float64 or a homogeneous tuple of float64"
    )


def scratch_count(first: int, level: int) -> int:
    """
    Count the scratch arrays of a sweep.

    Parameters
    ----------
    first : int
        How many the first-order sweep takes.
    level : int
        Order of the sweep, from 1.

    Returns
    -------
    int
        Twice the count of the order below, and one more.
    """
    count = first
    for _ in range(level - 1):
        count = 2 * count + 1
    return count


def _parameters(shape: Shape, level: int, n_scratch: int) -> list[tuple[str, str]]:
    """
    List an entry's parameters after ``out``.

    Parameters
    ----------
    shape : Shape
        The function differentiated.
    level : int
        Order of the entry.
    n_scratch : int
        How many scratch arrays it takes.

    Returns
    -------
    list of tuple
        The IR type and the name of each parameter: the slots, the lengths,
        the scratch arrays and ``n_out``.
    """
    parameters = [
        ("double*" if kind == "array" else "double", f"%a{i}")
        for i, kind in enumerate(shape.slots(level))
    ]
    parameters += [("i64", f"%n{j}") for j in range(shape.n_arrays)]
    parameters += [("double*", f"%s{q}") for q in range(n_scratch)]
    parameters.append(("i64", "%nout"))
    return parameters


def entry_type(shape: Shape, level: int, n_scratch: int) -> str:
    """
    Spell the IR type of an entry.

    Parameters
    ----------
    shape : Shape
        The function differentiated.
    level : int
        Order of the entry.
    n_scratch : int
        How many scratch arrays it takes.

    Returns
    -------
    str
        The function type, ``void (double*, ...)``.
    """
    kinds = [kind for kind, _ in _parameters(shape, level, n_scratch)]
    return f"void ({', '.join(['double*', *kinds])})"


def entry_header(entry: str, shape: Shape, level: int, n_scratch: int) -> str:
    """
    Spell the ``define`` line of an entry.

    Parameters
    ----------
    entry : str
        Symbol to define.
    shape : Shape
        The function differentiated.
    level : int
        Order of the entry.
    n_scratch : int
        How many scratch arrays it takes.

    Returns
    -------
    str
        ``define void @entry(double* %out, ...)``, with no body.
    """
    declared = ", ".join(
        f"{kind} {name}" for kind, name in _parameters(shape, level, n_scratch)
    )
    return f"define void @{entry}(double* %out, {declared})"


def next_level_ir(
    below: str, entry: str, shape: Shape, level: int, scratch_below: int
) -> str:
    """
    Write the driver of one order's sweep.

    The entry asks Enzyme for the forward sweep of the order below, with
    every slot moving along a slot of its own. The lower sweep's result goes
    to the first scratch array, and its direction to ``out``.

    Parameters
    ----------
    below : str
        Symbol of the entry of order ``level - 1``.
    entry : str
        Symbol to define.
    shape : Shape
        The function differentiated.
    level : int
        Order of the entry to define, 2 or more.
    scratch_below : int
        How many scratch arrays the lower entry takes.

    Returns
    -------
    str
        IR to append to the module that defines `below`.
    """
    lower = shape.slots(level - 1)
    count = len(lower)
    passed = ["i32 %dup, double* %s0, double* %out"]
    for i, kind in enumerate(lower):
        real = "double*" if kind == "array" else "double"
        passed.append(f"i32 %dup, {real} %a{i}, {real} %a{count + i}")
    passed += [f"i32 %con, i64 %n{j}" for j in range(shape.n_arrays)]
    passed += [
        f"i32 %dup, double* %s{1 + 2 * q}, double* %s{2 + 2 * q}"
        for q in range(scratch_below)
    ]
    passed.append("i32 %con, i64 %nout")
    kind = entry_type(shape, level - 1, scratch_below)
    header = entry_header(entry, shape, level, 2 * scratch_below + 1)
    arguments = ",\n      ".join(passed)
    return f"""
declare void @__enzyme_fwddiff_order{level}(i8*, ...)

{header} {{
entry:
  %dup = load i32, i32* @enzyme_dup, align 4
  %con = load i32, i32* @enzyme_const, align 4
  call void (i8*, ...) @__enzyme_fwddiff_order{level}(
      i8* bitcast ({kind}* @{below} to i8*),
      {arguments})
  ret void
}}
"""


# --- the call site ------------------------------------------------------------------------


def _check_array(typ: Any, what: str, label: str) -> None:
    """
    Reject an argument that is not a contiguous 1-D float64 array.

    Parameters
    ----------
    typ : numba.core.types.Type
        The argument's type at the call site.
    what : str
        Name of the argument, for the message.
    label : str
        Name of the function differentiated.

    Raises
    ------
    numba.core.errors.TypingError
        If the type is anything else.
    """
    from numba.core import errors, types

    if not (
        isinstance(typ, types.Array)
        and typ.ndim == 1
        and typ.dtype == types.float64
        and typ.layout == "C"
    ):
        raise errors.TypingError(
            f"{label}: the sweep takes {what} as a contiguous 1-D float64 "
            f"array, not {typ}"
        )


def _check_scalar(typ: Any, what: str, label: str) -> None:
    """
    Reject an argument that is not a number.

    Parameters
    ----------
    typ : numba.core.types.Type
        The argument's type at the call site.
    what : str
        Name of the argument, for the message.
    label : str
        Name of the function differentiated.

    Raises
    ------
    numba.core.errors.TypingError
        If the type is not a float or an integer.
    """
    from numba.core import errors, types

    if not isinstance(typ, (types.Float, types.Integer)):
        raise errors.TypingError(f"{label}: {what} must be a number, not {typ}")


def make_sweep(
    linked: Lazy,
    shape: Shape,
    level: int,
    n_scratch: int,
    attach: Callable[[Any, Any], None],
    label: str,
) -> Any:
    """
    Make the intrinsic that calls a linked sweep.

    Parameters
    ----------
    linked : Lazy
        Gives ``(payload, symbol)`` once the sweep is built: what `attach`
        links, and the entry's name.
    shape : Shape
        The function differentiated.
    level : int
        Order of the sweep.
    n_scratch : int
        How many scratch arrays the entry takes.
    attach : callable
        Called as ``attach(context, payload)`` where the call is lowered, to
        link the sweep into the caller's code library.
    label : str
        Name of the function differentiated, for messages.

    Returns
    -------
    callable
        A Numba intrinsic taking ``(out, *slots, *scratch)``.
    """
    from llvmlite import ir
    from numba.core import cgutils, types
    from numba.extending import intrinsic

    slots = shape.slots(level)
    names = ["out", *(f"a{i}" for i in range(len(slots)))]
    names += [f"s{q}" for q in range(n_scratch)]
    real, i64 = ir.DoubleType(), ir.IntType(64)
    pointer = real.as_pointer()
    kinds = [pointer if kind == "array" else real for kind in slots]
    function_type = ir.FunctionType(
        ir.VoidType(),
        [pointer, *kinds, *([i64] * shape.n_arrays), *([pointer] * n_scratch), i64],
    )

    def typing(given: tuple[Any, ...]) -> Any:
        """
        Type one call of the sweep, building it if this is the first.

        Parameters
        ----------
        given : tuple
            The types of ``(out, *slots, *scratch)`` at the call site.

        Returns
        -------
        tuple
            The call's signature and the function that lowers it.
        """
        _check_array(given[0], "out", label)
        for i, kind in enumerate(slots):
            check = _check_array if kind == "array" else _check_scalar
            check(given[1 + i], f"argument {i}", label)
        for typ in given[1 + len(slots) :]:
            _check_array(typ, "a scratch array", label)
        payload, symbol = linked.get()

        def codegen(context: Any, builder: Any, signature: Any, args: Any) -> Any:
            """
            Lower the call.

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
                Numba's dummy value, since the sweep returns nothing.
            """
            given_types = signature.args
            call = [context.make_array(given_types[0])(context, builder, args[0]).data]
            lengths = []
            for i, kind in enumerate(slots):
                value, typ = args[1 + i], given_types[1 + i]
                if kind == "scalar":
                    call.append(context.cast(builder, value, typ, types.float64))
                    continue
                array = context.make_array(typ)(context, builder, value)
                call.append(array.data)
                if i < len(shape.kinds):
                    lengths.append(array.nitems)
            call += lengths
            for q in range(n_scratch):
                position = 1 + len(slots) + q
                scratch = context.make_array(given_types[position])
                call.append(scratch(context, builder, args[position]).data)
            call.append(ir.Constant(i64, shape.n_out))
            callee = cgutils.get_or_insert_function(
                builder.module, function_type, symbol
            )
            builder.call(callee, call)
            attach(context, payload)
            return context.get_dummy_value()

        return types.void(*given), codegen

    arguments = ", ".join(names)
    scope: dict[str, Any] = {"typing": typing}
    exec(  # noqa: S102
        f"def sweep(typingctx, {arguments}):\n    return typing(({arguments},))\n",
        scope,
    )
    return intrinsic(scope["sweep"])


def make_derivative(
    sweep: Any,
    shape: Shape,
    level: int,
    n_scratch: int,
    jit: Callable[[Callable[..., Any]], Any],
    allocate: str,
    scope: dict[str, Any],
) -> Any:
    """
    Wrap a sweep in the function compiled code calls.

    The function takes ``(out, *slots)`` and owns the scratch arrays, which
    live on the caller's stack.

    Parameters
    ----------
    sweep : callable
        The intrinsic :func:`make_sweep` made.
    shape : Shape
        The function differentiated.
    level : int
        Order of the sweep.
    n_scratch : int
        How many scratch arrays the sweep takes.
    jit : callable
        The backend's decorator for a function other compiled code calls.
    allocate : str
        The backend's stack array as the source of an expression, called
        ``(size, dtype)`` in compiled code.
    scope : dict
        The names `allocate` reads.

    Returns
    -------
    callable
        The compiled function.
    """
    from numba.core import types

    slots = [f"a{i}" for i in range(len(shape.slots(level)))]
    scratch = [f"s{q}" for q in range(n_scratch)]
    lines = [f"def derivative({', '.join(['out', *slots])}):"]
    lines += [f"    {name} = {allocate}({shape.n_out}, real)" for name in scratch]
    lines.append(f"    sweep({', '.join(['out', *slots, *scratch])})")
    names: dict[str, Any] = {**scope, "sweep": sweep, "real": types.float64}
    exec("\n".join(lines) + "\n", names)  # noqa: S102
    return jit(names["derivative"])
