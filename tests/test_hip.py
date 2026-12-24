"""
Sweeps for ``numba.hip`` device functions.

What turns Enzyme's output into code for an AMD GPU is text, and is checked
here on any machine. The last test compiles a kernel that calls sweeps of
three orders, through ROCm's compiler and with no device, and needs
``numba-hip`` installed.
"""

import importlib.util
import os
import subprocess
import sys
import textwrap

import pytest

from numba_enzyme import hip, inkernel

ARCH = "gfx1100"


@pytest.mark.parametrize(
    ("symbol", "name"),
    [
        ("NUMBA_HIP__ZL3sind", "sin"),
        ("NUMBA_HIP__ZL3powdd", "pow"),
        ("NUMBA_HIP__ZL5atan2dd", "atan2"),
        ("NUMBA_HIP__ZL3sinf", "sinf"),  # the float32 overload
        ("NUMBA_HIP__ZL3powff", "powf"),
        ("NUMBA_HIP__ZL3powdf", None),  # mixed arguments
        ("NUMBA_HIP__ZL5ldexpdi", None),  # an integer argument
        ("NUMBA_HIP__Z25NUMBA_HIP_GET_global_id_xv", None),
        ("sin", None),
    ],
)
def test_device_library_maths_gets_its_libm_name(symbol, name):
    assert hip._libm_name(symbol) == name


@pytest.mark.parametrize(
    ("symbol", "arguments", "name"),
    [
        ("cos", 1, "NUMBA_HIP__ZL3cosd"),
        ("pow", 2, "NUMBA_HIP__ZL3powdd"),
        ("llvm.cos.f64", 1, "NUMBA_HIP__ZL3cosd"),
        ("llvm.pow.f64", 2, "NUMBA_HIP__ZL3powdd"),
        ("sinf", 1, "NUMBA_HIP__ZL3sinf"),
        ("llvm.exp.f32", 1, "NUMBA_HIP__ZL3expf"),
        ("erf", 1, "NUMBA_HIP__ZL3erfd"),  # not the float32 "er"
        ("erff", 1, "NUMBA_HIP__ZL3erff"),
        ("llvm.fabs.f64", 1, None),  # an instruction on the device
        ("llvm.sqrt.f64", 1, None),
        ("llvm.memset.p0i8.i64", 4, None),
        ("__enzyme_fwddiff", 1, None),
    ],
)
def test_a_sweep_calls_the_device_library(symbol, arguments, name):
    assert hip._device_name(symbol, arguments) == name


def test_two_spellings_of_a_function_become_one_declaration():
    text = textwrap.dedent(
        """\
        define double @f(double %x) {
          %a = call double @sin(double %x)
          %b = call double @llvm.sin.f64(double %a)
          ret double %b
        }
        declare double @sin(double)
        declare double @llvm.sin.f64(double) #0
        """
    )
    name = "NUMBA_HIP__ZL3sind"
    out = hip._to_device_library(text, {"sin": name, "llvm.sin.f64": name})
    assert out.count(f"call double @{name}(") == 2
    assert out.count("declare") == 1 and "llvm.sin" not in out


def test_the_differentiated_function_returns_into_real_storage():
    """
    Numba returns through its first argument, and a function returning
    ``None`` stores a null there. The driver once passed a null pointer for
    it. That store was then a write to address zero, the device's compiler
    took the code for unreachable, and the first sweeps on an MI300X hung or
    rejected every step.
    """
    shape = inkernel.Shape(("array", "scalar", "array"), 3)
    driver = hip._first_driver("f", "entry", shape)
    call = driver[driver.index("@__enzyme_fwddiff(i8* bitcast") :]
    first = call.split("\n")[1].strip()
    assert first == "i32 %con, i8* %slot,"
    assert "%returned = alloca i8*" in driver


def test_the_first_driver_moves_data_and_scalars_only():
    shape = inkernel.Shape(("array", "scalar"), 2)
    driver = hip._first_driver("f", "entry", shape)
    assert "define void @entry(double* %out, double* %a0, double %a1, " in driver
    assert "double* %a2, double %a3, i64 %n0, double* %s0, i64 %nout)" in driver
    assert "i32 %dup, double* %a0, double* %a2" in driver
    assert "i32 %dup, double %a1, double %a3" in driver
    assert "i32 %dup, double* %s0, double* %out" in driver


def test_an_order_is_the_sweep_of_the_order_below():
    shape = inkernel.Shape(("array", "scalar"), 2)
    driver = inkernel.next_level_ir("below", "entry", shape, 2, 1)
    assert "@__enzyme_fwddiff_order2(" in driver
    # the lower sweep's result goes to scratch, its direction to out
    assert "i32 %dup, double* %s0, double* %out" in driver
    assert "i32 %dup, double* %a0, double* %a4" in driver
    assert "i32 %dup, double %a3, double %a7" in driver
    assert "i32 %con, i64 %n0" in driver
    # the lower sweep's own scratch, with its direction
    assert "i32 %dup, double* %s1, double* %s2" in driver
    assert driver.count("double* %s") >= 3


def _reads_typed_pointers() -> bool:
    import llvmlite

    return llvmlite.__version__.startswith("0.44.")


@pytest.mark.skipif(
    not _reads_typed_pointers(), reason="needs llvmlite 0.44, as the sweeps do"
)
def test_allocas_move_to_the_stack_address_space():
    text = textwrap.dedent(
        """\
        define double @f(double %x) {
        entry:
          %a = alloca [2 x double], align 8
          %0 = alloca double, align 8
          %"b'ipa" = alloca double, align 8
          store double %x, double* %0, align 8
          %y = load double, double* %0, align 8
          ret double %y
        }
        """
    )
    out = hip._stack_allocas(text)
    assert out.count("addrspace(5)\n") == 3
    assert '%0 = addrspacecast double addrspace(5)* %"enzyme.stack.0" to double*' in out
    assert '%"enzyme.stack.b\'ipa" = alloca double, align 8, addrspace(5)' in out
    import llvmlite.binding as llvm

    # the casts stand where the allocas did, so the numbering still holds
    llvm.parse_assembly(out).verify()


def test_a_python_function_is_not_a_hip_device_function():
    assert not hip.is_hip_device_function(test_allocas_move_to_the_stack_address_space)


# numba.hip reads the architecture from the current device whenever it
# compiles. Replacing those lookups compiles a kernel on a machine with
# ROCm's compiler and no AMD GPU.
_COMPILE = r"""
import importlib, math, re
from numba import hip, types

ARCH = "gfx1100"
codegen, compiler, dispatcher, llvmutils = (
    importlib.import_module("numba.hip." + name)
    for name in ("codegen", "compiler", "dispatcher", "util.llvmutils")
)


class Device:
    amdgpu_arch = ARCH


class Context:
    device = Device()


for module in (compiler, dispatcher):
    module.get_current_device = lambda: Device()
codegen.devices.get_context = lambda *args, **kwargs: Context()

from numba_enzyme import inkernel, jvp


@hip.jit(device=True)
def f(y, t, p):
    return (y[0] * y[1] + p[1] * t, math.sin(t * p[0]) * y[0], y[1] ** 3 * p[0])


array = types.Array(types.float64, 1, "C")
first = jvp(f, signature=types.UniTuple(types.float64, 3)(array, types.float64, array), cc=ARCH)
second = jvp(first)
third = jvp(second)
groups = ", ".join("y, t, p" for _ in range(8))
scope = {"first": first, "second": second, "third": third, "hip": hip}
exec(
    "def kernel(out, y, p):\n"
    "    if hip.grid(1) < 1:\n"
    "        t = 0.37\n"
    "        first(out, y, t, p, y, t, p)\n"
    "        second(out, y, t, p, y, t, p, y, t, p, y, t, p)\n"
    f"        third(out, {groups})\n",
    scope,
)
python = scope["kernel"]
options = {"fastmath": False, "opt": 3}
compiled = compiler.compile_hip(
    python, types.void, (array, array, array), options=options, amdgpu_arch=ARCH
)
library, _ = compiled.target_context.prepare_hip_kernel(
    compiled.library, compiled.fndesc, False, False, options,
    python.__code__.co_filename, python.__code__.co_firstlineno,
)
assert len(bytes(library.get_codeobj(ARCH))) > 0
text = llvmutils.to_ir_fast(library.get_linked_llvm_ir(ARCH)).decode()
declared = re.findall(r'^declare [^@\n]*@"?([^"(\s]+)"?\(', text, flags=re.M)
undefined = sorted(name for name in declared if not name.startswith("llvm."))
assert not undefined, undefined
built = [record["what"] for record in inkernel.BUILDS]
for what in ("first order (hip)", "order 2 (hip)", "order 3 (hip)", "retarget order 3 (hip)"):
    assert what in built, built
"""


@pytest.mark.skipif(
    importlib.util.find_spec("numba") is None
    or importlib.util.find_spec("numba.hip") is None,
    reason="needs numba-hip",
)
@pytest.mark.skipif(
    inkernel.unavailable() is not None, reason=str(inkernel.unavailable())
)
def test_a_kernel_with_sweeps_of_three_orders_compiles_for_an_amd_gpu():
    """Through typing, lowering, linking and AMD's backend, with no symbol left undefined."""
    done = subprocess.run(
        [sys.executable, "-c", _COMPILE],
        env=dict(os.environ),
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-4000:]
