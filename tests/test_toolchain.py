import os
import subprocess
from pathlib import Path

import pytest

from numba_enzyme.toolchain import Toolchain, ToolchainError, get_toolchain


def test_get_toolchain_resolves_existing_executables():
    get_toolchain.cache_clear()
    tc = get_toolchain()
    assert isinstance(tc, Toolchain)
    for path in (tc.clang, tc.llvm_link, tc.opt, tc.llvm_extract):
        assert path.is_file()
        assert os.access(path, os.X_OK)
    assert tc.enzyme_plugin.is_file()
    get_toolchain.cache_clear()


def test_missing_tool_raises_toolchain_error(monkeypatch):
    get_toolchain.cache_clear()
    monkeypatch.setattr(
        "numba_enzyme.toolchain._VENDOR_DIR", Path("/nonexistent/vendor")
    )
    monkeypatch.setattr(
        "numba_enzyme.toolchain._DEV_VENDOR_DIR", Path("/nonexistent/dev-vendor")
    )
    monkeypatch.setattr("numba_enzyme.toolchain._which", lambda name: None)
    with pytest.raises(ToolchainError, match="bootstrap_dev_toolchain.py"):
        get_toolchain()
    get_toolchain.cache_clear()


def test_plugin_path_override(monkeypatch, tmp_path):
    get_toolchain.cache_clear()
    monkeypatch.setattr(
        "numba_enzyme.toolchain._VENDOR_DIR", tmp_path / "absent-vendor"
    )
    monkeypatch.setattr(
        "numba_enzyme.toolchain._DEV_VENDOR_DIR", tmp_path / "absent-dev-vendor"
    )
    fake_plugin = tmp_path / "LLVMEnzyme-15.so"
    fake_plugin.write_bytes(b"not a real plugin, just here for a stat check")
    monkeypatch.setenv("NUMBA_ENZYME_PLUGIN_PATH", str(fake_plugin))
    system_tools = _make_fake_system_tools(tmp_path)
    monkeypatch.setattr(
        "numba_enzyme.toolchain._which", lambda name: system_tools[name]
    )
    tc = get_toolchain()
    assert tc.enzyme_plugin == fake_plugin
    get_toolchain.cache_clear()


def _make_fake_vendor_dir(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    enzyme_dir = tmp_path / "enzyme"
    enzyme_dir.mkdir()
    for name in ("clang", "llvm-link", "opt", "llvm-extract"):
        fake = bin_dir / name
        fake.write_bytes(b"#!/bin/sh\n")
        fake.chmod(0o755)
    plugin = enzyme_dir / "LLVMEnzyme-15.so"
    plugin.write_bytes(b"not a real plugin, just here for a stat check")
    return tmp_path


def _make_fake_system_tools(tmp_path):
    tools = {}
    for name in ("clang-15", "llvm-link-15", "opt-15", "llvm-extract-15"):
        path = tmp_path / name
        path.write_bytes(b"#!/bin/sh\n")
        path.chmod(0o755)
        tools[name] = path
    return tools


def test_vendored_toolchain_is_preferred_when_present(monkeypatch, tmp_path):
    get_toolchain.cache_clear()
    vendor_dir = _make_fake_vendor_dir(tmp_path)
    monkeypatch.setattr("numba_enzyme.toolchain._VENDOR_DIR", vendor_dir)

    tc = get_toolchain()
    assert tc.clang == vendor_dir / "bin" / "clang"
    assert tc.llvm_link == vendor_dir / "bin" / "llvm-link"
    assert tc.opt == vendor_dir / "bin" / "opt"
    assert tc.llvm_extract == vendor_dir / "bin" / "llvm-extract"
    assert tc.enzyme_plugin == vendor_dir / "enzyme" / "LLVMEnzyme-15.so"
    get_toolchain.cache_clear()


def test_bootstrapped_development_toolchain_is_second_choice(monkeypatch, tmp_path):
    get_toolchain.cache_clear()
    absent_vendor = tmp_path / "absent-installed-vendor"
    development_vendor = _make_fake_vendor_dir(tmp_path / "development")
    monkeypatch.setattr("numba_enzyme.toolchain._VENDOR_DIR", absent_vendor)
    monkeypatch.setattr("numba_enzyme.toolchain._DEV_VENDOR_DIR", development_vendor)
    monkeypatch.setenv("PATH", "/nonexistent")

    tc = get_toolchain()
    assert tc.clang == development_vendor / "bin" / "clang"
    assert tc.enzyme_plugin == (development_vendor / "enzyme" / "LLVMEnzyme-15.so")
    get_toolchain.cache_clear()


def test_falls_back_to_system_when_vendor_dir_absent(monkeypatch, tmp_path):
    get_toolchain.cache_clear()
    absent_dir = tmp_path / "does-not-exist"
    monkeypatch.setattr("numba_enzyme.toolchain._VENDOR_DIR", absent_dir)
    monkeypatch.setattr("numba_enzyme.toolchain._DEV_VENDOR_DIR", absent_dir)
    plugin = tmp_path / "LLVMEnzyme-15.so"
    plugin.write_bytes(b"plugin")
    monkeypatch.setenv("NUMBA_ENZYME_PLUGIN_PATH", str(plugin))
    system_tools = _make_fake_system_tools(tmp_path)
    monkeypatch.setattr(
        "numba_enzyme.toolchain._which", lambda name: system_tools[name]
    )

    tc = get_toolchain()
    assert tc.clang != absent_dir / "bin" / "clang"
    assert tc.clang.is_file()
    get_toolchain.cache_clear()


_AMDGCN_MODULE = """
target datalayout = "e-p:64:64-p1:64:64-p5:32:32-i64:64-n32:64-S32-G1"
target triple = "amdgcn-amd-amdhsa"

@enzyme_dup = external global i32

declare double @sin(double)
declare double @__enzyme_fwddiff(i8*, ...)

define double @f(double* %x) {
entry:
  %v = load double, double* %x, align 8
  %s = call double @sin(double %v)
  %r = fmul double %s, %v
  ret double %r
}

define double @df(double* %x, double* %dx) {
entry:
  %dup = load i32, i32* @enzyme_dup, align 4
  %r = call double (i8*, ...) @__enzyme_fwddiff(
      i8* bitcast (double (double*)* @f to i8*),
      i32 %dup, double* %x, double* %dx)
  ret double %r
}
"""


def test_enzyme_differentiates_a_module_for_amd_gpus(tmp_path):
    """
    A caller that targets AMD GPUs through numba.hip hands this toolchain
    IR with the amdgcn triple and links the sweep for the device
    itself. LLVM 15 has no AMD backend built in here, and needs none: the
    pass works on the IR.
    """
    get_toolchain.cache_clear()
    try:
        tc = get_toolchain()
    except ToolchainError as exc:
        pytest.skip(str(exc))
    source = tmp_path / "amdgcn.ll"
    source.write_text(_AMDGCN_MODULE)
    done = subprocess.run(
        [
            str(tc.opt),
            f"-load-pass-plugin={tc.enzyme_plugin}",
            "-passes=enzyme",
            "-S",
            str(source),
            "-o",
            "-",
        ],
        capture_output=True,
        text=True,
    )
    get_toolchain.cache_clear()
    assert done.returncode == 0, done.stderr
    assert 'target triple = "amdgcn-amd-amdhsa"' in done.stdout
    assert "@fwddiffef" in done.stdout
    assert "@__enzyme_fwddiff(i8* bitcast" not in done.stdout
    # the derivative of sin: an intrinsic the caller maps to the device library
    assert "cos" in done.stdout
