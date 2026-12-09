#!/usr/bin/env bash
# Install a built wheel into a fresh environment and differentiate with it.
#
# Usage: check_wheel.sh <wheel>
#
# release.yml runs this on the runner and in a bare almalinux:9 container,
# whose glibc (2.34) and libstdc++ (GCC 11) are the oldest the wheel's
# manylinux_2_34 tag admits. uv refuses a wheel whose tag needs a newer
# glibc than the system's, and the smoke test drives the vendored clang,
# llvm-link, opt with the Enzyme plugin, and ld.lld, so a binary that needs
# a newer glibc or libstdc++ fails here and not on a user's machine. Needs
# `uv` on PATH and nothing else: uv fetches the interpreter.

set -euo pipefail

WHEEL="${1:?usage: check_wheel.sh <wheel>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_DIR="$(mktemp -d)/env"

# sed, not head: head exits after one line, ldd then dies of SIGPIPE, and
# pipefail fails the script.
ldd --version | sed -n 1p
uv venv --python 3.13 "$ENV_DIR"
VIRTUAL_ENV="$ENV_DIR" uv pip install "$WHEEL"

# Import through Python, not only from the unpacked files: 0.2.0 shipped
# unimportable, because __init__ looked its own version up under the
# distribution name this fork no longer uses.
"$ENV_DIR/bin/python" -c "
import numba_enzyme
print('numba_enzyme', numba_enzyme.__version__)
from numba_enzyme import grad, jacfwd, jacrev, jvp, vjp
"

"$ENV_DIR/bin/python" "$HERE/smoke_test.py"
