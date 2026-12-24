"""
Sweeps of plain-Numba functions, called from nopython code.

The first order is checked against the analytic Jacobian to rounding, and
every higher order against central differences of the order below, which
Enzyme built as well.
"""

import math

import numba
import numpy as np
import pytest
from numba import types

from numba_enzyme import inkernel, jvp, njit

pytestmark = pytest.mark.skipif(
    inkernel.unavailable() is not None, reason=str(inkernel.unavailable())
)

ARRAY = types.Array(types.float64, 1, "C")
SIGNATURE = types.UniTuple(types.float64, 3)(ARRAY, types.float64, ARRAY)

Y = np.array([1.3, -0.7])
T = 0.37
P = np.array([2.0, 0.5])
X = (Y, T, P)
DIRECTIONS = {
    "u": (np.array([0.3, -1.0]), 0.7, np.array([1.0, -2.0])),
    "v": (np.array([0.1, 0.2]), -0.4, np.array([0.5, 0.25])),
    "w": (np.array([-0.6, 0.9]), 0.2, np.array([0.3, 0.1])),
    "a": (np.array([0.2, 0.5]), 0.3, np.array([-0.1, 0.4])),
    "b": (np.array([0.7, -0.2]), 0.1, np.array([0.2, 0.2])),
    "c": (np.array([-0.3, 0.4]), 0.6, np.array([0.1, -0.5])),
    "d": (np.array([0.5, 0.5]), -0.2, np.array([0.3, 0.7])),
}


def f(y, t, p):
    scratch = njit.stack_array(2, np.float64)
    scratch[0] = y[0] * y[1]
    scratch[1] = math.sin(t * p[0])
    return (scratch[0] + p[1] * t, scratch[1] * y[0], y[1] ** 3 * p[0] + t * t)


def jacobian_times(direction):
    """``Df(X)[direction]``, by hand."""
    dy, dt, dp = direction
    c = math.cos(T * P[0])
    return np.array(
        [
            Y[1] * dy[0] + Y[0] * dy[1] + P[1] * dt + T * dp[1],
            math.sin(T * P[0]) * dy[0] + P[0] * c * Y[0] * dt + T * c * Y[0] * dp[0],
            3 * Y[1] ** 2 * P[0] * dy[1] + 2 * T * dt + Y[1] ** 3 * dp[0],
        ]
    )


def compiled(derivative, n_groups):
    """A nopython function that calls ``derivative`` with ``n_groups`` of ``(y, t, p)``."""
    names = ", ".join(f"y{g}, t{g}, p{g}" for g in range(n_groups))
    scope = {"derivative": derivative}
    exec(f"def call(out, {names}):\n    derivative(out, {names})\n", scope)  # noqa: S102
    return numba.njit(scope["call"])


def moved(point, direction, step):
    return tuple(x + step * d for x, d in zip(point, direction))


FIRST = jvp(f, signature=SIGNATURE)
SECOND = jvp(FIRST)
THIRD = jvp(SECOND)


def sweep(call, *groups):
    out = np.zeros(3)
    call(out, *(part for group in groups for part in group))
    return out


@pytest.mark.parametrize("name", list(DIRECTIONS))
def test_the_first_order_is_the_jacobian_times_the_direction(name):
    out = sweep(compiled(FIRST, 2), X, DIRECTIONS[name])
    exact = jacobian_times(DIRECTIONS[name])
    np.testing.assert_allclose(out, exact, rtol=1e-13, atol=1e-13)


def test_the_second_order_is_the_sweep_of_the_sweep():
    """``(out, x, u, v, w)`` is ``D2f[u, v] + Df[w]``."""
    first, second = compiled(FIRST, 2), compiled(SECOND, 4)
    u, v, w = (DIRECTIONS[name] for name in "uvw")
    h = 1e-5
    exact = (
        sweep(first, moved(X, v, h), moved(u, w, h))
        - sweep(first, moved(X, v, -h), moved(u, w, -h))
    ) / (2 * h)
    np.testing.assert_allclose(sweep(second, X, u, v, w), exact, rtol=1e-8, atol=1e-8)


def test_the_third_order_is_the_sweep_of_the_second():
    """``(out, x, u, v, w, a, b, c, d)`` moves each of the second order's groups."""
    second, third = compiled(SECOND, 4), compiled(THIRD, 8)
    low = [DIRECTIONS[name] for name in "uvw"]
    high = [DIRECTIONS[name] for name in "abcd"]
    h = 1e-5

    def at(step):
        return sweep(
            second, *(moved(g, d, step) for g, d in zip([X, *low], high, strict=True))
        )

    exact = (at(h) - at(-h)) / (2 * h)
    np.testing.assert_allclose(
        sweep(third, X, *low, *high), exact, rtol=1e-7, atol=1e-7
    )


def test_a_zero_direction_leaves_the_plain_bilinear_form():
    second = compiled(SECOND, 4)
    u, v = DIRECTIONS["u"], DIRECTIONS["v"]
    zero = (np.zeros(2), 0.0, np.zeros(2))
    np.testing.assert_allclose(
        sweep(second, X, u, v, zero), sweep(second, X, v, u, zero), rtol=1e-12
    )


def one_value(x, s):
    return x[0] * x[1] * s


def one_tuple(x, s):
    return (x[0] * x[1] * s,)


@pytest.mark.parametrize(
    ("function", "result"),
    [(one_value, types.float64), (one_tuple, types.UniTuple(types.float64, 1))],
)
def test_one_result_comes_bare_or_in_a_tuple(function, result):
    derivative = jvp(function, signature=result(ARRAY, types.float64))

    @numba.njit
    def call(out, x, s, dx, ds):
        derivative(out, x, s, dx, ds)

    x, dx = np.array([2.0, 3.0]), np.array([1.0, -1.0])
    out = np.zeros(1)
    call(out, x, 5.0, dx, 0.5)
    assert out[0] == pytest.approx((3.0 - 2.0) * 5.0 + 6.0 * 0.5, rel=1e-14)


def test_arguments_may_be_longer_than_the_function_reads():
    first = compiled(FIRST, 2)
    u = DIRECTIONS["u"]
    long_y = np.concatenate([Y, [9.0, 9.0, 9.0]])
    long_p = np.concatenate([P, [7.0]])
    out = sweep(first, (long_y, T, long_p), u)
    np.testing.assert_allclose(out, jacobian_times(u), rtol=1e-13, atol=1e-13)


def test_a_sweep_is_built_once_for_a_function_and_signature():
    def g(x, s):
        return (x[0] * s, x[1] + s)

    signature = types.UniTuple(types.float64, 2)(ARRAY, types.float64)
    derivative = jvp(g, signature=signature)
    assert jvp(g, signature=signature) is derivative
    assert jvp(numba.njit(g), signature=signature) is derivative

    @numba.njit
    def twice(out, x, s, dx, ds):
        derivative(out, x, s, dx, ds)
        derivative(out, x, s, dx, ds)

    before = len(inkernel.BUILDS)
    twice(np.zeros(2), np.ones(2), 2.0, np.ones(2), 0.0)
    built = [record["what"] for record in inkernel.BUILDS[before:]]
    assert built == ["first order"]


def test_two_closures_of_one_source_get_their_own_sweeps():
    def scaled(factor):
        def g(x, s):
            return (factor * x[0] * s, x[1])

        return g

    signature = types.UniTuple(types.float64, 2)(ARRAY, types.float64)
    double, triple = (jvp(scaled(k), signature=signature) for k in (2.0, 3.0))

    @numba.njit
    def call(out, x, s, dx, ds):
        double(out[0], x, s, dx, ds)
        triple(out[1], x, s, dx, ds)

    out = np.zeros((2, 2))
    call(out, np.array([1.0, 1.0]), 1.0, np.array([1.0, 0.0]), 0.0)
    np.testing.assert_array_equal(out[:, 0], [2.0, 3.0])


def test_a_function_that_allocates_is_refused():
    def allocating(x, s):
        work = np.zeros(2)
        work[0] = x[0] * s
        return (work[0], x[1])

    derivative = jvp(
        allocating, signature=types.UniTuple(types.float64, 2)(ARRAY, types.float64)
    )

    @numba.njit
    def call(out, x, s, dx, ds):
        derivative(out, x, s, dx, ds)

    with pytest.raises(Exception, match="allocates from numba's heap"):
        call(np.zeros(2), np.ones(2), 1.0, np.ones(2), 0.0)


def test_a_stack_array_needs_a_constant_size():
    @numba.njit
    def total(n):
        work = njit.stack_array(4, np.float64)
        other = njit.stack_array(n, np.float64)
        return work.sum() + other.sum() + work.shape[0] + other.shape[0]

    assert total(3) == 7.0


def test_a_poisoned_stack_array_starts_as_nan_where_it_can():
    poisoned = njit.make_stack_array(math.nan)

    @numba.njit
    def first():
        reals = poisoned(3, np.float64)
        counts = poisoned(3, np.int32)
        return reals[0], counts[0]

    real, count = first()
    assert math.isnan(real) and count == 0


@pytest.mark.parametrize(
    "signature",
    [
        types.float64(types.float32),
        types.float64(types.Array(types.float64, 2, "C")),
        types.float32(types.float64),
        types.Tuple((types.float64, types.int64))(types.float64),
    ],
)
def test_a_signature_of_other_types_is_refused(signature):
    with pytest.raises(TypeError, match="sweep inside compiled code"):
        jvp(one_value, signature=signature)


def test_only_jvp_is_provided_for_nopython_callers():
    from numba_enzyme import grad, jacfwd

    for transform in (grad, jacfwd):
        with pytest.raises(TypeError, match="only jvp"):
            transform(one_value, signature=types.float64(ARRAY, types.float64))


def test_a_wrong_argument_at_the_call_site_is_a_typing_error():
    @numba.njit
    def call(out, x, s):
        FIRST(out, x, x, x, x, s, x)

    with pytest.raises(numba.TypingError, match="must be a number"):
        call(np.zeros(3), np.ones(2), 1.0)


def test_a_configured_tool_directory_must_hold_the_tools(monkeypatch, tmp_path):
    monkeypatch.setenv(inkernel.TOOLS_ENV_VAR, str(tmp_path))
    with pytest.raises(inkernel.EnzymeUnavailable, match="lacks opt.*Enzyme plugin"):
        inkernel.find_tools()


def test_scratch_doubles_and_one_more_with_every_order():
    assert [inkernel.scratch_count(0, k) for k in (1, 2, 3)] == [0, 1, 3]
    assert [inkernel.scratch_count(1, k) for k in (1, 2, 3)] == [1, 3, 7]
