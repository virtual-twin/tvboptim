"""Numerically stable building blocks for dynamics models.

The naive formulas behind these functions return correct values almost
everywhere but give NaN or inaccurate gradients in a few regions, which is
easy to miss until an optimization fails. Use them in custom models in place
of the written-out expressions.
"""

import jax
import jax.numpy as jnp


def x_over_one_minus_exp(x, d):
    """Compute ``x / (1 - exp(-d * x))`` with stable values and gradients.

    This is the transfer function of the Wong-Wang models. The direct formula
    divides 0 by 0 at ``x = 0``, has an inaccurate derivative near zero, and
    gives NaN gradients once ``exp(-d * x)`` overflows. Here the value at zero
    is its limit ``1 / d`` and the slope there is ``1 / 2``.

    Parameters
    ----------
    x : array_like
        Input, e.g. ``a * I - b`` for the Wong-Wang models.
    d : array_like
        Scale inside the exponential.

    Returns
    -------
    array_like
        ``x / (1 - exp(-d * x))``.
    """
    return _y_over_one_minus_exp(d * x) / d


@jax.custom_jvp
def _y_over_one_minus_exp(y):
    """y / (1 - exp(-y)), equal to 1 at zero."""
    zero = y == 0
    y_safe = jnp.where(zero, 1.0, y)
    # expm1 keeps the quotient accurate near zero; for very negative y it
    # overflows to inf and the quotient goes to 0 without producing NaN.
    return jnp.where(zero, 1.0, y_safe / -jnp.expm1(-y_safe))


@_y_over_one_minus_exp.defjvp
def _y_over_one_minus_exp_jvp(primals, tangents):
    (y,), (y_dot,) = primals, tangents
    # The closed-form slope cancels near zero, so use its series there.
    small = jnp.abs(y) < 0.1
    t = jnp.where(small, y, 0.0)
    t2 = t * t
    series = 0.5 + t * (1 / 6 - t2 * (1 / 180 - t2 * (1 / 5040 - t2 / 151200)))

    # With u = |y| and m = 1 - exp(-u), both signs avoid exp of a positive number.
    # Masking u keeps the unused branch finite for higher derivatives.
    u = jnp.where(small, 1.0, jnp.abs(y))
    eu = jnp.exp(-u)
    m = -jnp.expm1(-u)
    numerator = jnp.where(y >= 0, m - u * eu, eu * (u - m))
    slope = jnp.where(small, series, numerator / (m * m))
    return _y_over_one_minus_exp(y), slope * y_dot
