"""Buffer operations for delayed couplings, independent of message transforms.

Row zero is the newest initial sample. Step t reads row t - delay and
writes row t + 1. Indexed buffers point to the next slot to write.
"""

import jax
import jax.numpy as jnp

from ..core.bunch import Bunch
from .transport import (
    _gather_history,
    _interpolate_history,
    _roll_history,
    _write_history,
)


def read_history(strategy, data, state, source, *, interpolate):
    """Gather the rows used by the current step, in dense or sparse layout."""
    if strategy == "roll":
        lo = data.delay_indices
    else:
        lo = state.write_idx - 1 - data.delay_steps
        if strategy == "circular":
            lo = lo % data.buffer_size

    if not interpolate:
        return _gather_history(state.history, lo, source)

    # Interpolating histories include one extra older sample.
    hi = data.delay_indices_hi if strategy == "roll" else lo - 1
    if strategy == "circular":
        hi = hi % data.buffer_size
    return _interpolate_history(state.history, lo, hi, source, data.delay_frac)


def write_history(strategy, data, state, signal):
    """Advance the buffer by one accepted step."""
    if strategy == "roll":
        return Bunch(history=_roll_history(state.history, signal))

    history = _write_history(state.history, state.write_idx, signal)
    cursor = state.write_idx + 1
    if strategy == "circular":
        cursor = cursor % data.buffer_size
    return Bunch(history=history, write_idx=cursor)


def message_reads(state, delays, source, n_steps):
    """Find which initial slots and subsequent writes need a gradient.

    Used for nearest reads, including compact preallocated windows. The
    histogram counts outgoing edges per source and integer delay. A dense
    gather reads every pair, including cells with zero weight.
    """
    n_rows, _, n_sources = state.history.shape
    # When the prepared config is a jit constant, XLA would evaluate this
    # scatter at compile time, which takes seconds for large networks. The
    # barrier keeps it a runtime op, still traced so swept delays stay valid.
    delays = jax.lax.optimization_barrier(delays)
    counts = jnp.zeros((n_rows, n_sources), dtype=jnp.int32)
    counts = counts.at[delays, source].add(1)

    # An initial sample of age a is read if any delay d satisfies
    # a <= d < a + n_steps. Prefix sums also cover runs shorter than the
    # longest delay, where an interval can fall between two outgoing delays.
    below = jnp.pad(jnp.cumsum(counts, axis=0), ((1, 0), (0, 0)))
    cursor = state.get("write_idx", 0)  # rolling histories are oldest first
    age = (cursor - 1 - jnp.arange(n_rows)) % n_rows
    initial = below[jnp.minimum(age + n_steps, n_rows)] > below[age]

    # A written row u >= 1 can reach any receiver iff u + min_delay < n_steps.
    first_delay = jnp.argmax(counts > 0, axis=0)
    last = jnp.where(below[-1] > 0, n_steps - 1 - first_delay, -1)
    return initial, last
