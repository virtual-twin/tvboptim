"""Delay-adjoint gradient backend for the native solve loop.

Reverse-mode autodiff of the scan turns every delayed read (a gather) into a
scatter into a full-size cotangent of the history buffer, carried through the
loop. This backend instead keeps the history out of the backward entirely:

- The forward is today's step (same code), recording per step the loop state
  without the delayed couplings' histories, the reduced delayed messages
  ``summed_t`` of each delayed coupling, and the transmitted signal ``s_{t+1}``.
- The reverse runs the steps backwards. Per step it takes the VJP of the step
  with ``summed_t`` injected (so ``post``, the dynamics, instantaneous
  couplings and noise stay ordinary JAX), which yields ``mu_t = dL/dsummed_t``.
  Each ``mu_t`` goes into a ring of the last ``T`` steps. The delayed part of
  the gradient for a transmitted row ``u`` is then a gather from that ring at
  the row's read steps ``u + d``: the transpose of the delay (an advance), read from the
  future instead of scattered into the past.

Parameters closed over by the step are made explicit with
``jax.make_jaxpr`` so their cotangents come out of the per-step VJPs (the
pattern of ``jax.experimental.ode.odeint``).

Supported transformations: ``grad``/``value_and_grad``, ``jacrev``, ``vmap`` and ``pmap`` of
those, ``jax.hessian`` (forward over this reverse). Not supported: ``jvp``,
``jacfwd`` or ``linearize`` applied directly to the simulation.
"""

import warnings
from functools import partial
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from .core.bunch import Bunch
from .coupling.base import DelayedCoupling, InstantaneousCoupling, _sparse_endpoints
from .graph.sparse import SparseGraph
from .solvers.gradient import Autodiff, GradientChoice, _autodiff


def _unsupported(coupling, graph, params):
    name = type(coupling).__name__
    if not coupling._uses_standard_history():
        if type(coupling).compute is not DelayedCoupling.compute:
            return f"{name} overrides compute()"
        return f"{name} overrides standard history handling"
    if (
        coupling.PRE_USES_LOCAL
        and coupling._pre_mode(params, isinstance(graph, SparseGraph)) != "split"
    ):
        return f"{name} reads the target state in pre without a separable pre_source/pre_target"
    return None


def prepare_delay_adjoint(solver, network, n_steps, reduce, heterogeneous_delays):
    """Resolve structural support, then check parameter shapes on each trace."""
    method = solver.gradient

    def fallback(reason, *, silent=False):
        if not silent:
            if method.on_unsupported == "error":
                raise ValueError(
                    f"DelayAdjoint cannot run: {reason}. Use gradient=Autodiff()."
                )
            warnings.warn(
                f"DelayAdjoint falls back to Autodiff: {reason}.", stacklevel=4
            )
        return _autodiff, GradientChoice(Autodiff(method.horizon), method, reason)

    if heterogeneous_delays:
        return fallback("HeterogeneousNetwork is not supported")
    if network is None:
        return fallback("no delayed coupling", silent=True)

    # Only strip histories we own. All other state, including custom
    # updates, stays in the ordinary step VJP.
    delayed = {
        name: c
        for name, c in network.coupling.items()
        if isinstance(c, DelayedCoupling)
    }
    if not delayed:
        for name, coupling in network.coupling.items():
            if not isinstance(coupling, InstantaneousCoupling):
                return fallback(
                    f"coupling {name!r} ({type(coupling).__name__}) uses custom state"
                )
        return fallback("no delayed coupling", silent=True)
    if reduce is not None:
        return fallback("reduce is not supported yet")
    for name, coupling in delayed.items():
        reason = _unsupported(coupling, network.graph, coupling.params)
        if reason:
            return fallback(f"coupling {name!r}: {reason}")

    def execute(state, config, data, run):
        if not n_steps:
            return run(state)
        reads = []
        for name, coupling in delayed.items():
            params = config.coupling[name]
            reason = _unsupported(coupling, config.graph, params)
            if reason:
                fallback(f"coupling {name!r} with this call's parameters: {reason}")
                return run(state)
            reads.append(DelayedRead(name, coupling, data[name], params, config.graph))
        # Only the initial delay window is live. Reserve the write space
        # inside each scan so checkpoints never carry the full trajectory.
        for read in reads:
            if read.preallocated:
                initial = state.coupling[read.name]
                size = read.data.max_delay_steps + 1 + int(read.coupling._interpolating)
                state.coupling[read.name] = Bunch(
                    history=initial.history[:size], write_idx=initial.write_idx
                )

        def integrate(op, state, inputs, *, horizon=None):
            length = jax.tree.leaves(inputs)[0].shape[0]
            return delay_adjoint_scan(
                op,
                state,
                inputs,
                length,
                reads,
                horizon=horizon,
                # Even a single block must return a carry of the same shape.
                # Observed solves also use the outer loop for window cuts.
                carry_out=solver.block_size is not None
                or (method.horizon is not None and horizon is None),
            )

        return run(state, integrate)

    return execute, GradientChoice(method, method, accelerated=tuple(delayed))


def _detach_unread(tree, read):
    """``tree`` with the gradient stopped where ``read`` is False.

    For values whose layout the library knows: the signal, weights, delay
    fractions and ``EDGE_PARAMS`` after their build. Other parameters are
    never masked, since their shape does not say how ``pre`` uses them (a
    length-N vector may hold shared coefficients). Leaves ``read`` does not
    broadcast to unchanged are left as they are.
    """
    stop = jax.lax.stop_gradient

    def mask(v):
        shape = jnp.shape(v)
        if not shape or jnp.broadcast_shapes(shape, read.shape) != shape:
            return v
        return jnp.where(read, v, stop(v))

    return jax.tree.map(mask, tree)


class DelayedRead(NamedTuple):
    """One delayed coupling handled by the backend (values may be traced)."""

    name: str
    coupling: object
    data: Bunch
    params: Bunch
    graph: object

    @property
    def preallocated(self):
        return self.coupling.buffer_strategy == "preallocated"

    @property
    def mode(self):
        return self.coupling._pre_mode(self.params, isinstance(self.graph, SparseGraph))

    def stage_input(self, summed):
        """Apply local factors and post at each solver stage."""

        def compute(state):
            return self.coupling._post_summed(
                summed, state[self.data.local_indices], self.params, self.mode
            )

        return compute

    def pattern(self, steps, horizon):
        """Only truncated source transforms need a per-source reachability test.

        Exact source messages are already transformed and masked at write
        time. Edge and interpolated transforms use per-edge masks directly.
        """
        delays = self.data.delay_steps
        first = None
        need_first = (
            horizon is not None
            and not self.coupling._interpolating
            and self.mode != "edge"
        )
        if isinstance(self.graph, SparseGraph):
            target, source, _ = _sparse_endpoints(self.data, self.graph)
            if need_first:
                # A source without outgoing edges cannot reach this rollout.
                first = (
                    jnp.full(self.graph.weights.shape[1], steps, delays.dtype)
                    .at[source]
                    .min(delays)
                )
        else:
            target = jnp.arange(delays.shape[0])[:, None]
            if need_first:
                first = jnp.min(delays, axis=0)
        return delays, target, first

    def transmit(self, dynamics, row):
        return self.coupling._transmitted(self.data, dynamics, row)

    def _edge_layout(self):
        mask = self.data.get("_source_mask")
        if isinstance(self.graph, SparseGraph):
            _, source, _ = _sparse_endpoints(self.data, self.graph)
            if mask is not None:
                mask = mask[source][None, :]
            return (lambda x: x[:, source]), mask, self.graph.weights.data
        n = self.graph.weights.shape[0]
        return (
            (lambda x: jnp.broadcast_to(x[:, None, :], (x.shape[0], n, x.shape[1]))),
            mask,
            self.graph.weights,
        )

    def _edge_params(self, valid):
        if not self.coupling.EDGE_PARAMS:
            return self.params
        params = Bunch(self.coupling._build_pre_params(self.data, self.params))
        for name in self.coupling.EDGE_PARAMS:
            params[name] = _detach_unread(params[name], valid)
        return params

    def row_messages(self, s_row, valid, live, source_live):
        """Valid reads contribute parameter gradients even across a window cut."""
        to_edges, source_mask, weights = self._edge_layout()
        if self.data.get("stores_messages", False):
            messages = to_edges(s_row)
        elif source_live is not None:
            transform = self.coupling._source_messages
            messages = to_edges(transform(s_row, self.params, source_live))
            # Under truncation a source can feed several windows. Only
            # same-window reads reach the row, while all reach parameters.
            cut = to_edges(transform(jax.lax.stop_gradient(s_row), self.params))
            messages = jnp.where(live, messages, cut)
        else:
            x = _detach_unread(to_edges(s_row), live)
            if self.mode == "split":
                messages = self.coupling.pre_source(x, self.params)
            else:
                messages = self.coupling.pre(x, None, self._edge_params(valid))
        if source_mask is not None:
            messages = messages * source_mask
        return messages * _detach_unread(weights, valid)[None]

    def pair_messages(self, s_hi, s_lo, valid, live_hi, live_lo):
        """Interpolate before pre. Each row may lie in a different window."""
        to_edges, source_mask, weights = self._edge_layout()
        params = self._edge_params(valid)
        frac = _detach_unread(self.data.delay_frac, valid)[None]
        lo = _detach_unread(to_edges(s_lo), live_lo)
        hi = _detach_unread(to_edges(s_hi), live_hi)
        x = (1.0 - frac) * lo + frac * hi
        if self.mode == "split":
            messages = self.coupling.pre_source(x, params)
        else:
            messages = self.coupling.pre(x, None, params)
        if source_mask is not None:
            messages = messages * source_mask
        return messages * _detach_unread(weights, valid)[None]


def _strip(state, names):
    """Loop state without the coupling states of ``names``."""
    out = Bunch(state)
    out.coupling = Bunch({k: v for k, v in state.coupling.items() if k not in names})
    return out


def _zero_cotangent(x):
    dtype = jnp.result_type(x)
    if jnp.issubdtype(dtype, jnp.inexact):
        return jnp.zeros(jnp.shape(x), dtype)
    return np.zeros(jnp.shape(x), dtype=jax.dtypes.float0)


def _zeros_like_tree(tree):
    return jax.tree.map(_zero_cotangent, tree)


def _acc_add(acc, cts):
    """Integer leaves have float0 cotangents, which have no addition."""
    return [
        a if c.dtype == jax.dtypes.float0 else a + c
        for a, c in zip(acc, cts, strict=True)
    ]


def _convert(fn, *examples):
    """Make every captured tracer explicit, including integer delay indices.

    jax.closure_convert can leave JIT tracers in the backward closure when
    differentiating an already jitted model. Keep concrete constants static.
    """
    # Scan slices and indexed examples can have different sharding metadata
    # under pmap. Trace once and replay the flat step on the local arrays.
    closed, output = jax.make_jaxpr(fn, return_shape=True)(*examples)
    dynamic, static = eqx.partition(
        closed.consts, lambda x: isinstance(x, jax.core.Tracer)
    )
    values, structure = jax.tree.flatten(dynamic)
    result = jax.tree.structure(output)
    jaxpr = closed.jaxpr

    def call(constants, *args):
        consts = eqx.combine(structure.unflatten(constants), static)
        return result.unflatten(
            jax.core.eval_jaxpr(jaxpr, consts, *jax.tree.leaves(args))
        )

    return call, values, output


def _read_masks(pattern, row, steps, horizon, interpolate):
    """Separate valid reads (parameter gradients) from live reads (state gradients).

    Row u is written by step u-1. A window ends just before the next
    multiple of horizon. For initial rows the end is at most zero, so no
    step can send a gradient back into truncated initial history.
    """
    delays, _, first = pattern
    read_step = row + delays
    valid = (read_step >= 0) & (read_step < steps)

    def end(u):
        return ((u - 1) // horizon + 1) * horizon

    def live(u):
        return valid if horizon is None else valid & (read_step < end(u))

    if interpolate:
        return read_step, (valid, live(row - 1), live(row))
    source_live = (
        None
        if first is None
        else (row > 0) & (row + first < jnp.minimum(steps, end(row)))
    )
    return read_step, (valid, live(row), source_live)


def _history_boundary(initial, final_ct, steps, circular):
    """Transpose the final history in chronological order.

    The buffer contains the last D rows of [initial history, block writes].
    Prefix the final cotangent with the discarded zeros, then split at D.
    Only circular histories need rotation back from physical storage.
    """
    size = initial.history.shape[0]
    if circular:
        slots = (initial.write_idx + steps + jnp.arange(size)) % size
        final_ct = final_ct[slots]
    padded = jnp.pad(final_ct, ((steps, 0), (0, 0), (0, 0)))
    return padded[:size], padded[size:]


def _initial_history(state, ring, acc, pullback, newest, horizon, surviving):
    """Finish the reverse sweep in logical order, then undo the cursor shift."""
    history = state.history
    size = history.shape[0]
    slots = (jnp.arange(size) + state.get("write_idx", 0)) % size
    interpolate = newest is not None

    def tail(acc, k):
        row = k - (size - 1)
        rows = (history[slots[k]],)
        if interpolate:
            rows = (history[slots[k - 1]], *rows)
        ct_rows, ct_params = pullback(ring, row, rows)
        return _acc_add(acc, ct_params), ct_rows

    # Interpolated pairs overlap. The last row also belongs to the first
    # pair processed by the main scan, which supplies the newest contribution.
    acc, grads = jax.lax.scan(tail, acc, jnp.arange(int(interpolate), size))
    result = _zeros_like_tree(state)
    if horizon is None:
        if interpolate:
            older, newer = grads
            # newer belongs to slots 1..size-1, older to slots 0..size-2.
            logical = jnp.concatenate([older, newest[None]]).at[1:].add(newer)
        else:
            (logical,) = grads
        if surviving is not None:
            logical = logical + surviving
        result.history = jnp.zeros_like(history).at[slots].set(logical)
    return result, acc


def delay_adjoint_scan(
    op, state0, scan_inputs, n_steps, reads, horizon=None, *, carry_out=False
):
    """Run the solve scan with the delay-adjoint backward.

    Args:
        op: The step ``op(state, inputs, injected=None) -> (next_state, output)``.
        state0: Initial loop state ``Bunch(dynamics, coupling, external)``.
        scan_inputs: Per-step inputs (leading axis ``n_steps``).
        n_steps: Number of steps.
        reads: ``DelayedRead`` per eligible delayed coupling.
        carry_out: Return a compact final state for the next chunk. The outer
            loop handles horizon cuts when multiple chunks are used.
        horizon: Gradient horizon ``W`` (None: exact). Matches
            ``Autodiff(horizon=W)``, which cuts the whole carry at the start of
            every window ``t // W``: a read at step ``t`` passes gradient to row
            ``u`` (written by step ``u - 1``) only within the same window, the
            state cotangent stops at each window start, and the initial state
            and history get none. Weights and ``pre`` parameters are not part
            of the carry, so every read still contributes to their gradient.

    Returns:
        Final state (None if unused) and stacked outputs. Requires n_steps >= 1.
    """
    names = tuple(read.name for read in reads)
    S = int(n_steps)
    T = {read.name: state0.coupling[read.name].history.shape[0] for read in reads}

    preallocated = tuple(r.name for r in reads if r.preallocated)

    def reserve(state):
        if not preallocated:
            return state
        state = state.copy()
        for name in preallocated:
            buffer = state.coupling[name]
            buffer.history = jnp.pad(buffer.history, ((0, S), (0, 0), (0, 0)))
        return state

    def compact(state):
        if not carry_out:
            return None
        for name in preallocated:
            buffer = state.coupling[name]
            buffer.history = buffer.history[-T[name] :]
            buffer.write_idx = jnp.int32(T[name])
        return state

    # ---- the step functions (they close over traced config values) ----
    def rest_step(state, inputs, summed):
        injected = {r.name: r.stage_input(summed[r.name]) for r in reads}
        return op(state, inputs, injected=injected)

    def fwd_step(state, inputs):
        summed = Bunch()
        for read in reads:
            local = state.dynamics[read.data.local_indices]
            summed[read.name] = read.coupling._reduce_history(
                local,
                read.data,
                state.coupling[read.name],
                read.params,
                read.graph,
                read.mode,
            )
        nxt, out = rest_step(state, inputs, summed)
        s_next = Bunch()
        for read in reads:
            old = state.coupling[read.name]
            signal = read.transmit(nxt.dynamics, old.get("next_row"))
            nxt.coupling[read.name] = read.coupling._update_history_from_signal(
                read.data, old, signal
            )
            s_next[read.name] = signal
        return nxt, (out, (_strip(state, names), summed, s_next))

    # Interpolating couplings read a pair of rows per edge: their edge function
    # takes (s_hi, s_lo) = (row u - 1, row u) instead of one row.
    interp = {read.name: read.coupling._interpolating for read in reads}

    patterns = {read.name: read.pattern(S, horizon) for read in reads}

    # ---- closure conversion: closed-over tracers become explicit arguments ----
    ex_inputs = jax.tree.map(lambda x: x[0], scan_inputs)
    fwd_conv, fwd_c, (_, (_, residual)) = _convert(fwd_step, reserve(state0), ex_inputs)
    ex_state_nohist, ex_summed, ex_s = residual
    rest_conv, rest_c, _ = _convert(rest_step, ex_state_nohist, ex_inputs, ex_summed)
    edge_conv, edge_c, trans_conv, trans_c = {}, {}, {}, {}
    for read in reads:
        name = read.name
        _, masks = _read_masks(patterns[name], jnp.int32(1), S, horizon, interp[name])
        message = read.pair_messages if interp[name] else read.row_messages
        rows = (ex_s[name],) * (2 if interp[name] else 1)
        edge_conv[name], edge_c[name], _ = _convert(message, *rows, *masks)
        trans_conv[name], trans_c[name], _ = _convert(
            read.transmit, state0.dynamics, jnp.int32(0)
        )

    def run_forward(state0, scan_inputs, fwd_c):
        if horizon is None:
            return jax.lax.scan(lambda s, x: fwd_conv(fwd_c, s, x), state0, scan_inputs)

        # Values unchanged; cuts tangents at window starts as Autodiff does, so
        # differentiating the truncated gradient (e.g. jax.hessian) matches.
        def step(state, x):
            t, inputs = x
            state = jax.tree.map(
                lambda v: jnp.where(t % horizon == 0, jax.lax.stop_gradient(v), v),
                state,
            )
            return fwd_conv(fwd_c, state, inputs)

        return jax.lax.scan(step, state0, (jnp.arange(S), scan_inputs))

    @jax.custom_vjp
    def solve(state0, scan_inputs, fwd_c, rest_c, edge_c, trans_c, patterns):
        # Not differentiated: the same step, without recording residuals.
        def step(state, inputs):
            nxt, (out, _) = fwd_conv(fwd_c, state, inputs)
            return nxt, out

        final, outs = jax.lax.scan(step, reserve(state0), scan_inputs)
        return compact(final), outs

    def solve_fwd(state0, scan_inputs, fwd_c, rest_c, edge_c, trans_c, patterns):
        final, (outs, resid) = run_forward(reserve(state0), scan_inputs, fwd_c)
        # Reuse the preallocated writes as the transmitted signal tape.
        # Window cuts would detach earlier writes for higher derivatives.
        if horizon is None:
            for name in preallocated:
                resid[2][name] = final.coupling[name].history[T[name] :]
        return (compact(final), outs), (
            resid,
            final.dynamics,
            state0,
            scan_inputs,
            rest_c,
            edge_c,
            trans_c,
            patterns,
        )

    def solve_bwd(res, ct_outs):
        (
            resid,
            final_dynamics,
            state0,
            scan_inputs,
            rest_c,
            edge_c,
            trans_c,
            patterns,
        ) = res
        final_ct, ct_outs = ct_outs
        lam = (
            _strip(final_ct, names) if carry_out else _zeros_like_tree(ex_state_nohist)
        )
        surviving, emitted = {}, {}
        if carry_out:
            for name in names:
                initial = state0.coupling[name]
                surviving[name], emitted[name] = _history_boundary(
                    initial,
                    final_ct.coupling[name].history,
                    S,
                    circular="write_idx" in initial and name not in preallocated,
                )
        MU = {
            name: jnp.zeros((T[name],) + ex_summed[name].shape, ex_summed[name].dtype)
            for name in names
        }

        acc0 = _zeros_like_tree((rest_c, edge_c, trans_c))

        def pullback(name, ring, row, rows):
            """Gather future cotangents and differentiate one row or pair."""
            steps, masks = _read_masks(patterns[name], row, S, horizon, interp[name])
            target = patterns[name][1]
            g = ring[steps % T[name], :, target]
            g = jnp.where(masks[0][None], jnp.moveaxis(g, -1, 0), 0.0)

            def messages(constants, rows):
                return edge_conv[name](constants, *rows, *masks)

            _, vjp = jax.vjp(messages, edge_c[name], rows)
            ct_params, ct_rows = vjp(g)
            return ct_rows, ct_params

        def transmit_vjp(name, dyn, row, ct_row):
            row = row + (state0.coupling[name].get("next_row", 1) - 1)
            _, vjp = jax.vjp(
                trans_conv[name], trans_c[name], dyn, row.astype(jnp.int32)
            )
            ct_params, ct_dyn, _ = vjp(ct_row)
            return ct_dyn, ct_params

        # Row 0 is the newest initial-history slot (the forward reads it from
        # there, not from the initial dynamics).
        newest0 = {
            name: state0.coupling[name].history[
                (state0.coupling[name].get("write_idx", 0) - 1) % T[name]
            ]
            for name in names
            if interp[name]
        }
        # Interpolating couplings read row t - 1 with row t. Step t pulls the
        # cotangent of row t back to the dynamics it was transmitted from
        # (state_t; carrying it to step t - 1 instead is slower on GPU); for
        # t = 0 that row is the initial history, its cotangent row0_ct.
        row0_ct0 = {name: jnp.zeros_like(newest0[name]) for name in newest0}
        s_prev = {
            name: jnp.concatenate([newest0[name][None], resid[2][name][:-1]], axis=0)
            for name in newest0
        }

        def body(carry, x):
            lam_next, MU, (acc_rest, acc_edge, acc_trans), row0_ct = carry
            (
                t,
                (state_t, summed_t, s_next_t),
                dyn_next_t,
                inputs_t,
                ct_out_t,
                s_prev_t,
            ) = x
            row = t + 1
            lam_next = Bunch(lam_next)
            dyn = lam_next.dynamics
            acc_edge = dict(acc_edge)
            acc_trans = dict(acc_trans)
            row0_ct = dict(row0_ct)
            ct_rows_t = {}
            for name in names:
                rows = (s_next_t[name],)
                if interp[name]:
                    rows = (s_prev_t[name], *rows)
                ct_rows, ct_consts = pullback(name, MU[name], row, rows)
                ct_s = ct_rows[-1]
                if carry_out:
                    ct_s = ct_s + emitted[name][t]
                if interp[name]:
                    ct_rows_t[name] = jnp.where(t == 0, 0.0, ct_rows[0])
                    row0_ct[name] = jnp.where(t == 0, ct_rows[0], row0_ct[name])
                ct_dyn, ct_tc = transmit_vjp(name, dyn_next_t, row, ct_s)
                dyn = dyn + ct_dyn
                acc_edge[name] = _acc_add(acc_edge[name], ct_consts)
                acc_trans[name] = _acc_add(acc_trans[name], ct_tc)
            lam_next.dynamics = dyn

            _, rvjp = jax.vjp(rest_conv, rest_c, state_t, inputs_t, summed_t)
            ct_rc, ct_state, ct_inputs, ct_summed = rvjp((lam_next, ct_out_t))
            if horizon is not None:  # the carry is cut at each window start
                ct_state = jax.tree.map(
                    lambda c: (
                        jnp.where(t % horizon == 0, jnp.zeros_like(c), c)
                        if c.dtype != jax.dtypes.float0
                        else c
                    ),
                    ct_state,
                )
            # Added after the cut: the window masks already limit row t's
            # cotangent to reads in its own window.
            for name, ct_row_t in ct_rows_t.items():
                ct_dyn, ct_tc = transmit_vjp(name, state_t.dynamics, t, ct_row_t)
                ct_state = Bunch(ct_state)
                ct_state.dynamics = ct_state.dynamics + ct_dyn
                acc_trans[name] = _acc_add(acc_trans[name], ct_tc)
            MU = {name: MU[name].at[t % T[name]].set(ct_summed[name]) for name in names}
            acc_rest = _acc_add(acc_rest, ct_rc)
            return (ct_state, MU, (acc_rest, acc_edge, acc_trans), row0_ct), ct_inputs

        # Dynamics after step t: the next step's stored state, the final state last.
        dyn_next = jnp.concatenate(
            [resid[0].dynamics[1:], final_dynamics[None]], axis=0
        )
        xs = (jnp.arange(S), resid, dyn_next, scan_inputs, ct_outs, s_prev)
        (lam0, MU, (acc_rest, acc_edge, acc_trans), row0_ct), ct_inputs = jax.lax.scan(
            body, (lam, MU, acc0, row0_ct0), xs, reverse=True
        )

        ct_state0 = Bunch(lam0)
        ct_state0.coupling = Bunch(lam0.coupling)
        for name in names:
            ct_state0.coupling[name], acc_edge[name] = _initial_history(
                state0.coupling[name],
                MU[name],
                acc_edge[name],
                partial(pullback, name),
                row0_ct.get(name),
                horizon,
                surviving.get(name),
            )

        # Captures of the primal step are differentiated through the three
        # component pullbacks. Integer read patterns carry no gradient.
        return ct_state0, ct_inputs, None, acc_rest, acc_edge, acc_trans, None

    solve.defvjp(solve_fwd, solve_bwd)
    return solve(state0, scan_inputs, fwd_c, rest_c, edge_c, trans_c, patterns)
