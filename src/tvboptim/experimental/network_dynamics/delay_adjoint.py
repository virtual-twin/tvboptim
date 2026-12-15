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
``eqx.filter_closure_convert`` so their cotangents come out of the per-step VJPs (the
pattern of ``jax.experimental.ode.odeint``).

Supported transformations: ``grad``/``value_and_grad``, ``jacrev``, ``vmap`` of
those, ``jax.hessian`` (forward over this reverse). Not supported: ``jvp``,
``jacfwd`` or ``linearize`` applied directly to the simulation.
"""

import warnings
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from .core.bunch import Bunch
from .coupling._history import delay_counts
from .coupling.base import DelayedCoupling, InstantaneousCoupling, _sparse_endpoints
from .graph.sparse import SparseGraph
from .solvers.gradient import Autodiff, GradientChoice, _autodiff


def _unsupported(coupling, graph, params):
    name = type(coupling).__name__
    if not coupling._uses_standard_history():
        if type(coupling).compute is not DelayedCoupling.compute:
            return f"{name} overrides compute()"
        return f"{name} overrides standard history handling"
    if coupling.buffer_strategy != "circular":
        return (
            f"{name} uses buffer_strategy={coupling.buffer_strategy!r} (circular only)"
        )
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
    if solver.block_size is not None:
        return fallback("block_size is not supported yet")
    if reduce is not None:
        return fallback("reduce is not supported yet")
    for name, coupling in delayed.items():
        reason = _unsupported(coupling, network.graph, coupling.params)
        if reason:
            return fallback(f"coupling {name!r}: {reason}")

    def execute(op, state, inputs, config, data, finish):
        if not n_steps:
            return finish()
        reads = []
        for name, coupling in delayed.items():
            params = config.coupling[name]
            reason = _unsupported(coupling, config.graph, params)
            if reason:
                fallback(f"coupling {name!r} with this call's parameters: {reason}")
                return finish()
            reads.append(DelayedRead(name, coupling, data[name], params, config.graph))
        raw = delay_adjoint_scan(
            op, state, inputs, n_steps, reads, horizon=method.horizon
        )
        return finish(raw)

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
    def mode(self):
        return self.coupling._pre_mode(self.params, isinstance(self.graph, SparseGraph))

    def stage_input(self, summed):
        """Apply local factors and post at each solver stage."""

        def compute(state):
            return self.coupling._post_summed(
                summed, state[self.data.local_indices], self.params, self.mode
            )

        return compute

    def pattern(self, steps):
        """Read steps, destinations and per-source delay prefix counts."""
        delays = self.data.delay_steps
        n = self.graph.weights.shape[1]
        if isinstance(self.graph, SparseGraph):
            target, source, _ = _sparse_endpoints(self.data, self.graph)
        else:
            target = jnp.broadcast_to(
                jnp.arange(self.graph.weights.shape[0])[:, None], delays.shape
            )
            source = jnp.arange(n)
        counts = delay_counts(delays, source, self.data.max_delay_steps + 1, n)
        first = jnp.argmax(counts > 0, axis=0)
        return (
            delays,
            target,
            Bunch(
                below=jnp.pad(jnp.cumsum(counts, axis=0), ((1, 0), (0, 0))),
                first_delay=first,
                last_read_row=jnp.where(jnp.any(counts, axis=0), steps - 1 - first, -1),
            ),
        )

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

    def row_messages(self, s_row, valid, source_read, live=None, source_live=None):
        """Spread one row to all edges, detaching cross-window signals.

        Valid reads always contribute parameter gradients. A source may be
        read in several windows, so only same-window reads reach its state.
        """
        stop = jax.lax.stop_gradient
        to_edges, source_mask, weights = self._edge_layout()
        horizon = live is not None
        if not horizon:
            live, source_live = valid, source_read

        if self.data.get("stores_messages", False):
            messages = to_edges(s_row)
        elif self.mode != "edge":
            transform = self.coupling._source_messages
            messages = to_edges(transform(s_row, self.params, source_live))
            if horizon:
                cut = to_edges(transform(stop(s_row), self.params))
                messages = jnp.where(live, messages, cut)
        else:
            x = _detach_unread(to_edges(s_row), live)
            messages = self.coupling.pre(x, None, self._edge_params(valid))
        if source_mask is not None:
            messages = messages * source_mask
        return messages * _detach_unread(weights, valid)[None]

    def pair_messages(self, s_hi, s_lo, valid, live_hi=None, live_lo=None):
        """Interpolate before pre. Each row may lie in a different window."""
        to_edges, source_mask, weights = self._edge_layout()
        if live_hi is None:
            live_hi = live_lo = valid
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
    x = jnp.asarray(x)
    if jnp.issubdtype(x.dtype, jnp.inexact):
        return jnp.zeros(x.shape, x.dtype)
    return np.zeros(x.shape, dtype=jax.dtypes.float0)


def _zeros_like_tree(tree):
    return jax.tree.map(_zero_cotangent, tree)


def _is_float(x):
    return jnp.issubdtype(jnp.asarray(x).dtype, jnp.inexact)


def _acc_zeros(tree):
    """Float accumulators for the cotangents of ``tree`` (float32 zeros stand
    in for integer leaves, whose cotangents are dropped)."""
    return jax.tree.map(
        lambda x: jnp.zeros(jnp.shape(x), x.dtype if _is_float(x) else jnp.float32),
        tree,
    )


def _acc_add(acc, cts):
    """Add a list of cotangents to the accumulators, skipping float0."""
    return [a + c if _is_float(c) else a for a, c in zip(acc, cts)]


def _as_cotangent(primals, acc):
    """Accumulators as the cotangents of ``primals`` (float0 for integers)."""
    return jax.tree.map(
        lambda p, a: a.astype(p.dtype) if _is_float(p) else _zero_cotangent(p),
        primals,
        acc,
    )


def _convert(fn, *examples):
    """Make every captured tracer explicit, including integer delay indices.

    jax.closure_convert can leave JIT tracers in the backward closure when
    differentiating an already jitted model. Keep concrete constants static.
    """
    converted = eqx.filter_closure_convert(fn, *examples)
    dynamic, static = eqx.partition(converted, lambda x: isinstance(x, jax.core.Tracer))
    values, structure = jax.tree.flatten(dynamic)
    n = len(examples)

    def call(*args):
        fn = eqx.combine(structure.unflatten(args[n:]), static)
        return fn(*args[:n])

    return call, values


def delay_adjoint_scan(op, state0, scan_inputs, n_steps, reads, horizon=None):
    """Run the solve scan with the delay-adjoint backward.

    Args:
        op: The step ``op(state, inputs, injected=None) -> (next_state, output)``.
        state0: Initial loop state ``Bunch(dynamics, coupling, external)``.
        scan_inputs: Per-step inputs (leading axis ``n_steps``).
        n_steps: Number of steps.
        reads: ``DelayedRead`` per eligible delayed coupling.
        horizon: Gradient horizon ``W`` (None: exact). Matches
            ``Autodiff(horizon=W)``, which cuts the whole carry at the start of
            every window ``t // W``: a read at step ``t`` passes gradient to row
            ``u`` (written by step ``u - 1``) only within the same window, the
            state cotangent stops at each window start, and the initial state
            and history get none. Weights and ``pre`` parameters are not part
            of the carry, so every read still contributes to their gradient.

    Returns:
        The stacked per-step outputs of ``jax.lax.scan(op, state0, scan_inputs)``
        (the final loop state is not returned). Requires ``n_steps >= 1``.
    """
    names = tuple(read.name for read in reads)
    by_name = {read.name: read for read in reads}
    S = int(n_steps)
    T = {read.name: state0.coupling[read.name].history.shape[0] for read in reads}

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
            new = read.coupling.update_state(read.data, old, nxt.dynamics)
            nxt.coupling[read.name] = new
            # Recomputing the written row is cheaper than slicing it back
            # out of the history buffer (A40, dTOR).
            s_next[read.name] = read.coupling._transmitted(
                read.data, nxt.dynamics, old.get("next_row")
            )
        return nxt, (out, (_strip(state, names), summed, s_next))

    # Interpolating couplings read a pair of rows per edge: their edge function
    # takes (s_hi, s_lo) = (row u - 1, row u) instead of one row.
    interp = {read.name: read.coupling._interpolating for read in reads}

    def edge_fn(name):
        """Edge messages of a row (or interpolated pair) given its masks:
        ``(valid, source_read[, live, source_live])`` for a row,
        ``(valid[, live_hi, live_lo])`` for a pair (window masks only under a
        horizon)."""
        read = by_name[name]
        if interp[name]:
            return lambda s_hi, s_lo, masks: read.pair_messages(s_hi, s_lo, *masks)
        return lambda row, masks: read.row_messages(row, *masks)

    def trans_fn(name):
        read = by_name[name]
        return lambda dyn, row: read.coupling._transmitted(read.data, dyn, row)

    patterns = {read.name: read.pattern(S) for read in reads}

    # ---- closure conversion: closed-over tracers become explicit arguments ----
    ex_inputs = jax.tree.map(lambda x: x[0], scan_inputs)
    fwd_conv, fwd_c = _convert(fwd_step, state0, ex_inputs)
    _, (_, (ex_state_nohist, ex_summed, ex_s)) = jax.eval_shape(
        fwd_step, state0, ex_inputs
    )
    rest_conv, rest_c = _convert(rest_step, ex_state_nohist, ex_inputs, ex_summed)
    edge_conv, edge_c, trans_conv, trans_c = {}, {}, {}, {}
    n_window_masks = 0 if horizon is None else 2
    for name in names:
        ex_edge = jnp.ones(patterns[name][0].shape, bool)
        if interp[name]:
            ex_masks = (ex_edge,) * (1 + n_window_masks)
            ex_args = (ex_s[name], ex_s[name], ex_masks)
        else:
            ex_source = jnp.ones(ex_s[name].shape[-1], bool)
            ex_masks = (ex_edge, ex_source) * (1 + n_window_masks // 2)
            ex_args = (ex_s[name], ex_masks)
        edge_conv[name], edge_c[name] = _convert(edge_fn(name), *ex_args)
        trans_conv[name], trans_c[name] = _convert(
            trans_fn(name), state0.dynamics, jnp.int32(0)
        )

    def run_forward(state0, scan_inputs, fwd_c):
        if horizon is None:
            return jax.lax.scan(
                lambda s, x: fwd_conv(s, x, *fwd_c), state0, scan_inputs
            )

        # Values unchanged; cuts tangents at window starts as Autodiff does, so
        # differentiating the truncated gradient (e.g. jax.hessian) matches.
        def step(state, x):
            t, inputs = x
            state = jax.tree.map(
                lambda v: jnp.where(t % horizon == 0, jax.lax.stop_gradient(v), v),
                state,
            )
            return fwd_conv(state, inputs, *fwd_c)

        return jax.lax.scan(step, state0, (jnp.arange(S), scan_inputs))

    @jax.custom_vjp
    def solve(state0, scan_inputs, fwd_c, rest_c, edge_c, trans_c, patterns):
        # Not differentiated: the same step, without recording residuals.
        def step(state, inputs):
            nxt, (out, _) = fwd_conv(state, inputs, *fwd_c)
            return nxt, out

        return jax.lax.scan(step, state0, scan_inputs)[1]

    def solve_fwd(state0, scan_inputs, fwd_c, rest_c, edge_c, trans_c, patterns):
        final, (outs, resid) = run_forward(state0, scan_inputs, fwd_c)
        res = (
            resid,
            final.dynamics,
            state0,
            scan_inputs,
            fwd_c,
            rest_c,
            edge_c,
            trans_c,
            patterns,
        )
        return outs, res

    def solve_bwd(res, ct_outs):
        (
            resid,
            final_dynamics,
            state0,
            scan_inputs,
            fwd_c,
            rest_c,
            edge_c,
            trans_c,
            patterns,
        ) = res
        # Only the outputs are returned, so the final state has no cotangent.
        lam = jax.tree.map(
            lambda sd: _zero_cotangent(jnp.zeros(sd.shape, sd.dtype)), ex_state_nohist
        )
        MU = {
            name: jnp.zeros((T[name],) + ex_summed[name].shape, ex_summed[name].dtype)
            for name in names
        }

        acc0 = (_acc_zeros(rest_c), _acc_zeros(edge_c), _acc_zeros(trans_c))

        def window_end(row):
            """Last step of the window holding the step that wrote ``row``."""
            return ((row - 1) // horizon + 1) * horizon - 1

        def gather_mu(name, MU_name, row):
            """Read cotangents of row ``row`` per edge, the mask of reads inside
            the run and the read steps."""
            delay_steps, target = patterns[name][:2]
            read_step = row + delay_steps
            valid = (read_step >= 0) & (read_step <= S - 1)
            g = MU_name[read_step % T[name], :, target]  # [*edge, Qm]
            g = jnp.where(valid[None], jnp.moveaxis(g, -1, 0), 0.0)
            return g, valid, read_step

        def row_masks(name, row, valid, read_step, written):
            """``(valid, source_read[, live, source_live])`` for row ``row``.
            Under a horizon a read reaches the row only in the window of the
            step that wrote it; the initial history (``written`` False) gets
            no gradient then."""
            table = patterns[name][2]
            if written:  # row >= 1: one comparison per source
                source_read = row <= table.last_read_row
            else:
                age = -row
                below = table.below
                source_read = (
                    below[jnp.minimum(age + S, below.shape[0] - 1)] > below[age]
                )
            if horizon is None:
                return valid, source_read
            live = valid & (read_step <= window_end(row))
            if written:
                source_live = source_read & (row + table.first_delay <= window_end(row))
            else:
                source_live = jnp.zeros_like(source_read)
            return valid, source_read, live, source_live

        def pair_masks(row, valid, read_step):
            """``(valid[, live_hi, live_lo])`` for the pair (row ``row - 1``,
            row ``row``); each row keeps only reads in its own window."""
            if horizon is None:
                return (valid,)
            live_hi = valid & (read_step <= window_end(row - 1))
            live_lo = valid & (read_step <= window_end(row))
            return valid, live_hi, live_lo

        def edge_vjp(name, masks, *rows):
            """Pullback of the edge function at ``rows`` to the rows and the
            edge-function consts."""
            return jax.vjp(
                lambda *a: edge_conv[name](*a[: len(rows)], masks, *a[len(rows) :]),
                *rows,
                *edge_c[name],
            )[1]

        def delayed_row(name, MU_name, row, s_row, written):
            """Cotangent of transmitted row ``row`` from future reads, plus the
            edge-function const cotangents."""
            g, valid, read_step = gather_mu(name, MU_name, row)
            masks = row_masks(name, row, valid, read_step, written)
            ct_s, *ct_consts = edge_vjp(name, masks, s_row)(g)
            return ct_s, ct_consts

        def delayed_pair(name, MU_name, row, s_hi, s_lo):
            """Interpolated reads of the pair (row ``row - 1``, row ``row``):
            cotangents of both rows plus the const cotangents."""
            g, valid, read_step = gather_mu(name, MU_name, row)
            masks = pair_masks(row, valid, read_step)
            ct_hi, ct_lo, *ct_consts = edge_vjp(name, masks, s_hi, s_lo)(g)
            return ct_hi, ct_lo, ct_consts

        def transmit_vjp(name, dyn, row, ct_row):
            """Pull the cotangent of transmitted row ``row`` back to ``dyn``."""
            _, tvjp = jax.vjp(
                lambda d, *c: trans_conv[name](d, row.astype(jnp.int32), *c),
                dyn,
                *trans_c[name],
            )
            ct_dyn, *ct_tc = tvjp(ct_row)
            return ct_dyn, ct_tc

        # Row 0 is the newest initial-history slot (the forward reads it from
        # there, not from the initial dynamics).
        newest0 = {
            name: state0.coupling[name].history[
                (state0.coupling[name].write_idx - 1) % T[name]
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
                if interp[name]:
                    ct_hi, ct_lo, ct_consts = delayed_pair(
                        name, MU[name], row, s_prev_t[name], s_next_t[name]
                    )
                    ct_s = ct_lo
                    ct_rows_t[name] = jnp.where(t == 0, 0.0, ct_hi)
                    row0_ct[name] = jnp.where(t == 0, ct_hi, row0_ct[name])
                else:
                    ct_s, ct_consts = delayed_row(
                        name, MU[name], row, s_next_t[name], written=True
                    )
                ct_dyn, ct_tc = transmit_vjp(name, dyn_next_t, row, ct_s)
                dyn = dyn + ct_dyn
                acc_edge[name] = _acc_add(acc_edge[name], ct_consts)
                acc_trans[name] = _acc_add(acc_trans[name], ct_tc)
            lam_next.dynamics = dyn

            _, rvjp = jax.vjp(rest_conv, state_t, inputs_t, summed_t, *rest_c)
            ct_state, ct_inputs, ct_summed, *ct_rc = rvjp((lam_next, ct_out_t))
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

        # Initial-history rows u = 0, -1, ..., -(T-1). Step t reads physical
        # slot (w0 + t - 1 - d) % T, so row u = t - d lives at (w0 + u - 1) % T,
        # with w0 the initial write cursor. Logical index k = u + T - 1.
        ct_state0 = Bunch(lam0)
        ct_state0.coupling = Bunch(lam0.coupling)
        for name in names:
            H0 = state0.coupling[name].history
            w0 = state0.coupling[name].write_idx
            slot = (jnp.arange(T[name]) + w0) % T[name]

            if interp[name]:
                # Pairs (k - 1, k) of logical rows, k = 1 .. T-1; row 0 (k = T-1)
                # also gets the body's share from the pair (0, 1).
                def tail(acc_e, k, name=name, H0=H0, slot=slot):
                    u = k - (T[name] - 1)
                    ct_hi, ct_lo, ct_consts = delayed_pair(
                        name, MU[name], u, H0[slot[k - 1]], H0[slot[k]]
                    )
                    return _acc_add(acc_e, ct_consts), (ct_hi, ct_lo)

                acc_edge[name], (ct_his, ct_los) = jax.lax.scan(
                    tail, acc_edge[name], jnp.arange(1, T[name])
                )
                dH0_logical = (
                    jnp.zeros_like(H0)
                    .at[1:]
                    .add(ct_los)
                    .at[:-1]
                    .add(ct_his)
                    .at[T[name] - 1]
                    .add(row0_ct[name])
                )
            else:

                def tail(acc_e, k, name=name, H0=H0, slot=slot):
                    u = k - (T[name] - 1)
                    ct_row, ct_consts = delayed_row(
                        name, MU[name], u, H0[slot[k]], written=False
                    )
                    return _acc_add(acc_e, ct_consts), ct_row

                acc_edge[name], dH0_logical = jax.lax.scan(
                    tail, acc_edge[name], jnp.arange(T[name])
                )
            ct_cs = _zeros_like_tree(state0.coupling[name])
            if horizon is None:  # else cut at the start of window 0
                ct_cs.history = jnp.zeros_like(H0).at[slot].set(dH0_logical)
            ct_state0.coupling[name] = ct_cs

        return (
            ct_state0,
            ct_inputs,
            _zeros_like_tree(fwd_c),
            _as_cotangent(list(rest_c), acc_rest),
            {n: _as_cotangent(list(edge_c[n]), acc_edge[n]) for n in names},
            {n: _as_cotangent(list(trans_c[n]), acc_trans[n]) for n in names},
            _zeros_like_tree(patterns),
        )

    solve.defvjp(solve_fwd, solve_bwd)
    return solve(
        state0,
        scan_inputs,
        list(fwd_c),
        list(rest_c),
        {n: list(edge_c[n]) for n in names},
        {n: list(trans_c[n]) for n in names},
        patterns,
    )
