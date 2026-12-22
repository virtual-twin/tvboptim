"""Gradient methods for the native solvers.

A gradient method decides how gradients are computed through a simulation;
the simulation itself is unchanged. Pass one to a native solver, for example
``Heun(gradient=DelayAdjoint())``; the default is ``Autodiff()``. Where a
method does not apply, the solve uses ``Autodiff`` or raises, as the method's
``on_unsupported`` says, and the prepared model reports the choice
(``model.gradient``).
"""

from dataclasses import dataclass
from numbers import Integral
from typing import Literal


def _check_horizon(horizon):
    if horizon is not None and (
        isinstance(horizon, bool) or not isinstance(horizon, Integral) or horizon < 1
    ):
        raise ValueError(f"horizon must be a positive int or None, got {horizon!r}")


class GradientMethod:
    """Base class of the gradient methods.

    Native solvers accept the built-in ``Autodiff`` and ``DelayAdjoint``
    methods. Defining new gradient methods by subclassing is unsupported.
    Both methods target the same derivative for a given horizon. Rounding
    differences can accumulate over long simulations, especially in float32.
    """


@dataclass(frozen=True)
class Autodiff(GradientMethod):
    """Reverse-mode JAX autodiff through the solve loop (the default).

    Supports every JAX transformation, including forward mode. With the
    solver's ``block_size`` set, each block is checkpointed: backward memory
    grows with the number of blocks instead of the number of steps.

    Args:
        horizon: If None (default), the gradient is exact over the whole
            rollout. If an int ``W``, the integration runs as an outer scan
            over windows of ``W`` steps with the carry gradient severed
            (``jax.lax.stop_gradient``) at each window boundary: truncated
            backpropagation through time. Credit is assigned only within a
            window, so the backward ``T`` in the ``exp(T·Lambda)`` sensitivity
            growth becomes ``W·dt`` instead of the full horizon. The forward
            rollout is unchanged and bit-exact when the noise realization is
            fixed (including keeping ``block_size`` fixed); only the backward
            pass differs.

            ``horizon`` and ``block_size`` are independent and nest.
            ``block_size`` is a *memory* granularity (how big a block to
            rematerialize on the backward pass, set by available RAM);
            ``horizon`` is the *gradient horizon* (how far back credit is
            assigned, set by the slowest timescale of interest). When both
            are set, ``block_size`` tiles ``horizon`` (each window is
            rematerialized as ``W / block_size`` blocks). A ``W`` that is not
            a multiple of ``block_size`` is rounded to the nearest multiple,
            at least one block, with a warning. If ``n_steps`` is not a
            multiple of the resulting window, the last window is shorter.

            Severing the carry bounds the gradient horizon but does **not** by
            itself bound activation memory: the full output is still stacked
            and the loss taped over the whole rollout. For a long rollout that
            needs both, set both (``horizon`` for the horizon, ``block_size``
            for memory within it).

            Truncation biases toward fast timescales: any credit assignment
            longer than ``W·dt`` is zeroed, so too short a window can null the
            gradient of genuinely slow parameters. The window is a real
            hyperparameter. For SDEs it is well-defined because noise is fixed
            per call (common random numbers), so each window is a
            deterministic map given its noise.
    """

    horizon: int | None = None

    def __post_init__(self):
        _check_horizon(self.horizon)


@dataclass(frozen=True)
class DelayAdjoint(GradientMethod):
    """Adjoint (backward-in-time) gradient for delayed couplings (experimental).

    Computes gradients with a backward pass in time (the adjoint method). For
    delayed couplings it uses that the backward of a delay is an advance: the
    gradient of a signal sent at time ``t`` is read from the later steps that
    received it. Autodiff instead adds every step's gradient into a full-size
    copy of the history buffer. Avoiding that work can reduce runtime and
    memory use without changing the forward simulation.

    Standard delayed couplings support circular, rolling and preallocated
    histories. The transform ``pre`` can use source signals and per-edge
    parameters (``EDGE_PARAMS``). Target-dependent transforms require a
    separable ``pre_source``/``pre_target`` pair.

    The backward pass evaluates ``pre`` also on
    history values the simulation never reads, with the gradient of those
    values detached, so it matches ``Autodiff`` also where ``pre``'s
    derivative is infinite (``sqrt(0)``). Parameters are not detached: a
    ``pre`` whose derivative with respect to a parameter is not finite on an
    unread value (``sqrt(s + p)`` or ``s**p`` at ``s = 0``) can give NaN
    where ``Autodiff`` does not.
    Custom subclasses must not override the history methods (``compute``,
    ``update_state`` and their internal helpers); the backend reads and writes
    the history itself. Independent custom couplings alongside a supported
    delayed coupling retain their own state and ordinary autodiff. Their
    history can still dominate memory. See ``model.gradient.accelerated``
    for the names of the specialized couplings.

    With ``block_size``, a monitor passed to ``observe=`` consumes one block
    at a time. The backward pass recomputes each block and propagates
    gradients through its initial history. Only ``horizon`` cuts gradients.
    With ``recompute_coupling_per_stage`` the delayed read runs once per
    step and the target factors and ``post`` run at each stage.
    Using legacy ``reduce`` triggers the unsupported-feature
    policy. Standard instantaneous networks use ``Autodiff`` silently.

    Use ``grad``, ``value_and_grad`` or ``jacrev`` for reverse mode.
    Gradients can be mapped with ``vmap`` or ``pmap``. Forward-over-reverse
    ``jax.hessian`` also works. Use ``Autodiff()`` for ``jax.jvp``,
    ``jax.jacfwd`` or ``jax.linearize`` applied directly to the simulation.

    Args:
        horizon: If None (default), the gradient is exact over the whole
            rollout. If an int ``W``, gradients are truncated to windows of
            ``W`` steps exactly as with ``Autodiff(horizon=W)``: nothing flows
            across a window start, including through the delayed couplings'
            histories, so the initial state and history get no gradient.
        on_unsupported: ``"warn"`` (default) falls back to ``Autodiff`` (with
            the same ``horizon``) and a warning when the network or solver uses
            an unsupported feature; ``"error"`` raises instead.
    """

    horizon: int | None = None
    on_unsupported: Literal["warn", "error"] = "warn"

    def __post_init__(self):
        _check_horizon(self.horizon)
        if self.on_unsupported not in ("warn", "error"):
            raise ValueError(
                f"on_unsupported must be 'warn' or 'error', got {self.on_unsupported!r}"
            )


@dataclass(frozen=True)
class GradientChoice:
    """The gradient method a prepared native model uses (``model.gradient``).

    Decided at ``prepare``. A call whose parameter shapes rule the method out
    falls back (or raises) as ``on_unsupported`` says, with a warning; this
    report keeps the prepare-time choice.

    Attributes:
        method: The method in use.
        requested: The method the solver asked for.
        accelerated: Names of couplings whose histories use the specialized scan.
        reason: Why ``method`` differs from ``requested``, else None.
    """

    method: GradientMethod
    requested: GradientMethod
    reason: str | None = None
    accelerated: tuple[str, ...] = ()


def _autodiff(state, config, data, run):
    return run(state)


def _prepare_gradient(
    solver, network=None, *, n_steps=0, reduce=None, heterogeneous_delays=False
):
    """Choose an execution function once, leaving traced shapes to each call.

    Each method owns its mathematical target and any fallback policy. The
    ordinary solve remains available via run(state). A method can supply
    its own integration operation while reusing the native execution loop.
    """
    method = solver.gradient
    if isinstance(method, Autodiff):
        return _autodiff, GradientChoice(method, method)

    from ..delay_adjoint import prepare_delay_adjoint

    return prepare_delay_adjoint(solver, network, n_steps, reduce, heterogeneous_delays)
