"""Native solvers for network system.

This module provides native solver implementations that work with the
multi-coupling architecture. These solvers work with wrapped dynamics
functions that already include coupling computation.
"""

from typing import Any, Callable

import jax
import jax.numpy as jnp

from ..core.bunch import Bunch
from .base import AbstractSolver


def _tree_add_scaled(state, derivative, scale, noise_sample=0.0):
    """Return ``state + scale * derivative + noise`` for array or PyTree state.

    The deterministic public default is the scalar ``0.0``.  It cannot be
    passed as a third tree to ``jax.tree.map`` when ``state`` is segmented, so
    keep it as a broadcasted closed-over value in that case.  A supplied noise
    PyTree must have exactly the state structure.
    """
    state_structure = jax.tree.structure(state)
    if jax.tree.structure(noise_sample) == state_structure:
        return jax.tree.map(
            lambda y, dy, noise: y + scale * dy + noise,
            state,
            derivative,
            noise_sample,
        )
    noise_leaves = jax.tree.leaves(noise_sample)
    if len(noise_leaves) != 1 or jnp.ndim(noise_leaves[0]) != 0:
        raise ValueError("noise_sample must be scalar or match the state PyTree")
    scalar_noise = noise_leaves[0]
    return jax.tree.map(
        lambda y, dy: y + scale * dy + scalar_noise,
        state,
        derivative,
    )


def _tree_step(step_leaf, state, derivatives, noise_sample=0.0):
    """Apply an exact leaf-level solver expression over a state PyTree."""
    state_structure = jax.tree.structure(state)
    if jax.tree.structure(noise_sample) == state_structure:
        return jax.tree.map(step_leaf, state, *derivatives, noise_sample)
    noise_leaves = jax.tree.leaves(noise_sample)
    if len(noise_leaves) != 1 or jnp.ndim(noise_leaves[0]) != 0:
        raise ValueError("noise_sample must be scalar or match the state PyTree")
    scalar_noise = noise_leaves[0]
    return jax.tree.map(
        lambda y, *ds: step_leaf(y, *ds, scalar_noise), state, *derivatives
    )


class NativeSolver(AbstractSolver):
    """Base class for  Network Dynamics native solvers.

    Solvers integrate only the dynamics state. Coupling state management
    happens outside the solver in the scan loop.

    The dynamics_fn passed to step() should already have coupling computation
    bundled in via closure, so the solver only needs to worry about time
    integration of the dynamics state.
    """

    # Keep custom solvers free to initialize their own attributes. Unlike a
    # frozen dataclass, this also protects class defaults on subclasses.
    _settings = frozenset(
        {
            "block_size",
            "recompute_coupling_per_stage",
            "grad_horizon",
            "stage_time_centroid",
        }
    )

    def __setattr__(self, name, value):
        if name in self._settings and hasattr(self, name):
            raise AttributeError(
                f"{name} is read-only. Rebuild the solver and call prepare again."
            )
        super().__setattr__(name, value)

    def __delattr__(self, name):
        if name in self._settings:
            raise AttributeError(
                f"{name} is read-only. Rebuild the solver and call prepare again."
            )
        super().__delattr__(name)

    def __init__(
        self,
        block_size: int | None = None,
        recompute_coupling_per_stage: bool = False,
        grad_horizon: int | None = None,
    ):
        """
        Args:
            recompute_coupling_per_stage: If False (default), coupling
                inputs are evaluated once per step at ``(t, y_n)`` and held
                constant across all solver stages (Heun's
                predictor/corrector, RK4's k1..k4). If True, coupling is
                recomputed at each stage's own ``(time, state)``, costing
                ``n_stages`` coupling evaluations per step. Only the
                Network+NativeSolver path reads this; bare dynamics has no
                coupling and single-stage Euler is unaffected.

                For a delayed coupling that reads *only* the history
                (``DelayedLinearCoupling``), the two settings are bit-exact:
                the history buffer is a step-level carry and ``compute()``
                ignores the stage time, so the default just avoids redundant
                gathers. Freezing such a coupling is not free of error, but
                the error is a delay bias that ``precompute()`` removes
                analytically via the stage-time shift (see
                ``stage_time_centroid`` on AbstractSolver), not something
                per-stage evaluation would fix.

                They differ for any coupling whose value depends on the
                *stage state*: instantaneous couplings, and delayed couplings
                that also read a local state
                (``DelayedDifferenceCoupling``, ``DelayedKuramotoCoupling``).
                There freezing replaces ``c(t)`` by the constant ``c(t_n)``
                and pins the coupling component of the solution to first
                order regardless of the base method's order. Set True to
                recover full method order when the coupling varies fast
                relative to ``dt``.

                External inputs are always evaluated per stage regardless
                of this flag.
            block_size: The granularity of the nested block scan, and the
                one block unit for the streaming features. If None (default),
                the integration runs as a single ``jax.lax.scan`` and every
                step's carry is saved for the backward pass (the monolithic
                path; no blocking). If an int ``K``, the scan is split into an
                outer scan over blocks of ``K`` steps each wrapped in
                ``jax.checkpoint``, with an inner scan running the steps inside
                a block. The backward pass then only retains block-boundary
                carries and recomputes inner activations on demand. Trades
                roughly 1.3-1.7x gradient wall time (one extra forward
                recompute, added to an already backward-dominated cost) for
                ``O(n_steps/K + K)`` backward memory instead of ``O(n_steps)``.
                Peak memory is U-shaped in ``K``: small ``K`` inflates the
                outer block-boundary tape (``n_steps/K`` term), large ``K``
                inflates the per-block inner tape (``K`` term). The minimum
                sits near ``K = sqrt(n_steps)``. Forward-only execution has no
                backward activation tape, but blocking can still change
                its noise realization and observation execution grain.

                This same block is the unit that carries per-block streaming
                noise, prepared temporal observations, and the temporary online
                ``reduce`` accumulator when those features are used (so blocking
                *is* checkpointing; the checkpoint grain is ``block_size``).
                ``block_size`` was formerly named ``checkpoint_every``; once
                streaming noise is active a blocked run reseeds the noise
                relative to the monolithic path and when ``block_size``
                changes, even with the same key. For common-random-number
                comparisons, keep the key and block size fixed, choosing
                a block size that divides every compared gradient horizon.
                Alternatively, inject one identical full noise tensor via
                the experimental ``config._internal.noise_samples`` path,
                which requires storing that tensor.

                The memory model assumes a per-step carry whose size does
                not grow with ``n_steps``. This holds for the ``roll`` and
                ``circular`` delayed-coupling buffer strategies (history
                buffer size = ``max_delay_steps + 1``), but **not** for
                ``preallocated`` (history buffer grows linearly with
                ``n_steps``). Blocking still works correctly with
                ``preallocated``, but the practical memory win is much
                smaller because the carry itself dominates.
            grad_horizon: If None (default), the gradient is exact over the
                whole rollout. If an int ``W``, the integration runs as an
                outer scan over windows of ``W`` steps with the carry
                gradient severed (``jax.lax.stop_gradient``) at each window
                boundary: truncated backpropagation through time. Credit is
                assigned only within a window, so the backward ``T`` in the
                ``exp(T·Lambda)`` sensitivity growth becomes ``W·dt`` instead
                of the full horizon. The forward rollout is unchanged and
                bit-exact when the noise realization is fixed (including
                keeping ``block_size`` fixed); only the backward pass differs.

                ``grad_horizon`` and ``block_size`` are independent and
                nest. ``block_size`` is a *memory* granularity (how big a
                block to rematerialize on the backward pass, set by available
                RAM); ``grad_horizon`` is the *gradient horizon* (how far back
                credit is assigned, set by the slowest timescale of interest).
                The two block sizes are not the same number. When both are set,
                ``block_size`` tiles ``grad_horizon`` (each window is
                rematerialized as ``W / block_size`` blocks); the clean case is
                ``W % block_size == 0`` and ``n_steps % W == 0``, with
                remainders handled by a tail scan.

                Severing the carry bounds the gradient horizon but does **not**
                by itself bound activation memory: the full output is still
                stacked and the loss taped over the whole rollout. For a long
                rollout that needs both a bounded horizon and bounded memory,
                set both knobs (``grad_horizon`` for the horizon,
                ``block_size`` for memory within it). ``grad_horizon`` set
                with ``block_size=None`` is a gradient-stability fix only.

                TBPTT biases toward fast timescales: any credit assignment
                longer than ``W·dt`` is zeroed, so too short a window can null
                the gradient of genuinely slow parameters. The window is a real
                hyperparameter. For SDEs it is well-defined because noise is
                fixed per call (common random numbers), so each window is a
                deterministic map given its noise.
        """
        self.block_size = block_size
        self.recompute_coupling_per_stage = recompute_coupling_per_stage
        self.grad_horizon = grad_horizon

    def step(
        self,
        dynamics_fn: Callable,
        t: float,
        state: Any,
        dt: float,
        params: Bunch,
        noise_sample: Any = 0.0,
    ) -> tuple[Any, Any]:
        """Single integration step for dynamics state.

        Args:
            dynamics_fn: Dynamics function (t, state, params) -> (derivatives, auxiliaries)
                        Coupling is already computed inside via closure
            t: Current time
            state: Network state array [n_states, n_nodes]
            dt: Time step
            params: Parameters (params.dynamics, etc.)
            noise_sample: Scaled noise for SDEs [n_states, n_nodes]
                         Default 0.0 for deterministic systems

        Returns:
            Tuple of (next_state, auxiliaries):
                - next_state: Updated network state array [n_states, n_nodes]
                - auxiliaries: Auxiliary variables array [n_auxiliaries, n_nodes]
                              Empty array if no auxiliaries
        """
        raise NotImplementedError("Subclasses must implement step()")


class Euler(NativeSolver):
    """Euler method

    For ODEs: Standard Euler when noise_sample=0
    For SDEs: Euler-Maruyama when noise_sample provided
    """

    stage_time_centroid = 0.0

    def step(
        self,
        dynamics_fn: Callable,
        t: float,
        state: Any,
        dt: float,
        params: Bunch,
        noise_sample: Any = 0.0,
    ) -> tuple[Any, Any]:
        """Euler integration step: y_{n+1} = y_n + dt * f(t, y_n) + noise.

        Args:
            dynamics_fn: Dynamics function (t, state, params) -> (derivatives, auxiliaries)
            t: Current time
            state: Current state [n_states, n_nodes]
            dt: Time step
            params: Parameters
            noise_sample: Pre-scaled noise increment

        Returns:
            Tuple of (next_state, auxiliaries):
                - next_state: Next state [n_states, n_nodes]
                - auxiliaries: Auxiliary variables at current time [n_auxiliaries, n_nodes]
        """
        # Compute derivatives and auxiliaries (coupling already inside dynamics_fn)
        result = dynamics_fn(t, state, params)

        # Handle both formats: just derivatives or (derivatives, auxiliaries)
        if isinstance(result, tuple):
            derivatives, auxiliaries = result
        else:
            derivatives = result
            auxiliaries = jnp.array([])  # Empty array for no auxiliaries

        # Euler step for state integration
        next_state = _tree_add_scaled(state, derivatives, dt, noise_sample)

        return next_state, auxiliaries


class Heun(NativeSolver):
    """Heun's method (improved Euler).

    Two-stage method with predictor-corrector structure.
    For SDEs: Stochastic Heun method.

    Note: Whether the coupling input is held constant across the two stages
    or recomputed per stage is decided outside ``step`` by the
    ``recompute_coupling_per_stage`` flag (see ``NativeSolver``); the
    ``dynamics_fn`` passed here already encodes that choice via closure.
    """

    # b = (1/2, 1/2), c = (0, 1)  ->  sum b_i c_i = 1/2
    stage_time_centroid = 0.5

    def step(
        self,
        dynamics_fn: Callable,
        t: float,
        state: Any,
        dt: float,
        params: Bunch,
        noise_sample: Any = 0.0,
    ) -> tuple[Any, Any]:
        """Heun integration step with predictor-corrector.

        Args:
            dynamics_fn: Dynamics function (t, state, params) -> (derivatives, auxiliaries)
            t: Current time
            state: Current state [n_states, n_nodes]
            dt: Time step
            params: Parameters
            noise_sample: Pre-scaled noise increment

        Returns:
            Tuple of (next_state, auxiliaries):
                - next_state: Next state [n_states, n_nodes]
                - auxiliaries: Auxiliary variables from FIRST evaluation [n_auxiliaries, n_nodes]
                              (represents valid state at current time t)
        """
        # First evaluation: k1 = f(t, y_n)
        result1 = dynamics_fn(t, state, params)

        # Handle both formats and extract first evaluation results
        if isinstance(result1, tuple):
            k1, auxiliaries = result1  # Keep auxiliaries from first evaluation
        else:
            k1 = result1
            auxiliaries = jnp.array([])

        # Predictor step
        y_pred = _tree_add_scaled(state, k1, dt, noise_sample)

        # Second evaluation: k2 = f(t + dt, y_pred)
        result2 = dynamics_fn(t + dt, y_pred, params)

        # Extract k2 (discard auxiliaries from second evaluation)
        if isinstance(result2, tuple):
            k2 = result2[0]
        else:
            k2 = result2

        # Corrector: average drift, apply noise once
        next_state = _tree_step(
            lambda y, d1, d2, noise: y + dt * 0.5 * (d1 + d2) + noise,
            state,
            (k1, k2),
            noise_sample,
        )

        return next_state, auxiliaries


class RungeKutta4(NativeSolver):
    """Classical 4th order Runge-Kutta method (RK4).

    Four-stage explicit method with high accuracy for smooth ODEs.
    For SDEs: Applies noise at the end of the RK4 step.

    Note: Whether the coupling input is held constant across the four stages
    or recomputed per stage is decided outside ``step`` by the
    ``recompute_coupling_per_stage`` flag (see ``NativeSolver``); the
    ``dynamics_fn`` passed here already encodes that choice via closure.
    """

    # b = (1/6, 1/3, 1/3, 1/6), c = (0, 1/2, 1/2, 1)  ->  sum b_i c_i = 1/2
    stage_time_centroid = 0.5

    def step(
        self,
        dynamics_fn: Callable,
        t: float,
        state: Any,
        dt: float,
        params: Bunch,
        noise_sample: Any = 0.0,
    ) -> tuple[Any, Any]:
        """RK4 integration step with four evaluations.

        Args:
            dynamics_fn: Dynamics function (t, state, params) -> (derivatives, auxiliaries)
            t: Current time
            state: Current state [n_states, n_nodes]
            dt: Time step
            params: Parameters
            noise_sample: Pre-scaled noise increment (applied at end of step)

        Returns:
            Tuple of (next_state, auxiliaries):
                - next_state: Next state [n_states, n_nodes]
                - auxiliaries: Auxiliary variables from FIRST evaluation [n_auxiliaries, n_nodes]
                              (represents valid state at current time t)
        """
        # First evaluation: k1 = f(t, y_n)
        result1 = dynamics_fn(t, state, params)

        # Handle both formats and extract first evaluation results
        if isinstance(result1, tuple):
            k1, auxiliaries = result1  # Keep auxiliaries from first evaluation
        else:
            k1 = result1
            auxiliaries = jnp.array([])

        # Second evaluation: k2 = f(t + dt/2, y_n + dt/2 * k1)
        result2 = dynamics_fn(
            t + 0.5 * dt, _tree_add_scaled(state, k1, 0.5 * dt), params
        )
        k2 = result2[0] if isinstance(result2, tuple) else result2

        # Third evaluation: k3 = f(t + dt/2, y_n + dt/2 * k2)
        result3 = dynamics_fn(
            t + 0.5 * dt, _tree_add_scaled(state, k2, 0.5 * dt), params
        )
        k3 = result3[0] if isinstance(result3, tuple) else result3

        # Fourth evaluation: k4 = f(t + dt, y_n + dt * k3)
        result4 = dynamics_fn(t + dt, _tree_add_scaled(state, k3, dt), params)
        k4 = result4[0] if isinstance(result4, tuple) else result4

        # RK4 combination: y_{n+1} = y_n + dt/6 * (k1 + 2*k2 + 2*k3 + k4) + noise
        next_state = _tree_step(
            lambda y, d1, d2, d3, d4, noise: (
                y + (dt / 6.0) * (d1 + 2.0 * d2 + 2.0 * d3 + d4) + noise
            ),
            state,
            (k1, k2, k3, k4),
            noise_sample,
        )

        return next_state, auxiliaries


class BoundedSolver(NativeSolver):
    """Wrapper that enforces hard bounds on solver output via clipping.

    Wraps any native solver and clips the output state to specified bounds.
    Useful for ensuring states remain in valid ranges (e.g., firing rates ≥ 0).

    The bounds support flexible broadcasting:
    - Scalar: same bound for all states/nodes
    - [n_states]: different bounds per state variable
    - [n_states, n_nodes]: different bounds per state per node
    - State-matching PyTree: different broadcastable bounds for each state leaf

    Use -jnp.inf or jnp.inf to disable clipping for specific states/nodes.

    Args:
        base_solver: The underlying solver to wrap
        low: Lower bound(s) for state clipping (default: -inf, no clipping)
        high: Upper bound(s) for state clipping (default: +inf, no clipping)

    Example:
        # Ensure all states stay in [0, 1]
        solver = BoundedSolver(Euler(), low=0.0, high=1.0)

        # Different bounds per state variable
        solver = BoundedSolver(
            Heun(),
            low=jnp.array([0.0, -5.0]),  # state 0: ≥0, state 1: ≥-5
            high=jnp.array([1.0, 5.0])   # state 0: ≤1, state 1: ≤5
        )

        # Different bounds for heterogeneous state groups
        solver = BoundedSolver(
            Heun(),
            low=Bunch(cortex=jnp.array([[0.0]]), relay=-jnp.inf),
            high=Bunch(cortex=jnp.array([[1.0]]), relay=jnp.inf),
        )
    """

    _settings = NativeSolver._settings | {"base_solver", "low", "high", "_low", "_high"}

    def __init__(
        self,
        base_solver: NativeSolver,
        low: Any = -jnp.inf,
        high: Any = jnp.inf,
    ):
        # Deliberately skip NativeSolver.__init__: block_size,
        # recompute_coupling_per_stage and grad_horizon are delegated to
        # base_solver via the properties below so that wrapping a solver does
        # not silently lose those settings.
        self.base_solver = base_solver
        self._low = self._bound_tree(low)
        self._high = self._bound_tree(high)

    @classmethod
    def _bound_tree(cls, bound):
        # Keep a snapshot even when callers edit nested containers in place.
        leaves, structure = jax.tree.flatten(bound)
        return structure, tuple(cls._normalize_bound_leaf(x) for x in leaves)

    @property
    def low(self):
        return jax.tree.unflatten(*self._low)

    @property
    def high(self):
        return jax.tree.unflatten(*self._high)

    @staticmethod
    def _normalize_bound_leaf(bound):
        """Convert a bound leaf to an array and preserve state-axis broadcasting."""
        bound = jnp.asarray(bound)
        return bound[:, None] if bound.ndim == 1 else bound

    @staticmethod
    def _match_bound_tree(bound, state, name):
        """Broadcast one bound leaf or require an exact state PyTree structure."""
        bound_structure = jax.tree.structure(bound)
        state_structure = jax.tree.structure(state)
        if bound_structure == state_structure:
            return bound
        if bound_structure == jax.tree.structure(jnp.asarray(0.0)):
            return jax.tree.map(lambda _state: bound, state)
        raise ValueError(
            f"BoundedSolver {name} must be a scalar/array or match the state "
            f"PyTree; got {bound_structure} for state {state_structure}"
        )

    @property
    def block_size(self):
        return self.base_solver.block_size

    @property
    def recompute_coupling_per_stage(self):
        return self.base_solver.recompute_coupling_per_stage

    @property
    def grad_horizon(self):
        return self.base_solver.grad_horizon

    @property
    def stage_time_centroid(self):
        return self.base_solver.stage_time_centroid

    def step(
        self,
        dynamics_fn: Callable,
        t: float,
        state: Any,
        dt: float,
        params: Bunch,
        noise_sample: Any = 0.0,
    ) -> tuple[Any, Any]:
        """Integration step with state clipping.

        Delegates to base solver, then clips output state to bounds.
        Input state is not clipped (already clipped from previous iteration).

        Args:
            dynamics_fn: Dynamics function (t, state, params) -> (derivatives, auxiliaries)
            t: Current time
            state: Current state array or PyTree of state arrays
            dt: Time step
            params: Parameters
            noise_sample: Pre-scaled scalar, array, or matching PyTree increment

        Returns:
            Tuple of (next_state, auxiliaries):
                - next_state: Clipped state array or PyTree
                - auxiliaries: Auxiliary-variable array or PyTree
        """
        # Delegate to wrapped solver
        next_state, auxiliaries = self.base_solver.step(
            dynamics_fn, t, state, dt, params, noise_sample
        )

        low = self._match_bound_tree(self.low, next_state, "low")
        high = self._match_bound_tree(self.high, next_state, "high")
        next_state = jax.tree.map(jnp.clip, next_state, low, high)

        return next_state, auxiliaries
