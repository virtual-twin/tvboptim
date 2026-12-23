"""Delay-adjoint gradient backend: contract tests.

- Gradient equality with the autodiff backend over all floating-point config
  leaves (parameters, weights, initial state and history), for arbitrary output
  cotangents, short and wrapping runs, dense and sparse graphs, noise, and a mix
  with an instantaneous coupling.
- Gradient method selection: fallback to ``Autodiff`` with a reason (or an
  error on request), silent ``Autodiff`` where there is nothing to do, the
  solver options, and the JAX transformations ``DelayAdjoint`` supports.
"""

import warnings
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from tvboptim.experimental.network_dynamics import (
    Bunch,
    HeterogeneousNetwork,
    Network,
    NodeGroup,
    SignalRoute,
    prepare,
)
from tvboptim.experimental.network_dynamics.coupling import (
    PER_SOURCE,
    AbstractCoupling,
    DelayedCoupling,
    DelayedDifferenceCoupling,
    DelayedKuramotoCoupling,
    DelayedLinearCoupling,
    DelayedSigmoidalJansenRit,
    LinearCoupling,
    SigmoidalJansenRit,
    SubspaceCoupling,
)
from tvboptim.experimental.network_dynamics.dynamics.tvb import (
    JansenRit,
    Kuramoto,
    Linear,
)
from tvboptim.experimental.network_dynamics.graph import (
    DenseDelayGraph,
    SparseDelayGraph,
)
from tvboptim.experimental.network_dynamics.noise.gaussian import AdditiveNoise
from tvboptim.experimental.network_dynamics.solvers import (
    Autodiff,
    BoundedSolver,
    DelayAdjoint,
    GradientChoice,
    GradientMethod,
    Heun,
    RungeKutta4,
)

from .trajectory_vjp import trajectory_vjp

N_NODES = 5
DT = 0.1


class _CustomPreCoupling(DelayedSigmoidalJansenRit):
    """A user coupling with its own nonlinear ``pre``."""

    PRE_PARAMS = ("cmax", "cmin", "midpoint", "r")

    def pre(self, incoming_states, local_states, params):
        return jnp.tanh(super().pre(incoming_states, local_states, params) * 50.0)


def _graph(kind):
    rng = np.random.default_rng(0)
    weights = rng.random((N_NODES, N_NODES)) * (rng.random((N_NODES, N_NODES)) < 0.7)
    np.fill_diagonal(weights, 0.0)
    delays = np.where(weights > 0, rng.uniform(0.0, 1.0, weights.shape), 0.0)
    dense = DenseDelayGraph(jnp.asarray(weights), jnp.asarray(delays))
    if kind == "dense":
        return dense
    return SparseDelayGraph.from_dense(dense, threshold=0.0)


# ---------------------------------------------------------------------------
# Gradient equality with the autodiff backend
# ---------------------------------------------------------------------------


def _linear(graph, *, interpolation=None, noise=None):
    coupling = DelayedLinearCoupling(
        source="x", G=0.6, history_interpolation=interpolation
    )
    return Network(Linear(gamma=-0.3), {"delayed": coupling}, graph, noise=noise)


def _jr(graph, *, interpolation=None, mixed=False, cls=DelayedSigmoidalJansenRit):
    states = ["y1", "y2"]
    couplings = {
        "delayed": cls(source=states, G=0.4, history_interpolation=interpolation)
    }
    if mixed:
        couplings["instant"] = SigmoidalJansenRit(source=states, G=0.2)
    return Network(JansenRit(), couplings, graph)


def _kuramoto(graph, *, interpolation=None):
    coupling = DelayedKuramotoCoupling(
        source="theta", local="theta", G=0.5, history_interpolation=interpolation
    )
    return Network(Kuramoto(), {"delayed": coupling}, graph)


def _noisy(graph):
    return _linear(graph, noise=AdditiveNoise(sigma=0.05, key=jax.random.key(3)))


def _prepared(make_network, graph, t1, method, *, shifted=False):
    model, config = prepare(
        make_network(graph), Heun(gradient=method), t0=0.0, t1=t1, dt=DT
    )
    if shifted:
        for state in config.initial_state.coupling.values():
            noise = np.random.default_rng(11).normal(
                scale=0.1, size=state.history.shape
            )
            state.history = state.history + jnp.asarray(noise, state.history.dtype)
            state.write_idx = jnp.int32(min(3, state.history.shape[0] - 1))
    return model, config


# Choose one run for each interaction instead of crossing every model with
# every layout, duration and horizon. The longest delay is ten steps.
# Align most windows to avoid tracing a second shape for a short tail.
# Mixed delays and partial specialization retain non-divisor horizons.
@pytest.mark.parametrize(
    "factory,graph_kind,t1,horizon",
    [
        (_linear, "dense", 0.5, None),
        (_jr, "sparse", 3.0, 6),
        (_kuramoto, "dense", 3.0, 3),
        pytest.param(
            partial(_jr, cls=_CustomPreCoupling), "sparse", 0.5, None, id="custom-pre"
        ),
        pytest.param(partial(_jr, mixed=True), "dense", 3.0, 15, id="mixed"),
        (_noisy, "sparse", 3.0, 64),
    ],
)
def test_gradient_matches_autodiff(factory, graph_kind, t1, horizon):
    graph = _graph(graph_kind)
    f_ad, config = _prepared(factory, graph, t1, Autodiff(horizon))
    method = DelayAdjoint(horizon, on_unsupported="error")
    f_dl, config_dl = _prepared(factory, graph, t1, method)
    if factory is _noisy:
        # Separate preparations can replay the same realization.
        samples = jax.random.normal(jax.random.key(42), (30, 1, N_NODES))
        config._internal.noise_samples = config_dl._internal.noise_samples = samples
        np.testing.assert_array_equal(f_ad(config).ys, f_dl(config_dl).ys)
    assert f_dl.gradient == GradientChoice(method, method, accelerated=("delayed",))
    _assert_gradients_match(f_ad, config, f_dl, config_dl)


def _monitors():
    from tvboptim.observations import Identity
    from tvboptim.observations.tvb_monitors import (
        BalloonWindkesselBold,
        GammaHRFKernel,
        HRFBold,
        SubSampling,
        TemporalAverage,
    )

    return {
        "subsampling": SubSampling(period=0.5),
        "temporal_average": TemporalAverage(period=0.5),
        "balloon_bold": BalloonWindkesselBold(period=1.0, dt_bw=0.1, voi=0),
        "hrf_bold": HRFBold(
            period=1.0, downsample=Identity(), kernel=GammaHRFKernel(duration=1.0)
        ),
    }


@pytest.mark.parametrize(
    "monitor,graph_kind,horizon,block_size",
    [
        ("subsampling", "sparse", None, None),
        ("temporal_average", "dense", 30, None),
        ("balloon_bold", "dense", None, 20),  # shorter final block
        ("hrf_bold", "sparse", 20, 10),  # streamed noise across windows
    ],
)
def test_observed_gradient_matches_autodiff(monitor, graph_kind, horizon, block_size):
    """Check all live monitor and simulation parameters together."""

    def prepared(method):
        factory = _noisy if monitor == "hrf_bold" else _linear
        network = factory(_graph(graph_kind))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*without block_size")
            return prepare(
                network,
                Heun(gradient=method, block_size=block_size),
                t0=0.0,
                t1=3.0,
                dt=DT,
                observe=_monitors()[monitor],
            )

    f_ad, config = prepared(Autodiff(horizon=horizon))
    f_dl, config_dl = prepared(DelayAdjoint(horizon=horizon, on_unsupported="error"))
    assert f_dl.gradient.method == DelayAdjoint(horizon=horizon, on_unsupported="error")
    _assert_gradients_match(f_ad, config, f_dl, config_dl)


class _EdgeDifference(DelayedDifferenceCoupling):
    # Redeclaring pre disables the inherited factorization.
    pre = DelayedDifferenceCoupling.pre


@pytest.mark.parametrize(
    "kind,interpolation,strategy",
    [
        ("dense", None, "roll"),
        ("sparse", "linear", "roll"),
        ("dense", "linear", "preallocated"),
    ],
)
def test_delayed_difference_matches_edge_formula(kind, interpolation, strategy):
    def prepared(cls, method):
        def factory(graph):
            coupling = cls(
                source="x",
                local="x",
                buffer_strategy=strategy,
                history_interpolation=interpolation,
            )
            return Network(Linear(gamma=-0.3), {"delayed": coupling}, graph)

        return _prepared(factory, _graph(kind), 2.0, method)

    _assert_gradients_match(
        *prepared(_EdgeDifference, Autodiff()),
        *prepared(DelayedDifferenceCoupling, DelayAdjoint(on_unsupported="error")),
    )


@pytest.mark.parametrize(
    "strategy,interpolation",
    [
        ("circular", "linear"),
        ("roll", "linear"),
        ("preallocated", "linear"),
        ("preallocated", None),
    ],
)
def test_block_history_crosses_boundaries(strategy, interpolation):
    """A loss in the second block reads signals older than the first block."""

    def gradient(method):
        # Nearest preallocated reads keep raw history across block boundaries.
        net = (
            _jr(_graph("sparse"))
            if interpolation is None
            else _linear(_graph("dense"), interpolation=interpolation)
        )
        net.coupling["delayed"].buffer_strategy = strategy
        model, config = prepare(net, Heun(gradient=method, block_size=5), t1=1.0, dt=DT)
        initial = config.initial_state.coupling.delayed
        if strategy == "circular":
            initial.write_idx = jnp.int32(3)

        def loss(history):
            c = config.copy()
            c.initial_state.coupling.delayed.history = history
            return model(c).ys[5:].sum()

        history = jax.random.normal(jax.random.key(2), initial.history.shape)
        return jax.jit(jax.grad(loss))(history)

    expected = gradient(Autodiff())
    assert jnp.linalg.norm(expected) > 0
    np.testing.assert_allclose(
        gradient(DelayAdjoint(on_unsupported="error")), expected, rtol=1e-10, atol=1e-14
    )


def test_single_block_matches_unblocked_gradient():
    network = _jr(_graph("dense"))
    method = DelayAdjoint(on_unsupported="error")
    _assert_gradients_match(
        *_prepare_with(network, Autodiff()),
        *_prepare_with(network, method, block_size=5),
    )


def test_truncated_fallback_keeps_the_horizon():
    network = _linear_network(_EdgeDifference(source="x", local="x"))
    with pytest.warns(UserWarning, match="falls back to Autodiff"):
        f, _ = _prepare_with(network, DelayAdjoint(horizon=4))
    assert f.gradient.method == Autodiff(horizon=4)


def _assert_gradients_match(f_ad, config, f_dl, config_dl, equal_nan=False):
    """Compare trajectories and arbitrary VJPs for every floating config leaf."""
    ys, grads_ad = trajectory_vjp(f_ad, config)
    actual, grads_dl = trajectory_vjp(f_dl, config_dl)
    # Different VJP residuals can change fusion and last-bit rounding.
    np.testing.assert_allclose(actual, ys, rtol=1e-12, atol=1e-14)
    assert grads_ad.keys() == grads_dl.keys()
    for required in (
        "['coupling']['delayed']",
        "['graph']",
        "['initial_state']['dynamics']",
        "['initial_state']['coupling']['delayed']['history']",
    ):
        assert any(p.startswith(required) for p in grads_ad), required
    for path, expected in grads_ad.items():
        expected = np.asarray(expected)
        actual = np.asarray(grads_dl[path])
        if equal_nan:
            nan = np.isnan(expected)
            np.testing.assert_array_equal(np.isnan(actual), nan, path)
            expected, actual = np.where(nan, 0.0, expected), np.where(nan, 0.0, actual)
        scale = max(np.abs(expected).max(), 1e-12)
        err = np.abs(actual - expected).max() / scale
        assert err < 1e-10, f"{path}: relative error {err:.2e}"
    return grads_dl


def test_gradient_matches_autodiff_with_shifted_cursor():
    """A circular history whose write cursor starts mid-buffer, filled with
    distinct rows, so a misplaced history gradient shows."""
    graph = _graph("sparse")
    _assert_gradients_match(
        *_prepared(_jr, graph, 3.0, Autodiff(), shifted=True),
        *_prepared(_jr, graph, 3.0, DelayAdjoint(on_unsupported="error"), shifted=True),
    )


@pytest.mark.parametrize(
    "make_network,graph_kind,solver_cls",
    [(_kuramoto, "sparse", RungeKutta4), (partial(_jr, mixed=True), "dense", Heun)],
)
def test_recompute_per_stage_matches_autodiff(make_network, graph_kind, solver_cls):
    """The delayed read is done once per step; ``post`` (and ``pre_target``)
    see each stage's state. The injected read may round differently from the
    per-stage one, so the trajectory is compared to rounding."""
    prepared = [
        prepare(
            make_network(_graph(graph_kind)),
            solver_cls(gradient=method, recompute_coupling_per_stage=True),
            t0=0.0,
            t1=3.0,
            dt=DT,
        )
        for method in (Autodiff(), DelayAdjoint(on_unsupported="error"))
    ]
    (f_ad, config), (f_dl, config_dl) = prepared
    assert f_dl.gradient.method == DelayAdjoint(on_unsupported="error")
    _assert_gradients_match(f_ad, config, f_dl, config_dl)


@pytest.mark.parametrize("t1", [0.0, DT / 2], ids=["empty", "below_one_step"])
def test_empty_rollout_matches_autodiff(t1):
    f_ad, config = _prepared(_linear, _graph("dense"), t1, Autodiff())
    f_dl, config_dl = _prepared(
        _linear, _graph("dense"), t1, DelayAdjoint(on_unsupported="error")
    )
    np.testing.assert_array_equal(
        np.asarray(f_dl(config_dl).ys), np.asarray(f_ad(config).ys)
    )


# ---------------------------------------------------------------------------
# Gradient method selection and reporting
# ---------------------------------------------------------------------------


def _linear_network(coupling):
    return Network(Linear(gamma=-0.3), {"delayed": coupling}, _graph("dense"))


def test_preallocated_cursor_must_match_prepared_history():
    network = _linear_network(
        DelayedLinearCoupling(source="x", buffer_strategy="preallocated")
    )
    model, config = _prepare_with(network, DelayAdjoint())
    config.initial_state.coupling.delayed.write_idx -= 1
    with pytest.raises(RuntimeError, match="preallocated write_idx"):
        model(config)


def _heterogeneous(coupling):
    return HeterogeneousNetwork(
        graph=_graph("dense"),
        groups={"all": NodeGroup(Linear(gamma=-0.3), list(range(N_NODES)))},
        routes={
            "delayed": SignalRoute(
                source={"all": "x"}, coupling=coupling, target={"all": "delayed"}
            )
        },
    )


class _OverridingComputeCoupling(DelayedLinearCoupling):
    def compute(self, t, state, coupling_data, coupling_state, params, graph):
        base = super().compute(t, state, coupling_data, coupling_state, params, graph)
        return base + 1.0


class _CustomReduction(DelayedLinearCoupling):
    def _reduce_history(self, *args, **kwargs):
        return 2 * super()._reduce_history(*args, **kwargs)


# (id, network factory, solver kwargs, reason fragment)
UNSUPPORTED = [
    (
        "custom_reduction",
        lambda: _linear_network(_CustomReduction(source="x")),
        {},
        "overrides standard history handling",
    ),
    (
        "overridden_compute",
        lambda: _linear_network(_OverridingComputeCoupling(source="x")),
        {},
        "overrides compute()",
    ),
    (
        "target_dependent_pre",
        lambda: _linear_network(_EdgeDifference(source="x", local="x")),
        {},
        "coupling 'delayed'",
    ),
    (
        "heterogeneous",
        lambda: _heterogeneous(DelayedLinearCoupling()),
        {},
        "HeterogeneousNetwork",
    ),
]


def _prepare_with(network, method, **solver_kwargs):
    solver = Heun(gradient=method, **solver_kwargs)
    return prepare(network, solver, t0=0.0, t1=0.5, dt=DT)


@pytest.mark.parametrize("case", UNSUPPORTED, ids=[c[0] for c in UNSUPPORTED])
def test_unsupported_falls_back_with_reason(case):
    _, make_network, solver_kwargs, reason = case
    with pytest.warns(UserWarning, match="falls back to Autodiff"):
        f, _ = _prepare_with(make_network(), DelayAdjoint(), **solver_kwargs)
    assert f.gradient.method == Autodiff()
    assert f.gradient.requested == DelayAdjoint()
    assert reason in f.gradient.reason


@pytest.mark.parametrize("case", UNSUPPORTED, ids=[c[0] for c in UNSUPPORTED])
def test_unsupported_raises_on_request(case):
    _, make_network, solver_kwargs, reason = case
    with pytest.raises(ValueError, match=f"DelayAdjoint cannot run: .*{reason}"):
        _prepare_with(
            make_network(), DelayAdjoint(on_unsupported="error"), **solver_kwargs
        )


# (id, prepare thunk taking the gradient method)
NOTHING_TO_DO = [
    (
        "instantaneous_only",
        lambda m: _prepare_with(
            Network(
                Linear(gamma=-0.3),
                {"instant": LinearCoupling(source="x", G=0.5)},
                _graph("dense"),
            ),
            m,
        ),
    ),
    (
        "instantaneous_only_block_size",
        lambda m: _prepare_with(
            Network(
                Linear(gamma=-0.3),
                {"instant": LinearCoupling(source="x", G=0.5)},
                _graph("dense"),
            ),
            m,
            block_size=4,
        ),
    ),
    (
        "heterogeneous_instantaneous",
        lambda m: _prepare_with(_heterogeneous(LinearCoupling(G=0.5)), m),
    ),
    (
        "bare_dynamics",
        lambda m: prepare(Linear(gamma=-0.3), Heun(gradient=m), t0=0.0, t1=0.5, dt=DT),
    ),
]


@pytest.mark.parametrize("case", NOTHING_TO_DO, ids=[c[0] for c in NOTHING_TO_DO])
@pytest.mark.parametrize("on_unsupported", ["warn", "error"])
def test_nothing_to_do_uses_autodiff_silently(case, on_unsupported):
    requested = DelayAdjoint(on_unsupported=on_unsupported)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        f, _ = case[1](requested)
    assert f.gradient.method == Autodiff()
    assert f.gradient.requested == requested
    assert f.gradient.reason is not None


@pytest.mark.parametrize("case", NOTHING_TO_DO, ids=[c[0] for c in NOTHING_TO_DO])
def test_default_is_autodiff_without_warning(case):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        f, _ = case[1](None)
    assert f.gradient == GradientChoice(Autodiff(), Autodiff())


def test_grad_horizon_is_shorthand_for_autodiff_horizon():
    assert Heun(grad_horizon=8).gradient == Autodiff(horizon=8)
    solver = Heun(gradient=DelayAdjoint())
    with pytest.raises(AttributeError, match="Rebuild"):
        solver.gradient = Autodiff()
    assert Heun(gradient=Autodiff(horizon=8)).grad_horizon == 8
    assert Heun(gradient=DelayAdjoint(horizon=8)).grad_horizon == 8
    assert Heun(gradient=DelayAdjoint()).grad_horizon is None
    bounded = BoundedSolver(Heun(gradient=DelayAdjoint()), low=0.0)
    assert bounded.gradient == DelayAdjoint()


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"gradient": DelayAdjoint(), "grad_horizon": 8}, ValueError),
        ({"gradient": Autodiff(), "grad_horizon": 8}, ValueError),
        ({"gradient": "delay_adjoint"}, TypeError),
        ({"gradient": GradientMethod()}, TypeError),
    ],
    ids=["horizon_with_delay_adjoint", "horizon_twice", "string", "base_class"],
)
def test_invalid_gradient_options_raise(kwargs, error):
    with pytest.raises(error):
        Heun(**kwargs)


def test_invalid_on_unsupported_raises():
    with pytest.raises(ValueError, match="on_unsupported"):
        DelayAdjoint(on_unsupported="ignore")


@pytest.mark.parametrize("method", [Autodiff, DelayAdjoint])
@pytest.mark.parametrize("horizon", [0, -3, 2.5, True])
def test_invalid_horizon_raises(horizon, method):
    with pytest.raises(ValueError, match="horizon"):
        method(horizon=horizon)


def _gain_loss(f, config):
    def loss(gain):
        c = config.copy()
        c.coupling.delayed.G = gain
        return jnp.mean(jnp.sin(f(c).ys) ** 2)

    return loss


def test_float32_gain_gradient():
    def gradient(method):
        model, config = _prepared(_jr, _graph("dense"), 3.0, method)
        return jax.grad(_gain_loss(model, config))(jnp.float32(0.4))

    with jax.enable_x64(False):
        reference = gradient(Autodiff())
        actual = gradient(DelayAdjoint(on_unsupported="error"))
    assert actual.dtype == jnp.float32
    assert jnp.isfinite(actual) and reference != 0
    np.testing.assert_allclose(actual, reference, rtol=1e-4)


TRANSFORMS = {
    "pmap_grad": lambda loss, gains: jax.pmap(jax.value_and_grad(loss))(
        gains[: jax.local_device_count()]
    ),
    "vmap_grad": lambda loss, gains: jax.vmap(jax.grad(loss))(gains),
    "grad_sum_vmap": lambda loss, gains: jax.grad(lambda g: jnp.sum(jax.vmap(loss)(g)))(
        gains
    ),
    "jacrev": lambda loss, gains: jax.jacrev(jax.vmap(loss))(gains),
}


@pytest.mark.parametrize(
    "transform,horizon",
    [("pmap_grad", None), ("vmap_grad", None), ("grad_sum_vmap", 4), ("jacrev", None)],
)
def test_supported_transformations_match_autodiff(transform, horizon):
    graph = _graph("dense")
    f_ad, config = _prepared(_linear, graph, 3.0, Autodiff(horizon))
    f_dl, config_dl = _prepared(
        _linear, graph, 3.0, DelayAdjoint(horizon, on_unsupported="error")
    )
    gains = jnp.array([0.4, 0.6, 0.9])
    expected = TRANSFORMS[transform](_gain_loss(f_ad, config), gains)
    actual = TRANSFORMS[transform](_gain_loss(f_dl, config_dl), gains)
    np.testing.assert_allclose(
        np.asarray(actual), np.asarray(expected), rtol=1e-10, atol=1e-14
    )


def test_forward_mode_on_simulation_is_rejected():
    f_dl, config_dl = _prepared(
        _linear, _graph("dense"), 1.0, DelayAdjoint(on_unsupported="error")
    )
    loss = _gain_loss(f_dl, config_dl)
    with pytest.raises(TypeError, match="forward-mode"):
        jax.jvp(loss, (jnp.asarray(0.5),), (jnp.asarray(1.0),))


# ---------------------------------------------------------------------------
# Fast path (pre once per source) against the generic per-edge path
# ---------------------------------------------------------------------------


def test_per_target_parameter_matches_autodiff():
    """A per-target ``(N, 1)`` midpoint broadcasts over the target axis of the
    edge grid; the backend must use the generic path for it."""
    f_ad, config = _prepared(_jr, _graph("dense"), 3.0, Autodiff())
    f_dl, config_dl = _prepared(
        _jr, _graph("dense"), 3.0, DelayAdjoint(on_unsupported="error")
    )
    midpoint = jnp.linspace(5.0, 7.0, N_NODES)[:, None]
    config.coupling.delayed.midpoint = midpoint
    config_dl.coupling.delayed.midpoint = midpoint
    _assert_gradients_match(f_ad, config, f_dl, config_dl)


class _ScaledProduct(DelayedCoupling):
    """Separable target-dependent ``pre(s, x) = a s x``."""

    N_OUTPUT_STATES = PER_SOURCE
    DEFAULT_PARAMS = Bunch(G=0.5, a=1.3)
    PRE_USES_LOCAL = True
    PRE_PARAMS = ("a",)

    def pre(self, delayed_states, local_states, params):
        return params.a * delayed_states * local_states

    def pre_source(self, delayed_states, params):
        return params.a * delayed_states

    def pre_target(self, summed_sources, local_states, params):
        return summed_sources * local_states

    def post(self, summed_inputs, local_states, params):
        return params.G * summed_inputs


def test_call_parameters_outside_the_split_follow_the_policy():
    """Eligible at prepare time with a scalar ``a``; a call with a per-target
    ``a`` cannot use the split, so it falls back (or raises) like any other
    unsupported feature instead of failing inside the backward."""
    network = _linear_network(_ScaledProduct(source="x", local="x"))
    f_ad, config = prepare(network, Heun(), t0=0.0, t1=1.0, dt=DT)
    f_dl, config_dl = prepare(
        network, Heun(gradient=DelayAdjoint()), t0=0.0, t1=1.0, dt=DT
    )
    assert f_dl.gradient.method == DelayAdjoint()
    per_target = jnp.linspace(0.5, 1.5, N_NODES)[:, None]
    config.coupling.delayed.a = per_target
    config_dl.coupling.delayed.a = per_target
    with pytest.warns(UserWarning, match="with this call's parameters"):
        _assert_gradients_match(f_ad, config, f_dl, config_dl)

    f_err, config_err = prepare(
        network,
        Heun(gradient=DelayAdjoint(on_unsupported="error")),
        t0=0.0,
        t1=1.0,
        dt=DT,
    )
    config_err.coupling.delayed.a = per_target
    with pytest.raises(ValueError, match="DelayAdjoint cannot run"):
        f_err(config_err)


class _SqrtPre(DelayedLinearCoupling):
    """Custom ``pre`` with an infinite derivative at 0."""

    def pre(self, delayed_states, local_states, params):
        return jnp.sqrt(delayed_states)


class _SqrtEdge(DelayedLinearCoupling):
    """``sqrt(slope_e * s)``: per-edge parameter, infinite derivative at 0."""

    DEFAULT_PARAMS = Bunch(G=0.5, b=0.0, slope=1.0)
    EDGE_PARAMS = ("slope",)

    def pre(self, delayed_states, local_states, params):
        return jnp.sqrt(params.slope * delayed_states)


UNREAD_CASES = {
    "stored": lambda: _SqrtPre(source="x", G=0.5),
    "edge_params": lambda: _SqrtEdge(
        source="x", slope=jnp.full((N_NODES, N_NODES), 1.3)
    ),
    "interpolated": lambda: _SqrtPre(source="x", G=0.5, history_interpolation="linear"),
}


@pytest.mark.parametrize("graph_kind,horizon", [("dense", None), ("sparse", 1)])
@pytest.mark.parametrize("case", list(UNREAD_CASES))
def test_unread_history_value_keeps_gradient_finite(case, graph_kind, horizon):
    """The backward evaluates ``pre`` on every history row; a zero in a row
    no step reads, where ``sqrt'`` is infinite, must give Autodiff's finite
    gradient, not NaN."""
    network = _linear_network(UNREAD_CASES[case]())
    network = Network(network.dynamics, network.coupling, _graph(graph_kind))
    prepared = []
    for method in (Autodiff(horizon=horizon), DelayAdjoint(horizon=horizon)):
        f, config = prepare(network, Heun(gradient=method), t0=0.0, t1=DT, dt=DT)
        history = config.initial_state.coupling.delayed.history
        # Two oldest rows of node 0 (an interpolated read blends a pair): one
        # step reads only rows near the newest.
        history = jnp.full_like(history, 2.0).at[:2, 0, 0].set(0.0)
        config.initial_state.coupling.delayed.history = history
        config.initial_state.dynamics = jnp.full_like(
            config.initial_state.dynamics, 2.0
        )
        prepared.append((f, config))
    assert prepared[1][0].gradient.method == DelayAdjoint(horizon=horizon)
    (f_ad, config), (f_dl, config_dl) = prepared
    _assert_gradients_match(f_ad, config, f_dl, config_dl)


@pytest.mark.parametrize("case", list(UNREAD_CASES))
def test_unread_written_rows_keep_gradient_finite(case):
    """Node 0 has no incoming edges and starts at 0, so every row it writes is
    0; its one edge has a delay longer than the run, so none is read."""
    weights = jnp.zeros((N_NODES, N_NODES)).at[1, 0].set(0.8).at[3, 2].set(0.5)
    delays = jnp.zeros((N_NODES, N_NODES)).at[1, 0].set(0.8).at[3, 2].set(0.2)
    graph = SparseDelayGraph.from_dense(DenseDelayGraph(weights, delays), 0.0)
    coupling = UNREAD_CASES[case]()
    if case == "edge_params":
        coupling.params.slope = graph.gather_edges(jnp.full((N_NODES, N_NODES), 1.3))
    network = Network(Linear(gamma=-0.3), {"delayed": coupling}, graph)
    prepared = []
    for method in (Autodiff(), DelayAdjoint(on_unsupported="error")):
        f, config = prepare(network, Heun(gradient=method), t0=0.0, t1=0.5, dt=DT)
        state = config.initial_state
        state.coupling.delayed.history = jnp.full_like(
            state.coupling.delayed.history, 1.5
        )
        state.dynamics = jnp.full_like(state.dynamics, 1.0).at[0, 0].set(0.0)
        prepared.append((f, config))
    (f_ad, config), (f_dl, config_dl) = prepared
    _assert_gradients_match(f_ad, config, f_dl, config_dl)


class _EdgeSlope(DelayedCoupling):
    """Nonlinear per-connection transfer: ``tanh(slope_e * s)``."""

    N_OUTPUT_STATES = 1
    DEFAULT_PARAMS = Bunch(slope=1.0, G=0.5)
    EDGE_PARAMS = ("slope",)

    def pre(self, incoming_states, local_states, params):
        return jnp.tanh(params.slope * incoming_states)

    def post(self, summed_inputs, local_states, params):
        return params.G * summed_inputs


def _edge_slope_network(graph_kind, layout):
    graph = _graph(graph_kind)
    rng = np.random.default_rng(5)
    slope = jnp.asarray(rng.uniform(0.5, 2.0, (N_NODES, N_NODES)))
    if layout == "edges":
        slope = graph.gather_edges(slope)
    return Network(
        Linear(gamma=-0.3), {"delayed": _EdgeSlope(source="x", slope=slope)}, graph
    )


@pytest.mark.parametrize(
    "graph_kind,layout,horizon",
    [("dense", "graph", 6), ("sparse", "edges", None), ("sparse", "graph", 6)],
)
def test_edge_parameters_match_autodiff(graph_kind, layout, horizon):
    network = _edge_slope_network(graph_kind, layout)
    f_ad, config = prepare(
        network, Heun(gradient=Autodiff(horizon=horizon)), t0=0.0, t1=3.0, dt=DT
    )
    method = DelayAdjoint(horizon=horizon, on_unsupported="error")
    f_dl, config_dl = prepare(network, Heun(gradient=method), t0=0.0, t1=3.0, dt=DT)
    assert f_dl.gradient.method == method
    _assert_gradients_match(f_ad, config, f_dl, config_dl)


# ---------------------------------------------------------------------------
# Interpolated reads (history_interpolation="linear") and delay gradients
# ---------------------------------------------------------------------------


def _interp_graph(kind, delays_mode):
    """Test graph with ``random`` delays (fractional, 0-10 steps), ``sub_step``
    delays (below one step: clipped at zero after the stage shift) or
    ``integer`` delays (whole steps)."""
    graph = _graph("dense")
    rng = np.random.default_rng(1)
    weights = graph.weights
    if delays_mode == "random":
        delays = graph.delays
    elif delays_mode == "sub_step":
        delays = jnp.where(weights > 0, rng.uniform(0.0, 0.9 * DT, weights.shape), 0.0)
    else:
        delays = jnp.where(
            weights > 0, DT * rng.integers(1, 8, weights.shape).astype(float), 0.0
        )
    dense = DenseDelayGraph(weights, jnp.asarray(delays))
    return (
        dense if kind == "dense" else SparseDelayGraph.from_dense(dense, threshold=0.0)
    )


def _mixed_delays(graph):
    return Network(
        Linear(gamma=-0.3),
        {
            "delayed": DelayedLinearCoupling(
                source="x", G=0.6, history_interpolation="linear"
            ),
            "instant": DelayedLinearCoupling(source="x", G=0.3),
        },
        graph,
    )


def _interpolated_edge(graph):
    slope = jnp.asarray(np.random.default_rng(5).uniform(0.5, 2.0, (N_NODES, N_NODES)))
    coupling = _EdgeSlope(source="x", slope=slope, history_interpolation="linear")
    return Network(Linear(gamma=-0.3), {"delayed": coupling}, graph)


@pytest.mark.parametrize(
    "net,delays,t1,horizon,shifted,graph_kind",
    [
        (
            partial(_linear, interpolation="linear"),
            "sub_step",
            3.0,
            None,
            True,
            "dense",
        ),
        (partial(_linear, interpolation="linear"), "integer", 3.0, 3, False, "sparse"),
        (partial(_jr, interpolation="linear"), "random", 0.5, None, False, "sparse"),
        (partial(_kuramoto, interpolation="linear"), "random", 3.0, 6, True, "dense"),
        (_interpolated_edge, "random", 3.0, None, True, "sparse"),
        (_mixed_delays, "random", 3.0, 7, False, "sparse"),
    ],
)
def test_interpolated_gradient_matches_autodiff(
    net, delays, t1, horizon, shifted, graph_kind
):
    """Includes the gradient with respect to the delays (``['graph']``)."""
    graph = _interp_graph(graph_kind, delays)
    f_ad, config = _prepared(net, graph, t1, Autodiff(horizon), shifted=shifted)
    method = DelayAdjoint(horizon=horizon, on_unsupported="error")
    f_dl, config_dl = _prepared(net, graph, t1, method, shifted=shifted)
    assert f_dl.gradient.method == method
    _assert_gradients_match(f_ad, config, f_dl, config_dl)


def test_interpolated_delay_gradient_is_nonzero():
    """The delays get a real gradient (not only a matching zero)."""
    graph = _interp_graph("dense", "random")
    f, config = prepare(
        _linear(graph, interpolation="linear"),
        Heun(gradient=DelayAdjoint()),
        t0=0.0,
        t1=3.0,
        dt=DT,
    )

    def loss(graph):
        c = config.copy()
        c.graph = graph
        return jnp.sum(jnp.sin(f(c).ys))

    grad = jax.grad(loss)(config.graph)
    assert float(jnp.abs(grad.delays).max()) > 0.0


# ---------------------------------------------------------------------------
# Second order under a horizon: reads from an earlier window see a detached
# history row, so mixed derivatives through the row must vanish there.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "make_network,horizon", [(_linear, None), (_jr, 5), (_interpolated_edge, 5)]
)
def test_joint_hessian_matches_autodiff(make_network, horizon):
    """Weights, gain and initial history together (mixed second derivatives)."""
    graph = _graph("dense")
    hessians = []
    for method in (Autodiff(horizon=horizon), DelayAdjoint(horizon=horizon)):
        f, config = _prepared(make_network, graph, 1.0, method, shifted=True)

        def loss(p, f=f, config=config):
            c = config.copy()
            c.graph = type(c.graph)(c.graph.weights * p[0], c.graph.delays)
            c.coupling.delayed.G = p[1]
            state = c.initial_state.coupling.delayed
            state.history = state.history * p[2]
            return jnp.sum(jnp.sin(f(c).ys) ** 2)

        G = config.coupling.delayed.G
        p0 = jnp.array([1.1, float(jnp.mean(jnp.asarray(G))), 1.3])
        hessians.append(np.asarray(jax.hessian(loss)(p0)))
    np.testing.assert_allclose(hessians[1], hessians[0], rtol=1e-9, atol=1e-12)


# ---------------------------------------------------------------------------
# Singular derivatives across a gradient window
# ---------------------------------------------------------------------------


def _two_node_graph(kind):
    """Edge 0 -> 1 with a delay of two steps."""
    weights = jnp.array([[0.0, 0.0], [0.8, 0.0]])
    dense = DenseDelayGraph(weights, jnp.where(weights > 0, 2 * DT, 0.0))
    return dense if kind == "dense" else SparseDelayGraph.from_dense(dense, 0.0)


SINGULAR_CASES = {
    "source_wise": lambda: _SqrtPre(source="x", G=0.5),
    "edge_params": lambda: _SqrtEdge(source="x", slope=jnp.full((2, 2), 1.3)),
    "interpolated": lambda: _SqrtPre(source="x", G=0.5, history_interpolation="linear"),
}


# Dense reads evaluate pre on every pair, including the zero-weight self pair
# with delay 0, which a horizon of 2 keeps in its window.
@pytest.mark.parametrize(
    "case,graph_kind,horizon",
    [
        ("source_wise", "dense", 1),
        ("source_wise", "sparse", 2),
        ("edge_params", "sparse", 1),
        ("interpolated", "sparse", 2),
    ],
)
def test_truncated_singular_pre_matches_autodiff(case, graph_kind, horizon):
    """Node 0 stays at 0, where ``sqrt'`` is infinite, and is read two steps
    later, in a later window: the row is detached before ``pre``, so the state
    gradient stays finite. Parameters read at the zero (edge slope, delay
    fraction) keep Autodiff's NaN."""
    graph = _two_node_graph(graph_kind)
    prepared = []
    for method in (Autodiff(horizon=horizon), DelayAdjoint(horizon=horizon)):
        coupling = SINGULAR_CASES[case]()
        if case == "edge_params" and graph_kind == "sparse":
            coupling.params.slope = graph.gather_edges(coupling.params.slope)
        network = Network(Linear(gamma=-0.3), {"delayed": coupling}, graph)
        f, config = prepare(network, Heun(gradient=method), t0=0.0, t1=0.6, dt=DT)
        state = config.initial_state
        history = jnp.ones(state.coupling.delayed.history.shape)
        state.coupling.delayed.history = history.at[..., 0].set(0.0)
        state.dynamics = jnp.ones(state.dynamics.shape).at[..., 0].set(0.0)
        prepared.append((f, config))
    assert prepared[1][0].gradient.method == DelayAdjoint(horizon=horizon)
    (f_ad, config), (f_dl, config_dl) = prepared
    grads = _assert_gradients_match(f_ad, config, f_dl, config_dl, equal_nan=True)
    assert np.isfinite(grads["['dynamics']['gamma']"]).all()


class _Gated(DelayedLinearCoupling):
    """Elementwise transfer chosen by the sign of a scalar parameter."""

    PRE_PARAMS = ("G",)

    def pre(self, delayed_states, local_states, params):
        return jax.lax.cond(params.G > 0, jnp.tanh, jnp.sin, delayed_states)


class _GatedEdge(_EdgeSlope):
    """Per-edge slope, transfer chosen by the sign of scalar ``G``."""

    def pre(self, incoming_states, local_states, params):
        x = params.slope * incoming_states
        return jax.lax.cond(params.G > 0, jnp.tanh, jnp.sin, x)


GATED_CASES = {
    "source_wise": lambda g: _Gated(source="x", G=0.5),
    "interpolated": lambda g: _Gated(source="x", G=0.5, history_interpolation="linear"),
    "edge_params": lambda g: _GatedEdge(
        source="x",
        slope=(
            g.gather_edges(jnp.full((N_NODES, N_NODES), 1.3))
            if isinstance(g, SparseDelayGraph)
            else jnp.full((N_NODES, N_NODES), 1.3)
        ),
    ),
}


@pytest.mark.parametrize(
    "case,graph_kind,horizon",
    [
        ("source_wise", "dense", 3),
        ("interpolated", "sparse", None),
        ("edge_params", "sparse", 3),
    ],
)
def test_scalar_parameter_control_flow_matches_autodiff(case, graph_kind, horizon):
    """Scalar parameters stay scalar in ``pre`` on the backward paths too."""
    graph = _graph(graph_kind)
    prepared = []
    for method in (
        Autodiff(horizon=horizon),
        DelayAdjoint(horizon=horizon, on_unsupported="error"),
    ):
        network = Network(
            Linear(gamma=-0.3), {"delayed": GATED_CASES[case](graph)}, graph
        )
        prepared.append(prepare(network, Heun(gradient=method), t0=0.0, t1=3.0, dt=DT))
    (f_ad, config), (f_dl, config_dl) = prepared
    _assert_gradients_match(f_ad, config, f_dl, config_dl)


class _SharedCoeffs(DelayedLinearCoupling):
    """``pre`` with a vector of shared coefficients, not one per source."""

    DEFAULT_PARAMS = Bunch(DelayedLinearCoupling.DEFAULT_PARAMS, coeffs=0.0)

    def pre(self, delayed_states, local_states, params):
        return params.coeffs[0] * delayed_states + params.coeffs[1]


class _SharedCoeffsRaw(_SharedCoeffs):
    """Reference: overriding a history method keeps the raw history (no
    stored messages, no DelayAdjoint)."""

    def update_state(self, *args, **kwargs):
        return super().update_state(*args, **kwargs)


@pytest.mark.parametrize(
    "graph_kind,interpolation,n_coeffs",
    [
        ("dense", None, N_NODES),
        ("sparse", None, 2),
        ("dense", "linear", 2),
        ("sparse", "linear", N_NODES),
    ],
)
def test_shared_parameter_vector_matches_raw_history(
    graph_kind, interpolation, n_coeffs
):
    """A parameter's shape does not say it is per source: a length-N vector
    of shared coefficients gets the gradient of every read."""
    graph = _graph(graph_kind)
    coeffs = jnp.linspace(0.6, 1.1, n_coeffs)

    def prepared(cls, method):
        coupling = cls(
            source="x", G=0.5, coeffs=coeffs, history_interpolation=interpolation
        )
        network = Network(Linear(gamma=-0.3), {"delayed": coupling}, graph)
        return prepare(network, Heun(gradient=method), t0=0.0, t1=3.0, dt=DT)

    assert not _SharedCoeffsRaw(source="x")._uses_standard_history()
    f_raw, config_raw = prepared(_SharedCoeffsRaw, Autodiff())
    f, config = prepared(_SharedCoeffs, DelayAdjoint(on_unsupported="error"))
    _assert_gradients_match(f_raw, config_raw, f, config)


class _Memory(AbstractCoupling):
    DEFAULT_PARAMS = Bunch(G=0.25)

    def prepare(self, network, dt, t0, t1):
        return Bunch(), Bunch(previous=network.initial_state)

    def compute(self, t, state, coupling_data, coupling_state, params, graph):
        return params.G * coupling_state.previous

    def update_state(self, coupling_data, coupling_state, new_state):
        return Bunch(previous=0.5 * (coupling_state.previous + new_state))


def _mixed_network(custom):
    return Network(
        Linear(gamma=-0.3),
        {
            "delayed": DelayedLinearCoupling(source="x", G=0.6),
            "instant": custom,
        },
        _graph("dense"),
    )


@pytest.mark.parametrize("regional,horizon", [(False, None), (True, 3)])
def test_partial_specialization(regional, horizon, monkeypatch):
    from tvboptim.experimental.network_dynamics import delay_adjoint

    if regional:
        custom = SubspaceCoupling(
            DelayedLinearCoupling(source="x", G=0.2),
            jnp.arange(N_NODES) % 2,
            _two_node_graph("dense"),
            use_sparse=False,
        )
    else:
        custom = _Memory(source="x")
    network = _mixed_network(custom)
    method = DelayAdjoint(horizon, on_unsupported="error")
    f, config = _prepare_with(network, method)
    ref, reference = _prepare_with(network, Autodiff(horizon))
    assert f.gradient.accelerated == ("delayed",)
    calls = []
    scan = delay_adjoint.delay_adjoint_scan

    def record(op, state, inputs, steps, reads, **kwargs):
        calls.append(tuple(read.name for read in reads))
        return scan(op, state, inputs, steps, reads, **kwargs)

    monkeypatch.setattr(delay_adjoint, "delay_adjoint_scan", record)
    _assert_gradients_match(ref, reference, f, config)
    # Full windows and their shorter tail may trace separately.
    assert set(calls) == {("delayed",)}


def test_two_objectives_share_one_pullback():
    network = _mixed_network(_Memory(source="x"))

    def objectives(method):
        f, config = _prepare_with(network, method)

        def run(gain):
            c = config.copy()
            c.coupling.instant.G = c.coupling.delayed.G = gain
            y = f(c).ys
            return jnp.stack([y[-1].sum(), jnp.mean(y**2)])

        return run

    ref = objectives(Autodiff(3))
    model = objectives(DelayAdjoint(3, on_unsupported="error"))
    gain = jnp.array(0.35)
    _, pullback = jax.vjp(jax.jit(model), gain)
    (rows,) = jax.vmap(pullback)(jnp.eye(2))
    expected = [jax.grad(lambda g: ref(g)[i])(gain) for i in range(2)]
    np.testing.assert_allclose(rows, expected, rtol=1e-11, atol=1e-14)


def test_noisy_model_keeps_prepared_settings():
    network = _noisy(_graph("dense"))
    solver = Heun(grad_horizon=3)
    model, config = prepare(network, solver, t0=0.0, t1=1.0, dt=DT)
    original = model(config).ys
    with pytest.raises(AttributeError, match="Rebuild"):
        solver.block_size = 2
    with pytest.raises(AttributeError, match="Rebuild"):
        solver.grad_horizon = 2
    rebuilt, _ = prepare(
        network, Heun(grad_horizon=2, block_size=2), t0=0.0, t1=1.0, dt=DT
    )
    assert rebuilt.gradient.method == Autodiff(2)
    assert model.gradient.method == Autodiff(3)
    np.testing.assert_array_equal(model(config).ys, original)


def test_jit_reuses_scalar_vector_scalar():
    factory = _jr
    model, config = _prepared(
        factory, _graph("dense"), 0.5, DelayAdjoint(on_unsupported="error")
    )

    def loss(midpoint):
        c = config.copy()
        c.coupling.delayed.midpoint = midpoint
        return model(c).ys.sum()

    run = jax.jit(jax.value_and_grad(loss))
    for value in (jnp.array(6.0), jnp.linspace(5.0, 7.0, N_NODES), jnp.array(5.5)):
        network = factory(_graph("dense"))
        network.coupling["delayed"].params.midpoint = value
        fresh, initial = _prepare_with(network, Autodiff())

        def expected(x):
            c = initial.copy()
            c.coupling.delayed.midpoint = x
            return fresh(c).ys.sum()

        for a, b in zip(run(value), jax.value_and_grad(expected)(value)):
            np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-14)


def test_custom_state_alone_requires_fallback():
    network = _linear_network(_Memory(source="x"))
    with pytest.warns(UserWarning, match="custom state"):
        model, _ = _prepare_with(network, DelayAdjoint(horizon=3))
    assert model.gradient.method == Autodiff(3)
    assert model.gradient.accelerated == ()
    with pytest.raises(ValueError, match="custom state"):
        _prepare_with(network, DelayAdjoint(on_unsupported="error"))
