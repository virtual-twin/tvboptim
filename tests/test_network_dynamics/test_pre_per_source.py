"""Per-source ``pre`` paths, shared by instantaneous and delayed couplings.

By the ``pre`` contract (elementwise over the message axes), ``pre`` runs once
per source value unless it reads the target state (``PRE_USES_LOCAL``),
per-edge inputs (``EDGE_PARAMS``), or a parameter (``PRE_PARAMS``) shaped for
the edge grid. Delayed couplings store ``pre(s)`` only when they opt in
(``PRE_PER_SOURCE`` or a separable ``pre_source``/``pre_target``).

- The rule follows the declared flags for every built-in coupling.
- Instantaneous couplings: the per-source path (dense ``W @ pre(s)``, sparse
  ``pre(s)`` gathered to edges) equals the per-edge path in value and VJP.
- Parameter shapes mean the same for instantaneous and delayed couplings:
  ``(N,)`` per source, ``(N, 1)`` per target.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from tvboptim.experimental.network_dynamics import Bunch, Network
from tvboptim.experimental.network_dynamics.coupling import (
    PER_SOURCE,
    DelayedCoupling,
    DelayedDifferenceCoupling,
    DelayedKuramotoCoupling,
    DelayedLinearCoupling,
    DelayedSigmoidalJansenRit,
    DelayedSigmoidCoupling,
    DelayedSumLinearCoupling,
    DifferenceCoupling,
    KuramotoCoupling,
    LinearCoupling,
    SigmoidalJansenRit,
    SigmoidCoupling,
    SumLinearCoupling,
    TanhCoupling,
)
from tvboptim.experimental.network_dynamics.dynamics.tvb import (
    JansenRit,
    Kuramoto,
    Linear,
)
from tvboptim.experimental.network_dynamics.graph import (
    DenseDelayGraph,
    DenseGraph,
    SparseDelayGraph,
    SparseGraph,
)

N_NODES = 5
DT = 0.1

_DECLARED = DelayedCoupling._pre_declared_per_source


def _set_storing(monkeypatch, store):
    """Allow (``store=True``, the default rule) or forbid storing messages."""
    monkeypatch.setattr(
        DelayedCoupling,
        "_pre_declared_per_source",
        lambda self: store and _DECLARED(self),
    )


# (id, dynamics factory, coupling factory)
INSTANT = [
    ("linear", Linear, lambda: LinearCoupling(source="x", G=0.7, b=0.1)),
    ("sum_linear", Linear, lambda: SumLinearCoupling(source="x", G=0.7)),
    ("sigmoid", Linear, lambda: SigmoidCoupling(source="x", slope=2.0)),
    ("tanh", Linear, lambda: TanhCoupling(source="x")),
    (
        "jansen_rit",
        JansenRit,
        lambda: SigmoidalJansenRit(source=["y1", "y2"], G=0.4),
    ),
    ("difference", Linear, lambda: DifferenceCoupling(source="x", local="x")),
    (
        "kuramoto",
        Kuramoto,
        lambda: KuramotoCoupling(source="theta", local="theta"),
    ),
]
DELAYED = [
    DelayedLinearCoupling(source="x"),
    DelayedSumLinearCoupling(source="x"),
    DelayedSigmoidCoupling(source="x"),
    DelayedSigmoidalJansenRit(source=["y1", "y2"]),
    DelayedDifferenceCoupling(source="x", local="x"),
    DelayedKuramotoCoupling(source="theta", local="theta"),
]


def _weights():
    rng = np.random.default_rng(0)
    weights = rng.random((N_NODES, N_NODES)) * (rng.random((N_NODES, N_NODES)) < 0.7)
    np.fill_diagonal(weights, 0.0)
    return jnp.asarray(weights)


def _graph(kind, delayed=False, source=None):
    """Test graph; with ``source``, only the edges leaving that node."""
    weights = _weights()
    if source is not None:
        weights = weights * (jnp.arange(N_NODES) == source)[None, :]
    if delayed:
        delays = jnp.where(weights > 0, 0.3, 0.0)
        dense = DenseDelayGraph(weights, delays)
        sparse_cls = SparseDelayGraph
    else:
        dense = DenseGraph(weights)
        sparse_cls = SparseGraph
    return dense if kind == "dense" else sparse_cls.from_dense(dense, threshold=0.0)


def _prepared(coupling, dynamics, graph, name):
    network = Network(dynamics, {name: coupling}, graph)
    data, coupling_state = coupling.prepare(network, DT, 0.0, 1.0)
    data = coupling.precompute(data, coupling.params, graph)
    n_states = len(network.dynamics.STATE_NAMES)
    state = jnp.asarray(np.random.default_rng(1).normal(size=(n_states, N_NODES)))
    return data, coupling_state, state


@pytest.mark.parametrize(
    "coupling",
    [make() for _, _, make in INSTANT] + DELAYED,
    ids=[c[0] for c in INSTANT] + [type(c).__name__ for c in DELAYED],
)
def test_per_source_rule_follows_declared_flags(coupling):
    local_without_split = coupling.PRE_USES_LOCAL and not coupling._pre_separable()
    expected = not (local_without_split or coupling.EDGE_PARAMS)
    assert coupling._pre_per_source(coupling.params, sparse=False) == expected


PER_SOURCE_INSTANT = [
    c for c in INSTANT if c[2]()._pre_per_source(c[2]().params, sparse=False)
]


@pytest.mark.parametrize("graph_kind", ["dense", "sparse"])
@pytest.mark.parametrize(
    "case", PER_SOURCE_INSTANT, ids=[c[0] for c in PER_SOURCE_INSTANT]
)
def test_instantaneous_per_source_path_matches_edge_path(case, graph_kind):
    _, dynamics_cls, make_coupling = case
    coupling = make_coupling()
    graph = _graph(graph_kind)
    data, coupling_state, state = _prepared(coupling, dynamics_cls(), graph, "instant")

    def run(st, p, per_source):
        coupling._pre_per_source = lambda *a, **k: per_source
        try:
            return coupling.compute(0.0, st, data, coupling_state, p, graph)
        finally:
            del coupling._pre_per_source

    node, node_vjp = jax.vjp(lambda st, p: run(st, p, True), state, coupling.params)
    edge, edge_vjp = jax.vjp(lambda st, p: run(st, p, False), state, coupling.params)
    np.testing.assert_allclose(np.asarray(node), np.asarray(edge), rtol=1e-12)
    ct = jnp.asarray(np.random.default_rng(2).normal(size=node.shape))
    for a, b in zip(jax.tree.leaves(node_vjp(ct)), jax.tree.leaves(edge_vjp(ct))):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-11, atol=1e-14)


# (id, coupling factory taking midpoint, delayed)
JANSEN_RIT = [
    (
        "instantaneous",
        lambda m: SigmoidalJansenRit(source=["y1", "y2"], midpoint=m),
        False,
    ),
    (
        "delayed",
        lambda m: DelayedSigmoidalJansenRit(source=["y1", "y2"], midpoint=m),
        True,
    ),
]


def _jr_output(make_coupling, delayed, midpoint, graph_kind="dense", source=None):
    coupling = make_coupling(midpoint)
    graph = _graph(graph_kind, delayed=delayed, source=source)
    name = "delayed" if delayed else "instant"
    data, coupling_state, state = _prepared(coupling, JansenRit(), graph, name)
    if delayed:
        history = coupling_state.history
        noise = np.random.default_rng(3).normal(scale=1.0, size=history.shape)
        coupling_state = Bunch(coupling_state, history=history + noise)
    return coupling.compute(0.0, state, data, coupling_state, coupling.params, graph)


@pytest.mark.parametrize("case", JANSEN_RIT, ids=[c[0] for c in JANSEN_RIT])
def test_per_target_parameter_means_per_target(case):
    """Row ``i`` of a per-target ``(N, 1)`` midpoint equals the scalar
    midpoint ``m_i`` at row ``i``."""
    _, make_coupling, delayed = case
    midpoints = jnp.linspace(5.0, 7.0, N_NODES)
    out = _jr_output(make_coupling, delayed, midpoints[:, None])
    for i, m in enumerate(midpoints):
        ref = _jr_output(make_coupling, delayed, float(m))
        np.testing.assert_allclose(
            np.asarray(out[:, i]), np.asarray(ref[:, i]), rtol=1e-12
        )


@pytest.mark.parametrize("source", [0, 2])
@pytest.mark.parametrize("case", JANSEN_RIT, ids=[c[0] for c in JANSEN_RIT])
def test_per_source_parameter_means_per_source(case, source):
    """With only the edges leaving ``source``, a per-source ``(N,)`` midpoint
    equals the scalar midpoint of that source."""
    _, make_coupling, delayed = case
    midpoints = jnp.linspace(5.0, 7.0, N_NODES)
    out = _jr_output(make_coupling, delayed, midpoints, source=source)
    ref = _jr_output(make_coupling, delayed, float(midpoints[source]), source=source)
    np.testing.assert_allclose(np.asarray(out), np.asarray(ref), rtol=1e-12)


class _EdgeMidpointJR(SigmoidalJansenRit):
    EDGE_PARAMS = ("midpoint",)


class _EdgeMidpointDelayedJR(DelayedSigmoidalJansenRit):
    EDGE_PARAMS = ("midpoint",)


# (id, undeclared coupling factory, reference with midpoint in EDGE_PARAMS, delayed)
PER_EDGE = [
    (
        "instantaneous",
        lambda m: SigmoidalJansenRit(source=["y1", "y2"], midpoint=m),
        lambda m: _EdgeMidpointJR(source=["y1", "y2"], midpoint=m),
        False,
    ),
    (
        "delayed",
        lambda m: DelayedSigmoidalJansenRit(source=["y1", "y2"], midpoint=m),
        lambda m: _EdgeMidpointDelayedJR(source=["y1", "y2"], midpoint=m),
        True,
    ),
]


@pytest.mark.parametrize("case", PER_EDGE, ids=[c[0] for c in PER_EDGE])
def test_sparse_one_dimensional_parameter_is_per_edge(case):
    """On a sparse graph an undeclared 1-D parameter is read per stored edge,
    as before: it equals the same values declared as an edge parameter."""
    _, make_coupling, make_reference, delayed = case
    graph = _graph("sparse", delayed=delayed)
    target_e, source_e = graph.edge_indices[:, 0], graph.edge_indices[:, 1]
    per_edge = jnp.asarray(np.random.default_rng(6).uniform(5.0, 7.0, (N_NODES,) * 2))
    values_e = per_edge[target_e, source_e]
    undeclared = _jr_output(make_coupling, delayed, values_e, "sparse")
    declared = _jr_output(make_reference, delayed, values_e, "sparse")
    np.testing.assert_allclose(np.asarray(undeclared), np.asarray(declared), rtol=1e-12)


def test_post_only_parameter_shape_keeps_per_source_path():
    """Only parameters ``pre`` reads decide the path: a gain used by ``post``
    may have any shape."""
    coupling = SigmoidalJansenRit(source=["y1", "y2"])
    params = Bunch({**coupling.params, "G": jnp.ones((1, N_NODES))})
    assert coupling._pre_per_source(params, sparse=False)
    assert coupling._pre_per_source(params, sparse=True)
    per_target = Bunch({**coupling.params, "midpoint": jnp.full((N_NODES, 1), 6.0)})
    assert not coupling._pre_per_source(per_target, sparse=False)
    per_source = Bunch({**coupling.params, "midpoint": jnp.full((N_NODES,), 6.0)})
    assert coupling._pre_per_source(per_source, sparse=False)
    assert not coupling._pre_per_source(per_source, sparse=True)


# ---------------------------------------------------------------------------
# Delayed couplings store pre(s) in the loop's history (pre at write time)
# ---------------------------------------------------------------------------

# (id, dynamics factory, coupling factory taking coupling kwargs)
DELAYED_CASES = [
    ("linear", Linear, lambda **kw: DelayedLinearCoupling(source="x", G=0.6, **kw)),
    (
        "sum_linear",
        Linear,
        lambda **kw: DelayedSumLinearCoupling(source="x", G=0.6, **kw),
    ),
    ("sigmoid", Linear, lambda **kw: DelayedSigmoidCoupling(source="x", **kw)),
    (
        "jansen_rit",
        JansenRit,
        lambda **kw: DelayedSigmoidalJansenRit(source=["y1", "y2"], G=0.4, **kw),
    ),
    (
        "jansen_rit_per_source",
        JansenRit,
        lambda **kw: DelayedSigmoidalJansenRit(
            source=["y1", "y2"], G=0.4, midpoint=jnp.linspace(5.0, 7.0, N_NODES), **kw
        ),
    ),
    (
        "difference",
        Linear,
        lambda **kw: DelayedDifferenceCoupling(source="x", local="x", **kw),
    ),
    (
        "kuramoto",
        Kuramoto,
        lambda **kw: DelayedKuramotoCoupling(source="theta", local="theta", **kw),
    ),
]


def _float_grads(f, config):
    """Gradient of a fixed random-weighted loss w.r.t. every float leaf."""
    paths_leaves, treedef = jax.tree_util.tree_flatten_with_path(config)
    leaves = [leaf for _, leaf in paths_leaves]
    is_float = [
        not jax.tree_util.keystr(p).startswith("['_internal']")
        and (
            isinstance(leaf, float)
            or jnp.issubdtype(getattr(leaf, "dtype", jnp.int32), jnp.floating)
        )
        for p, leaf in paths_leaves
    ]
    floats = [leaf for leaf, flag in zip(leaves, is_float) if flag]
    ys = f(config).ys
    weights = jnp.asarray(np.random.default_rng(7).normal(size=ys.shape))

    def loss(fl):
        it = iter(fl)
        c = treedef.unflatten(
            [next(it) if flag else x for x, flag in zip(leaves, is_float)]
        )
        return jnp.sum(jnp.sin(f(c).ys) * weights)

    return ys, jax.grad(loss)(floats)


@pytest.mark.parametrize("graph_kind", ["dense", "sparse"])
@pytest.mark.parametrize("interpolation", [None, "linear"])
@pytest.mark.parametrize("buffer", ["circular", "roll", "preallocated"])
@pytest.mark.parametrize("case", DELAYED_CASES, ids=[c[0] for c in DELAYED_CASES])
def test_stored_messages_match_read_time_pre(
    case, buffer, interpolation, graph_kind, monkeypatch
):
    from tvboptim.experimental.network_dynamics import prepare
    from tvboptim.experimental.network_dynamics.coupling.base import DelayedCoupling
    from tvboptim.experimental.network_dynamics.solvers import Heun

    _, dynamics_cls, make_coupling = case
    if case[0] == "jansen_rit_per_source" and graph_kind == "sparse":
        pytest.skip("on sparse graphs a 1-D parameter is per edge, not per source")
    graph = _graph(graph_kind, delayed=True)

    calls = []
    pre_on_rows = DelayedCoupling._pre_on_rows

    def counting(self, rows, params):
        calls.append(rows.shape)
        return pre_on_rows(self, rows, params)

    monkeypatch.setattr(DelayedCoupling, "_pre_on_rows", counting)

    def run(store):
        _set_storing(monkeypatch, store)
        coupling = make_coupling(
            buffer_strategy=buffer, history_interpolation=interpolation
        )
        network = Network(dynamics_cls(), {"delayed": coupling}, graph)
        f, config = prepare(network, Heun(), t0=0.0, t1=2.0, dt=DT)
        history = config.initial_state.coupling.delayed.history
        noise = np.random.default_rng(4).normal(scale=0.1, size=history.shape)
        config.initial_state.coupling.delayed.history = history + noise
        return _float_grads(f, config)

    ys_read, grads_read = run(False)
    assert not calls
    ys_store, grads_store = run(True)
    coupling = make_coupling()
    eligible = (
        interpolation is None
        and buffer != "preallocated"
        and coupling._pre_declared_per_source()
        and coupling._pre_per_source(coupling.params, sparse=graph_kind == "sparse")
    )
    assert bool(calls) == eligible
    np.testing.assert_allclose(
        np.asarray(ys_store), np.asarray(ys_read), rtol=1e-12, atol=1e-14
    )
    for a, b in zip(grads_store, grads_read):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize(
    "coupling, stores",
    [
        (DelayedSigmoidalJansenRit(source=["y1", "y2"]), True),
        (DelayedLinearCoupling(source="x"), True),
        (
            DelayedSigmoidalJansenRit(
                source=["y1", "y2"], history_interpolation="linear"
            ),
            False,
        ),
        (DelayedDifferenceCoupling(source="x", local="x"), False),
        (DelayedKuramotoCoupling(source="theta", local="theta"), True),
        (
            DelayedSigmoidalJansenRit(
                source=["y1", "y2"], midpoint=jnp.full((N_NODES, 1), 6.0)
            ),
            False,
        ),
    ],
    ids=[
        "jansen_rit",
        "linear",
        "interpolating",
        "difference",
        "kuramoto",
        "per_target",
    ],
)
def test_which_delayed_couplings_store_messages(coupling, stores):
    data, state = coupling._store_messages(
        Bunch(),
        Bunch(history=jnp.ones((3, 2, N_NODES))),
        coupling.params,
        _graph("dense", delayed=True),
        truncated=False,
    )
    assert data.get("stores_messages", False) == stores


class _RawWriter(DelayedLinearCoupling):
    """Opted-in custom ``pre`` with its own writer that stores raw states."""

    PRE_PER_SOURCE = True
    PRE_PARAMS = ()

    def pre(self, delayed_states, local_states, params):
        return 2.0 * delayed_states

    def update_state(self, coupling_data, coupling_state, new_state):
        raw = Bunch(coupling_data, stores_messages=False)
        return super().update_state(raw, coupling_state, new_state)


class _DoublingSignalWriter(DelayedLinearCoupling):
    """Opted-in nonlinear ``pre`` whose low-level writer doubles its input:
    storing would turn ``(2 s)^2`` into ``2 s^2``."""

    PRE_PER_SOURCE = True
    PRE_PARAMS = ()

    def pre(self, delayed_states, local_states, params):
        return delayed_states**2

    def _update_history_from_signal(self, coupling_data, coupling_state, signal):
        return super()._update_history_from_signal(
            coupling_data, coupling_state, 2.0 * signal
        )


WRITERS = [_RawWriter, _DoublingSignalWriter]


@pytest.mark.parametrize(
    "coupling",
    [
        _RawWriter(source="x"),
        _DoublingSignalWriter(source="x"),
        DelayedSigmoidalJansenRit(source=["y1", "y2"], buffer_strategy="preallocated"),
        DelayedSigmoidalJansenRit(
            source=["y1", "y2"], midpoint=jnp.linspace(5.0, 7.0, N_NODES)
        ),
    ],
    ids=[
        "custom_writer",
        "custom_signal_writer",
        "preallocated",
        "sparse_one_dimensional",
    ],
)
def test_message_history_requires_standard_io_and_layout(coupling):
    graph = _graph("sparse", delayed=True)
    data, _ = coupling._store_messages(
        Bunch(),
        Bunch(history=jnp.ones((3, 2, N_NODES))),
        coupling.params,
        graph,
        truncated=False,
    )
    assert not data.get("stores_messages", False)


@pytest.mark.parametrize("writer", WRITERS, ids=[w.__name__ for w in WRITERS])
def test_custom_writer_trajectory_unchanged(writer, monkeypatch):
    from tvboptim.experimental.network_dynamics import prepare
    from tvboptim.experimental.network_dynamics.solvers import Heun

    def run(store):
        _set_storing(monkeypatch, store)
        network = Network(
            Linear(gamma=-0.3),
            {"delayed": writer(source="x", G=0.5)},
            _graph("dense", delayed=True),
        )
        f, config = prepare(network, Heun(), t0=0.0, t1=2.0, dt=DT)
        return np.asarray(f(config).ys)

    np.testing.assert_array_equal(run(True), run(False))


def test_extreme_unread_history_keeps_gradient_finite():
    """An extreme value in a history row the simulation never reads must not
    turn the gradient into NaN (the sigmoid derivative is evaluated on every
    stored row)."""
    from tvboptim.experimental.network_dynamics import prepare
    from tvboptim.experimental.network_dynamics.solvers import Heun

    network = Network(
        JansenRit(),
        {"delayed": DelayedSigmoidalJansenRit(source=["y1", "y2"], G=0.4)},
        _graph("dense", delayed=True),
    )
    f, config = prepare(network, Heun(), t0=0.0, t1=DT, dt=DT)
    history = config.initial_state.coupling.delayed.history
    # One step reads only rows close to the newest; the oldest row is unread.
    config.initial_state.coupling.delayed.history = history.at[0, 0, 0].set(-2000.0)

    def loss(r):
        c = config.copy()
        c.coupling.delayed.r = r
        return jnp.sum(f(c).ys)

    grad = jax.grad(loss)(jnp.asarray(0.56))
    assert np.isfinite(float(grad))


# ---------------------------------------------------------------------------
# Separable target-dependent pre: pre_source / pre_target
# ---------------------------------------------------------------------------

SEPARABLE = [
    c for c in [make() for _, _, make in INSTANT] + DELAYED if c._pre_separable()
]


@pytest.mark.parametrize(
    "coupling", SEPARABLE, ids=[type(c).__name__ for c in SEPARABLE]
)
def test_split_equals_pre(coupling):
    """``pre_target(sum_j w_ij pre_source(s_j), x_i) == sum_j w_ij pre(s_j, x_i)``."""
    rng = np.random.default_rng(5)
    weights = _weights()
    s = jnp.asarray(rng.normal(size=(1, N_NODES)))
    x = jnp.asarray(rng.normal(size=(1, N_NODES)))
    params = coupling.params
    direct = jnp.sum(
        coupling.pre(
            jnp.broadcast_to(s[:, None, :], (1, N_NODES, N_NODES)),
            x[:, :, None],
            params,
        )
        * weights[None],
        axis=-1,
    )
    split = coupling.pre_target(coupling.pre_source(s, params) @ weights.T, x, params)
    np.testing.assert_allclose(
        np.asarray(split), np.asarray(direct), rtol=1e-12, atol=1e-13
    )


def test_subclass_changing_pre_drops_inherited_split():
    class Tanh(DelayedKuramotoCoupling):
        def pre(self, delayed_states, local_states, params):
            return jnp.tanh(delayed_states - local_states)

    assert DelayedKuramotoCoupling(source="theta", local="theta")._pre_separable()
    assert not Tanh(source="theta", local="theta")._pre_separable()


def test_subclass_changing_pre_drops_inherited_declarations():
    """``PRE_PER_SOURCE`` and ``PRE_PARAMS`` describe one ``pre``: a subclass
    that replaces ``pre`` does not inherit them."""

    class Log(DelayedSigmoidalJansenRit):
        def pre(self, delayed_states, local_states, params):
            return jnp.log(delayed_states[:1] * params.midpoint)

    class LogDeclared(Log):
        PRE_PER_SOURCE = True
        PRE_PARAMS = ("midpoint",)

    base = DelayedSigmoidalJansenRit(source=["y1", "y2"])
    assert base._pre_declared_per_source()
    assert base._pre_param_names() == ("cmax", "cmin", "midpoint", "r")
    log = Log(source=["y1", "y2"])
    assert not log._pre_declared_per_source()
    assert set(log._pre_param_names()) == set(log.params)
    declared = LogDeclared(source=["y1", "y2"])
    assert declared._pre_declared_per_source()
    assert declared._pre_param_names() == ("midpoint",)


@pytest.mark.parametrize("names", [("missing",), ["G"], ("G", "G")])
def test_pre_params_declaration_is_validated(names):
    from tvboptim.experimental.network_dynamics import prepare
    from tvboptim.experimental.network_dynamics.solvers import Heun

    class Declared(DelayedLinearCoupling):
        PRE_PARAMS = names

    network = Network(
        Linear(), {"delayed": Declared(source="x")}, _graph("dense", delayed=True)
    )
    with pytest.raises(ValueError, match="PRE_PARAMS"):
        prepare(network, Heun(), t0=0.0, t1=DT, dt=DT)


def test_kuramoto_split_at_synchrony_float32():
    """At synchrony ``sin(theta_j - theta_i)`` is exactly zero per edge; the
    split ``cos(theta_i) S - sin(theta_i) C`` cancels two weighted sums and
    leaves rounding of order ``eps * sum_j w_ij``."""
    n = 84
    rng = np.random.default_rng(8)
    weights = jnp.asarray(rng.random((n, n)), dtype=jnp.float32)
    coupling = KuramotoCoupling(source="theta", local="theta")
    bound = 4 * jnp.finfo(jnp.float32).eps * float(weights.sum(axis=1).max())
    for value in [0.3, 100.0]:
        theta = jnp.full((1, n), value, dtype=jnp.float32)
        sources = coupling.pre_source(theta, coupling.params)
        split = coupling.pre_target(sources @ weights.T, theta, coupling.params)
        assert split.dtype == jnp.float32
        assert float(jnp.max(jnp.abs(split))) <= bound


def test_directed_ring_per_edge_parameter_unchanged_by_storing(monkeypatch):
    """On a directed ring E == N, so a 1-D parameter fits both the edge and
    the source layout; storing messages must not reinterpret it."""
    from tvboptim.experimental.network_dynamics import prepare
    from tvboptim.experimental.network_dynamics.solvers import Heun

    ring = jnp.roll(jnp.eye(N_NODES), 1, axis=1) * 0.8
    graph = SparseDelayGraph.from_dense(
        DenseDelayGraph(ring, jnp.where(ring > 0, 0.3, 0.0)), threshold=0.0
    )
    midpoint_e = jnp.linspace(4.0, 8.0, N_NODES)

    def run(store):
        _set_storing(monkeypatch, store)
        coupling = DelayedSigmoidalJansenRit(
            source=["y1", "y2"], G=0.4, midpoint=midpoint_e
        )
        f, config = prepare(
            Network(JansenRit(), {"delayed": coupling}, graph),
            Heun(),
            t0=0.0,
            t1=2.0,
            dt=DT,
        )
        return np.asarray(f(config).ys)

    np.testing.assert_array_equal(run(True), run(False))


class _ScaledProduct(DelayedCoupling):
    """``pre(s, x) = a s x``: target-dependent, separable."""

    N_OUTPUT_STATES = PER_SOURCE
    DEFAULT_PARAMS = Bunch(G=0.5, a=1.0)
    PRE_USES_LOCAL = True

    def pre(self, delayed_states, local_states, params):
        return params.a * delayed_states * local_states

    def post(self, summed_inputs, local_states, params):
        return params.G * summed_inputs


class _ScaledProductSplit(_ScaledProduct):
    PRE_PARAMS = ("a",)

    def pre_source(self, delayed_states, params):
        return params.a * delayed_states

    def pre_target(self, summed_sources, local_states, params):
        return summed_sources * local_states


def _ring_graph():
    ring = jnp.roll(jnp.eye(N_NODES), 1, axis=1) * 0.8
    return SparseDelayGraph.from_dense(
        DenseDelayGraph(ring, jnp.where(ring > 0, 0.3, 0.0)), threshold=0.0
    )


@pytest.mark.parametrize(
    "graph_kind, a",
    [
        ("dense", 1.3),
        ("sparse", 1.3),
        ("ring", 1.3),
        ("ring", jnp.linspace(0.5, 1.5, N_NODES)),
    ],
    ids=["dense", "sparse", "ring", "ring_per_edge"],
)
def test_split_matches_edge_pre_in_simulation(graph_kind, a):
    """A declared split gives the same trajectory as ``pre`` on the edges,
    including a sparse per-edge parameter (directed ring: E == N), where the
    split does not apply and the target term must not be dropped."""
    from tvboptim.experimental.network_dynamics import prepare
    from tvboptim.experimental.network_dynamics.solvers import Heun

    graph = _ring_graph() if graph_kind == "ring" else _graph(graph_kind, True)

    def run(cls):
        coupling = cls(source="x", local="x", a=a)
        network = Network(Linear(gamma=-0.3), {"delayed": coupling}, graph)
        f, config = prepare(network, Heun(), t0=0.0, t1=2.0, dt=DT)
        history = config.initial_state.coupling.delayed.history
        noise = np.random.default_rng(9).normal(size=history.shape)
        config.initial_state.coupling.delayed.history = history + noise
        return np.asarray(f(config).ys)

    split = _ScaledProductSplit(source="x", local="x", a=a)
    assert split._pre_split(split.params, graph_kind != "dense") == (jnp.size(a) == 1)
    np.testing.assert_allclose(
        run(_ScaledProductSplit), run(_ScaledProduct), rtol=1e-11, atol=1e-13
    )


# (id, dynamics factory, instantaneous coupling, delayed coupling)
ZERO_DELAY_PAIRS = [
    (
        "linear",
        Linear,
        lambda: LinearCoupling(source="x", G=0.3, b=0.1),
        lambda: DelayedLinearCoupling(source="x", G=0.3, b=0.1),
    ),
    (
        "sum_linear",
        Linear,
        lambda: SumLinearCoupling(source="x", G=0.3),
        lambda: DelayedSumLinearCoupling(source="x", G=0.3),
    ),
    (
        "sigmoid",
        Linear,
        lambda: SigmoidCoupling(source="x", G=0.3, slope=2.0, midpoint=0.1),
        lambda: DelayedSigmoidCoupling(source="x", G=0.3, slope=2.0, midpoint=0.1),
    ),
    (
        "jansen_rit",
        JansenRit,
        lambda: SigmoidalJansenRit(source=["y1", "y2"], G=0.4),
        lambda: DelayedSigmoidalJansenRit(source=["y1", "y2"], G=0.4),
    ),
    (
        "difference",
        Linear,
        lambda: DifferenceCoupling(source="x", local="x", G=0.3),
        lambda: DelayedDifferenceCoupling(source="x", local="x", G=0.3),
    ),
    (
        "kuramoto",
        Kuramoto,
        lambda: KuramotoCoupling(source="theta", local="theta", G=0.3),
        lambda: DelayedKuramotoCoupling(source="theta", local="theta", G=0.3),
    ),
]


@pytest.mark.parametrize("graph_kind", ["dense", "sparse"])
@pytest.mark.parametrize("case", ZERO_DELAY_PAIRS, ids=[c[0] for c in ZERO_DELAY_PAIRS])
def test_zero_delay_matches_instantaneous(case, graph_kind):
    """Reference independent of the delayed read: with zero delays every
    delayed coupling (storing messages where it opts in) reproduces its
    instantaneous counterpart."""
    from tvboptim.experimental.network_dynamics import prepare
    from tvboptim.experimental.network_dynamics.solvers import Heun

    _, dynamics_cls, make_instant, make_delayed = case
    weights = _weights()
    delayed_graph = DenseDelayGraph(weights, jnp.zeros_like(weights))
    instant_graph = DenseGraph(weights)
    if graph_kind == "sparse":
        delayed_graph = SparseDelayGraph.from_dense(delayed_graph, threshold=0.0)
        instant_graph = SparseGraph.from_dense(instant_graph, threshold=0.0)

    def run(coupling, graph):
        network = Network(dynamics_cls(), {"delayed": coupling}, graph)
        f, config = prepare(network, Heun(), t0=0.0, t1=2.0, dt=DT)
        return np.asarray(f(config).ys)

    np.testing.assert_allclose(
        run(make_delayed(), delayed_graph),
        run(make_instant(), instant_graph),
        rtol=1e-11,
        atol=1e-13,
    )


# ---------------------------------------------------------------------------
# Review regressions (2026-12-04)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("horizon", [1, 3])
@pytest.mark.parametrize("case", DELAYED_CASES, ids=[c[0] for c in DELAYED_CASES])
def test_truncated_gradient_unchanged_by_storing(case, horizon, monkeypatch):
    """With a gradient horizon, ``pre``'s parameters must keep their gradient:
    a message stored in an earlier window would carry the parameter dependence
    across the cut."""
    from tvboptim.experimental.network_dynamics import prepare
    from tvboptim.experimental.network_dynamics.solvers import Heun

    _, dynamics_cls, make_coupling = case
    graph = _graph("dense", delayed=True)

    def run(store):
        _set_storing(monkeypatch, store)
        network = Network(dynamics_cls(), {"delayed": make_coupling()}, graph)
        f, config = prepare(network, Heun(grad_horizon=horizon), t0=0.0, t1=2.0, dt=DT)
        return _float_grads(f, config)

    ys_read, grads_read = run(False)
    ys_store, grads_store = run(True)
    np.testing.assert_allclose(np.asarray(ys_store), np.asarray(ys_read), rtol=1e-12)
    for a, b in zip(grads_store, grads_read):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-10, atol=1e-12)


class _SqrtInstant(LinearCoupling):
    """Custom ``pre`` with an infinite derivative at 0, no declaration."""

    def pre(self, incoming_states, local_states, params):
        return jnp.sqrt(incoming_states)


def test_sparse_undeclared_pre_skips_nodes_without_edges():
    """Sparse graphs evaluate an undeclared ``pre`` only on the stored edges:
    a node without outgoing edges at a value where ``pre'`` is infinite must
    not turn its gradient into NaN."""
    weights = _weights().at[:, 0].set(0.0)  # node 0 sends nothing
    graph = SparseGraph.from_dense(DenseGraph(weights), threshold=0.0)
    coupling = _SqrtInstant(source="x")
    data, coupling_state, _ = _prepared(coupling, Linear(), graph, "instant")
    state = jnp.full((1, N_NODES), 2.0).at[0, 0].set(0.0)

    def total(st):
        return jnp.sum(
            coupling.compute(0.0, st, data, coupling_state, coupling.params, graph)
        )

    grad = jax.grad(total)(state)
    assert np.all(np.isfinite(np.asarray(grad)))
    assert float(grad[0, 0]) == 0.0


def test_pre_params_of_parent_not_validated_for_new_pre():
    """A subclass that replaces ``pre`` does not inherit ``PRE_PARAMS``, so the
    parent's names must not be validated against its parameters."""
    from tvboptim.experimental.network_dynamics import prepare
    from tvboptim.experimental.network_dynamics.solvers import Heun

    class Gain(DelayedSigmoidalJansenRit):
        DEFAULT_PARAMS = Bunch(G=1.0)

        def pre(self, delayed_states, local_states, params):
            return jnp.tanh(delayed_states[:1] - delayed_states[1:2])

    coupling = Gain(source=["y1", "y2"])
    assert coupling._pre_param_names() == ("G",)
    network = Network(JansenRit(), {"delayed": coupling}, _graph("dense", True))
    prepare(network, Heun(), t0=0.0, t1=DT, dt=DT)
