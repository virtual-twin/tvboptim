"""Per-source ``pre`` paths, shared by instantaneous and delayed couplings.

By the ``pre`` contract (elementwise over the message axes), ``pre`` runs once
per source value unless it reads the target state (``PRE_USES_LOCAL``),
per-edge inputs (``EDGE_PARAMS``), or a parameter (``PRE_PARAMS``) shaped for
the edge grid. Delayed couplings then store ``pre(s)`` in their history;
unread signals are detached before ``pre``. Shared parameters retain their
original shapes and must have finite derivatives even at unread values.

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

from tvboptim.experimental.network_dynamics import Bunch, Network, prepare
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
from tvboptim.experimental.network_dynamics.coupling._history import message_reads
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
from tvboptim.experimental.network_dynamics.solvers import Heun

N_NODES = 5
DT = 0.1


def _compare_history_paths(monkeypatch, run, *, expected=True):
    """Run once with raw history and once with the normal storage decision."""
    store_messages = DelayedCoupling._store_messages
    decisions = []

    def raw(self, data, state, *args, **kwargs):
        return data, state

    def checked(self, *args, **kwargs):
        data, state = store_messages(self, *args, **kwargs)
        decisions.append(data.get("stores_messages", False))
        return data, state

    with monkeypatch.context() as patch:
        patch.setattr(DelayedCoupling, "_store_messages", raw)
        reference = run()
        patch.setattr(DelayedCoupling, "_store_messages", checked)
        actual = run()
    assert decisions and all(stored == expected for stored in decisions)
    return reference, actual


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
    if isinstance(coupling, (KuramotoCoupling, DelayedKuramotoCoupling)):
        expected = "split"
    elif coupling.PRE_USES_LOCAL or coupling.EDGE_PARAMS:
        expected = "edge"
    else:
        expected = "source"
    assert coupling._pre_mode(coupling.params, sparse=False) == expected


PER_SOURCE_INSTANT = [case for case in INSTANT if case[0] != "difference"]


@pytest.mark.parametrize("graph_kind", ["dense", "sparse"])
@pytest.mark.parametrize(
    "case", PER_SOURCE_INSTANT, ids=[c[0] for c in PER_SOURCE_INSTANT]
)
def test_instantaneous_per_source_path_matches_edge_path(case, graph_kind, monkeypatch):
    _, dynamics_cls, make_coupling = case
    coupling = make_coupling()
    graph = _graph(graph_kind)
    data, coupling_state, state = _prepared(coupling, dynamics_cls(), graph, "instant")

    def run(st, p):
        return coupling.compute(0.0, st, data, coupling_state, p, graph)

    assert coupling._pre_mode(coupling.params, graph_kind == "sparse") != "edge"
    node, node_vjp = jax.vjp(run, state, coupling.params)
    monkeypatch.setattr(coupling, "_pre_mode", lambda *args: "edge")
    edge, edge_vjp = jax.vjp(run, state, coupling.params)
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
    assert coupling._pre_mode(params, sparse=False) == "source"
    assert coupling._pre_mode(params, sparse=True) == "source"
    per_target = Bunch({**coupling.params, "midpoint": jnp.full((N_NODES, 1), 6.0)})
    assert coupling._pre_mode(per_target, sparse=False) == "edge"
    per_source = Bunch({**coupling.params, "midpoint": jnp.full((N_NODES,), 6.0)})
    assert coupling._pre_mode(per_source, sparse=False) == "source"
    assert coupling._pre_mode(per_source, sparse=True) == "edge"


# ---------------------------------------------------------------------------
# Delayed couplings store pre(s) in the loop's history (pre at write time)
# ---------------------------------------------------------------------------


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

    def rollout(fl):
        it = iter(fl)
        c = treedef.unflatten(
            [next(it) if flag else x for x, flag in zip(leaves, is_float)]
        )
        return f(c).ys

    ys, pullback = jax.vjp(rollout, floats)
    weights = jnp.asarray(
        np.random.default_rng(7).normal(size=ys.shape), dtype=ys.dtype
    )
    return ys, pullback(weights)[0]


def _assert_matches_raw_history(monkeypatch, run):
    (ys_raw, grads_raw), (ys_stored, grads_stored) = _compare_history_paths(
        monkeypatch, run
    )
    np.testing.assert_allclose(ys_stored, ys_raw, rtol=1e-12, atol=1e-14)
    for actual, expected in zip(grads_stored, grads_raw, strict=True):
        assert np.all(np.isfinite(actual))
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


# Exercise each transformation and both write layouts. Cases that cannot store
# messages are tested directly below instead of comparing two raw rollouts.
@pytest.mark.parametrize(
    "graph_kind, dynamics, coupling",
    [
        ("dense", Linear, DelayedLinearCoupling(source="x")),
        (
            "sparse",
            Linear,
            DelayedSumLinearCoupling(source="x", buffer_strategy="roll"),
        ),
        ("sparse", Linear, DelayedSigmoidCoupling(source="x")),
        ("sparse", JansenRit, DelayedSigmoidalJansenRit(source=["y1", "y2"], G=0.4)),
        (
            "dense",
            JansenRit,
            DelayedSigmoidalJansenRit(
                source=["y1", "y2"],
                midpoint=jnp.linspace(5.0, 7.0, N_NODES),
                G=0.4,
                buffer_strategy="roll",
            ),
        ),
        ("dense", Kuramoto, DelayedKuramotoCoupling(source="theta", local="theta")),
        (
            "sparse",
            Kuramoto,
            DelayedKuramotoCoupling(
                source="theta", local="theta", buffer_strategy="roll"
            ),
        ),
    ],
    ids=[
        "linear",
        "sum",
        "sigmoid",
        "jr",
        "jr_per_source",
        "kuramoto_dense",
        "kuramoto_sparse",
    ],
)
def test_stored_messages_match_read_time_pre(
    graph_kind, dynamics, coupling, monkeypatch
):
    graph = _graph(graph_kind, delayed=True)
    network = Network(dynamics(), {"delayed": coupling}, graph)

    def run():
        f, config = prepare(network, Heun(), t0=0.0, t1=2.0, dt=DT)
        state = config.initial_state.coupling.delayed
        noise = np.random.default_rng(4).normal(scale=0.1, size=state.history.shape)
        state.history = state.history + noise
        return _float_grads(f, config)

    _assert_matches_raw_history(monkeypatch, run)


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
    graph = _graph("dense", delayed=True)
    first = coupling.SOURCE_STATE_NAMES
    first = first if isinstance(first, str) else first[0]
    dynamics = {"theta": Kuramoto, "x": Linear}.get(first, JansenRit)
    data, state, _ = _prepared(coupling, dynamics(), graph, "delayed")
    data, state = coupling._store_messages(
        data, state, coupling.params, graph, truncated=False, n_steps=5
    )
    assert data.get("stores_messages", False) == stores


class _RawWriter(DelayedLinearCoupling):
    """Custom ``pre`` with a writer that stores raw states."""

    PRE_PARAMS = ()

    def pre(self, delayed_states, local_states, params):
        return 2.0 * delayed_states

    def update_state(self, coupling_data, coupling_state, new_state):
        raw = Bunch(coupling_data, stores_messages=False)
        return super().update_state(raw, coupling_state, new_state)


class _DoublingSignalWriter(DelayedLinearCoupling):
    """Nonlinear ``pre`` whose low-level writer doubles its input:
    storing would turn ``(2 s)^2`` into ``2 s^2``."""

    PRE_PARAMS = ()

    def pre(self, delayed_states, local_states, params):
        return delayed_states**2

    def _update_history_from_signal(self, coupling_data, coupling_state, signal):
        return super()._update_history_from_signal(
            coupling_data, coupling_state, 2.0 * signal
        )


class _RawReader(DelayedLinearCoupling):
    def _compute_from_history(
        self, local_states, coupling_data, coupling_state, params, graph
    ):
        return coupling_state.history[-1]


WRITERS = [_RawWriter, _DoublingSignalWriter]


@pytest.mark.parametrize(
    "coupling",
    [
        _RawReader(source="x"),
        _RawWriter(source="x"),
        _DoublingSignalWriter(source="x"),
        DelayedSigmoidalJansenRit(source=["y1", "y2"], buffer_strategy="preallocated"),
        DelayedSigmoidalJansenRit(
            source=["y1", "y2"], midpoint=jnp.linspace(5.0, 7.0, N_NODES)
        ),
    ],
    ids=[
        "custom_reader",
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
        n_steps=5,
    )
    assert not data.get("stores_messages", False)


@pytest.mark.parametrize("writer", WRITERS, ids=[w.__name__ for w in WRITERS])
def test_custom_writer_trajectory_unchanged(writer, monkeypatch):

    def run():
        network = Network(
            Linear(gamma=-0.3),
            {"delayed": writer(source="x", G=0.5)},
            _graph("dense", delayed=True),
        )
        f, config = prepare(network, Heun(), t0=0.0, t1=2.0, dt=DT)
        return np.asarray(f(config).ys)

    np.testing.assert_array_equal(
        *_compare_history_paths(monkeypatch, run, expected=False)
    )


def test_extreme_unread_history_keeps_gradient_finite():
    """An extreme value in a history row the simulation never reads must not
    turn the gradient into NaN (the sigmoid derivative is evaluated on every
    stored row)."""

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
    KuramotoCoupling(source="theta", local="theta"),
    DelayedKuramotoCoupling(source="theta", local="theta"),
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

    class Partial(Tanh):
        pre_source = DelayedKuramotoCoupling.pre_source

    for cls in (Tanh, Partial):
        coupling = cls(source="theta", local="theta")
        assert coupling._pre_mode(coupling.params, sparse=False) == "edge"


def test_subclass_changing_pre_drops_inherited_declarations():
    """``PRE_PARAMS`` describes one ``pre``: a subclass that replaces ``pre``
    does not inherit it."""

    # Exercise subclass creation after the parent ABC cache has been populated.
    assert issubclass(DelayedSigmoidalJansenRit, DelayedSigmoidalJansenRit)

    class Log(DelayedSigmoidalJansenRit):
        def pre(self, delayed_states, local_states, params):
            return jnp.log(delayed_states[:1] * params.midpoint)

    class LogDeclared(Log):
        PRE_PARAMS = ("midpoint",)

    base = DelayedSigmoidalJansenRit(source=["y1", "y2"])
    assert base.PRE_PARAMS == ("cmax", "cmin", "midpoint", "r")
    log = Log(source=["y1", "y2"])
    assert log.PRE_PARAMS is None
    declared = LogDeclared(source=["y1", "y2"])
    assert declared.PRE_PARAMS == ("midpoint",)


@pytest.mark.parametrize("names", [("missing",), ["G"], ("G", "G")])
def test_pre_params_declaration_is_validated(names):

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

    graph = _ring_graph()
    midpoint_e = jnp.linspace(4.0, 8.0, N_NODES)

    def run():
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

    np.testing.assert_array_equal(
        *_compare_history_paths(monkeypatch, run, expected=False)
    )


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
    expected = "split" if jnp.size(a) == 1 else "edge"
    assert split._pre_mode(split.params, graph_kind != "dense") == expected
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


class _SqrtInstant(LinearCoupling):
    """Custom ``pre`` with an infinite derivative at 0."""

    def pre(self, incoming_states, local_states, params):
        return jnp.sqrt(incoming_states)


def test_sparse_node_path_detaches_nodes_without_edges():
    """The sparse node path evaluates ``pre`` also on nodes without outgoing
    edges: one at a value where ``pre'`` is infinite must not turn its
    gradient into NaN."""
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

    class Gain(DelayedSigmoidalJansenRit):
        DEFAULT_PARAMS = Bunch(G=1.0)

        def pre(self, delayed_states, local_states, params):
            return jnp.tanh(delayed_states[:1] - delayed_states[1:2])

    coupling = Gain(source=["y1", "y2"])
    assert coupling.PRE_PARAMS is None
    network = Network(JansenRit(), {"delayed": coupling}, _graph("dense", True))
    prepare(network, Heun(), t0=0.0, t1=DT, dt=DT)


class _SqrtDelayed(DelayedLinearCoupling):
    """Custom delayed ``pre`` with an infinite derivative at 0."""

    def pre(self, delayed_states, local_states, params):
        return jnp.sqrt(delayed_states)


@pytest.mark.parametrize("buffer", ["circular", "roll"])
def test_stored_messages_detach_unread_rows(buffer, monkeypatch):
    """Node 0 sends one edge with a delay longer than the run, so only its
    oldest initial rows are read. Its other rows are zero, where ``sqrt'`` is
    infinite: storing evaluates ``pre`` there but must give the per-edge
    path's finite gradient."""

    weights = jnp.zeros((N_NODES, N_NODES)).at[1, 0].set(0.8).at[3, 2].set(0.5)
    delays = jnp.zeros((N_NODES, N_NODES)).at[1, 0].set(0.8).at[3, 2].set(0.2)
    graph = SparseDelayGraph.from_dense(DenseDelayGraph(weights, delays), 0.0)

    def run():
        coupling = _SqrtDelayed(source="x", G=0.5, buffer_strategy=buffer)
        network = Network(Linear(gamma=-0.3), {"delayed": coupling}, graph)
        f, config = prepare(network, Heun(), t0=0.0, t1=0.5, dt=DT)
        state = config.initial_state
        history = jnp.full(state.coupling.delayed.history.shape, 1.5)
        # Oldest row first in both layouts (circular: write_idx 0); a delay of
        # 8 steps over 5 steps reads the 5 oldest rows.
        unread = jnp.arange(history.shape[0]) > 4
        history = history.at[:, 0, 0].set(jnp.where(unread, 0.0, 1.5))
        state.coupling.delayed.history = history
        state.dynamics = jnp.full(state.dynamics.shape, 1.0).at[0, 0].set(0.0)
        return _float_grads(f, config)

    _assert_matches_raw_history(monkeypatch, run)


@pytest.mark.parametrize("graph_kind", ["dense", "sparse"])
def test_rows_read_matches_enumeration(graph_kind):
    """Compare masks with direct enumeration, including a shifted cursor."""
    delays = np.array([[0, 3, 5], [2, 1, 5], [5, 3, 0]])
    source = np.arange(3)
    if graph_kind == "sparse":
        # No outgoing edges for source 2.
        source = np.array([0, 0, 1])
        delays = np.array([0, 5, 3])
    edges = list(zip(np.broadcast_to(source, delays.shape).ravel(), delays.ravel()))
    state = Bunch(history=jnp.zeros((6, 1, 3)), write_idx=jnp.int32(2))
    for n_steps in (0, 1, 4, 30):
        initial, last = message_reads(
            state, jnp.asarray(delays), jnp.asarray(source), n_steps
        )
        expected = np.zeros((6, 3), dtype=bool)
        written = np.zeros((n_steps, 3), dtype=bool)
        for t in range(n_steps):
            for j, delay in edges:
                row = t - delay
                if row <= 0:
                    expected[(2 - 1 + row) % 6, j] = True
                else:
                    written[row - 1, j] = True
        np.testing.assert_array_equal(initial, expected)
        np.testing.assert_array_equal(
            np.arange(1, n_steps + 1)[:, None] <= np.asarray(last), written
        )


# ---------------------------------------------------------------------------
# Review regressions (2026-12-08)
# ---------------------------------------------------------------------------


class _SqrtDelayedStoring(_SqrtDelayed):
    """``_SqrtDelayed`` that declares a parameter-free ``pre``, so its
    messages may be stored."""

    PRE_PARAMS = ()


@pytest.mark.parametrize(
    "graph_kind, horizon", [("dense", 1), ("sparse", 1), ("sparse", 2)]
)
def test_truncated_singular_pre_has_finite_gradients(graph_kind, horizon):
    """Node 0 stays at 0 and is read two steps later, so with a short horizon
    every read of it lies in a later window. Raw history detaches the row
    before ``pre``; a stored ``sqrt(0)`` must not turn the cut into NaN.
    (Dense reads also evaluate the zero-weight self pair with delay 0, which
    a horizon of 2 keeps in its window.)"""

    weights = jnp.array([[0.0, 0.0], [0.8, 0.0]])
    dense = DenseDelayGraph(weights, jnp.where(weights > 0, 2 * DT, 0.0))
    graph = dense if graph_kind == "dense" else SparseDelayGraph.from_dense(dense, 0.0)

    coupling = _SqrtDelayedStoring(source="x", G=0.5)
    network = Network(Linear(gamma=-0.3), {"delayed": coupling}, graph)
    f, config = prepare(network, Heun(grad_horizon=horizon), t0=0.0, t1=0.6, dt=DT)
    state = config.initial_state
    history = jnp.ones(state.coupling.delayed.history.shape)
    state.coupling.delayed.history = history.at[..., 0].set(0.0)
    state.dynamics = jnp.ones(state.dynamics.shape).at[0, 0].set(0.0)
    _, grads = _float_grads(f, config)
    assert all(np.all(np.isfinite(g)) for g in grads)


def _gated_pre(incoming_states, params):
    """Elementwise transfer chosen by a scalar parameter's sign."""
    return jax.lax.cond(params.G > 0, jnp.tanh, jnp.sin, incoming_states)


class _GatedInstant(LinearCoupling):
    PRE_PARAMS = ("G",)

    def pre(self, incoming_states, local_states, params):
        return _gated_pre(incoming_states, params)


class _GatedDelayed(DelayedLinearCoupling):
    PRE_PARAMS = ("G",)

    def pre(self, delayed_states, local_states, params):
        return _gated_pre(delayed_states, params)


@pytest.mark.parametrize("graph_kind", ["dense", "sparse"])
@pytest.mark.parametrize("coupling_cls", [_GatedInstant, _GatedDelayed])
def test_scalar_parameter_control_flow_in_pre(coupling_cls, graph_kind):
    """A scalar parameter stays scalar in ``pre`` on every path, so control
    flow on it (``lax.cond``) works, forward-only and under ``grad``."""

    delayed = issubclass(coupling_cls, DelayedCoupling)
    graph = _graph(graph_kind, delayed=delayed)
    name = "delayed" if delayed else "instant"
    network = Network(Linear(), {name: coupling_cls(source="x", G=0.5)}, graph)
    f, config = prepare(network, Heun(), t0=0.0, t1=1.0, dt=DT)
    assert np.all(np.isfinite(np.asarray(f(config).ys)))
    _, grads = _float_grads(f, config)
    assert all(np.all(np.isfinite(np.asarray(g))) for g in grads)


class _SharedCoeffs(DelayedLinearCoupling):
    DEFAULT_PARAMS = Bunch(DelayedLinearCoupling.DEFAULT_PARAMS, coeffs=0.0)

    def pre(self, delayed_states, local_states, params):
        return params.coeffs[0] * delayed_states + params.coeffs[1]


@pytest.mark.parametrize("size", [2, N_NODES])
def test_shared_coefficients_match_raw_history(size, monkeypatch):
    """Even a length-N parameter may contain coefficients shared by all sources."""

    # Source 1 arrives later. Other sources still use coeffs[1] on the final reads.
    delays = jnp.zeros((N_NODES, N_NODES)).at[:, 1].set(3 * DT)
    graph = DenseDelayGraph(_weights(), delays)

    def run():
        coupling = _SharedCoeffs(source="x", G=0.5, coeffs=jnp.linspace(0.6, 1.1, size))
        network = Network(Linear(gamma=-0.3), {"delayed": coupling}, graph)
        f, config = prepare(network, Heun(), t0=0.0, t1=3.0, dt=DT)
        return _float_grads(f, config)

    _assert_matches_raw_history(monkeypatch, run)


@pytest.mark.parametrize("horizon", [1, 3])
def test_truncated_pre_parameter_gradient(horizon):
    """A read in the last window differentiates pre even for earlier writes.

    With zero damping, unit gain and a constant message p, each step adds
    0.8 * dt * p per node. The last window contributes exactly horizon such terms.
    """

    class ConstantMessage(DelayedLinearCoupling):
        DEFAULT_PARAMS = Bunch(DelayedLinearCoupling.DEFAULT_PARAMS, p=1.0)

        def pre(self, incoming, local, params):
            return jnp.full_like(incoming, params.p)

    coupling = ConstantMessage(source="x")
    network = Network(Linear(gamma=0.0), {"delayed": coupling}, _ring_graph())
    f, config = prepare(network, Heun(grad_horizon=horizon), t0=0.0, t1=0.6, dt=DT)

    def last(p):
        c = config.copy()
        c.coupling.delayed.p = p
        ys = f(c).ys
        assert ys.shape[0] == 6
        return ys[-1].mean()

    # Each node has a single incoming edge of weight 0.8.
    np.testing.assert_allclose(jax.grad(last)(1.0), horizon * DT * 0.8, rtol=1e-12)
