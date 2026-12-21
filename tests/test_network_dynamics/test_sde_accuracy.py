"""Statistical accuracy of the native solvers with noise.

Many uncoupled nodes act as independent sample paths. The same Brownian path
is injected at every step size (fine increments summed), so differences
between step sizes are discretization error rather than sampling noise.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.sparse import BCOO

from tvboptim.experimental.network_dynamics import Network, prepare
from tvboptim.experimental.network_dynamics.core.bunch import Bunch
from tvboptim.experimental.network_dynamics.dynamics.base import AbstractDynamics
from tvboptim.experimental.network_dynamics.graph import SparseGraph
from tvboptim.experimental.network_dynamics.noise import AbstractNoise, AdditiveNoise
from tvboptim.experimental.network_dynamics.solvers import Euler, Heun, RungeKutta4

# Weak order with additive noise.
WEAK_ORDER = {Euler: 1.0, Heun: 2.0, RungeKutta4: 2.0}


class _DoubleWell(AbstractDynamics):
    STATE_NAMES = ("x",)
    INITIAL_STATE = (0.5,)
    DEFAULT_PARAMS = Bunch()
    COUPLING_INPUTS = {}

    def dynamics(self, t, state, params, coupling, external):
        return state - state**3


class _Linear(AbstractDynamics):
    STATE_NAMES = ("x",)
    INITIAL_STATE = (1.0,)
    DEFAULT_PARAMS = Bunch(mu=0.2)
    COUPLING_INPUTS = {}

    def dynamics(self, t, state, params, coupling, external):
        return params.mu * state


class _ProportionalNoise(AbstractNoise):
    DEFAULT_PARAMS = Bunch(sigma=0.6)

    def diffusion(self, t, state, params):
        return params.sigma * state[self._state_indices]


def _paths(n_paths):
    """Graph with ``n_paths`` uncoupled nodes."""
    return SparseGraph(
        BCOO((jnp.zeros(1), jnp.array([[0, 1]])), shape=(n_paths, n_paths))
    )


def _final(network, solver_type, t1, xi):
    """Final states for standard normal increments ``xi`` [steps, 1, paths]."""
    n_steps = xi.shape[0]
    model, config = prepare(network, solver_type(), t1=t1, dt=t1 / n_steps)
    config._internal.noise_samples = xi
    return np.asarray(model(config).ys[-1, 0], dtype=np.float64)


def _coarsen(xi, factor):
    return xi.reshape(-1, factor, *xi.shape[1:]).sum(1) / np.sqrt(factor)


def _slope(dts, errors):
    return np.polyfit(np.log(dts), np.log(np.abs(errors)), 1)[0]


@pytest.mark.parametrize("solver_type", list(WEAK_ORDER))
def test_weak_order_with_additive_noise(solver_type):
    t1, n_paths, n_fine = 2.0, 20000, 512
    network = Network(
        dynamics=_DoubleWell(),
        coupling={},
        graph=_paths(n_paths),
        noise=AdditiveNoise(sigma=0.5),
    )
    xi = np.asarray(jax.random.normal(jax.random.key(3), (n_fine, 1, n_paths)))
    reference = _final(network, Heun, t1, xi)

    steps = (16, 32, 64)
    bias = [
        np.mean(_final(network, solver_type, t1, _coarsen(xi, n_fine // n)) ** 2)
        - np.mean(reference**2)
        for n in steps
    ]

    order = _slope([t1 / n for n in steps], bias)
    assert abs(order - WEAK_ORDER[solver_type]) < 0.5, (order, bias)


@pytest.mark.parametrize("solver_type", list(WEAK_ORDER))
def test_state_dependent_noise_is_ito(solver_type):
    """dX = mu X dt + sigma X dW has closed-form Ito and Stratonovich paths."""
    mu, sigma, t1, n_paths, n_steps = 0.2, 0.6, 1.0, 20000, 64
    network = Network(
        dynamics=_Linear(mu=mu),
        coupling={},
        graph=_paths(n_paths),
        noise=_ProportionalNoise(sigma=sigma),
    )
    xi = np.asarray(jax.random.normal(jax.random.key(0), (n_steps, 1, n_paths)))
    w = xi[:, 0].astype(np.float64).sum(0) * np.sqrt(t1 / n_steps)
    ito = np.exp((mu - sigma**2 / 2) * t1 + sigma * w)
    stratonovich = np.exp(mu * t1 + sigma * w)

    x = _final(network, solver_type, t1, xi)

    assert np.mean(np.abs(x - ito)) < 0.25 * np.mean(np.abs(x - stratonovich))
