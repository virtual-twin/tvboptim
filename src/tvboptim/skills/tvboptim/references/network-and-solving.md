# Network construction and solving

## Contents

- [Choose the simulation level](#choose-the-simulation-level)
- [Build a network](#build-a-network)
- [Use solve and prepare](#use-solve-and-prepare)
- [Choose graphs, coupling, and solvers](#choose-graphs-coupling-and-solvers)
- [Sweep and differentiate delays](#sweep-and-differentiate-delays)
- [Warm-start simulations](#warm-start-simulations)
- [Control long-simulation memory and gradients](#control-long-simulation-memory-and-gradients)
- [Diagnose failures](#diagnose-failures)

## Choose the simulation level

Use a bare `AbstractDynamics` instance for a single node or several uncoupled nodes. Pass `n_nodes` only on the bare-dynamics path:

```python
from tvboptim.experimental.network_dynamics import solve
from tvboptim.experimental.network_dynamics.dynamics import Lorenz
from tvboptim.experimental.network_dynamics.solvers import Heun

result = solve(Lorenz(), Heun(), t0=0.0, t1=2.0, dt=0.01, n_nodes=3)
```

Use `Network` when structural connectivity, coupling, delays, or node-to-node interactions matter. One `Network` applies one dynamics model to every node. When different node subsets need different dynamics on one shared graph, read [heterogeneous-networks.md](heterogeneous-networks.md) instead.

## Build a network

This is the minimal current pattern for a delayed Reduced Wong-Wang network:

```python
import jax
import jax.numpy as jnp

from tvboptim.experimental.network_dynamics import Network, prepare, solve
from tvboptim.experimental.network_dynamics.coupling import DelayedLinearCoupling
from tvboptim.experimental.network_dynamics.dynamics.tvb import ReducedWongWang
from tvboptim.experimental.network_dynamics.graph import DenseDelayGraph
from tvboptim.experimental.network_dynamics.noise import AdditiveNoise
from tvboptim.experimental.network_dynamics.solvers import Heun

weights = jnp.array([[0.0, 1.0], [1.0, 0.0]])
delays = jnp.array([[0.0, 2.0], [2.0, 0.0]])

network = Network(
    dynamics=ReducedWongWang(w=0.7, INITIAL_STATE=(0.1,)),
    coupling={"delayed": DelayedLinearCoupling(source="S", G=0.1)},
    graph=DenseDelayGraph(weights=weights, delays=delays),
    noise=AdditiveNoise(sigma=1e-5, key=jax.random.key(0)),
)

result = solve(network, Heun(), t0=0.0, t1=4.0, dt=0.1)
assert result.ys.shape == (40, 1, 2)
assert result.variable_names == ("S",)
assert jnp.isfinite(result.ys).all()
```

For bundled anatomy, load raw arrays and make preprocessing explicit:

```python
from tvboptim.data import load_structural_connectivity

weights, lengths, labels = load_structural_connectivity("dk_average")
weights = weights / jnp.max(weights)
delays = lengths / 3.0  # mm divided by mm/ms gives ms
graph = DenseDelayGraph(weights, delays, region_labels=labels)
```

Do not silently normalize weights or choose a conduction speed for the user. Record the transformation and units.

## Use solve and prepare

`solve` prepares and immediately runs a simulation. `prepare` returns a pure function plus a mutable `Bunch` config:

```python
solve_fn, config = prepare(network, Heun(), t0=0.0, t1=4.0, dt=0.1)
result_eager = solve_fn(config)
result_jit = jax.jit(solve_fn)(config)

assert jnp.allclose(result_eager.ys, result_jit.ys)
print(config)
```

For a prepared network, expect these top-level paths:

- `config.dynamics`: dynamics parameters such as Reduced Wong-Wang `w`;
- `config.coupling.<name>`: parameters for each supplied coupling, such as `G`;
- `config.graph`: graph PyTree;
- `config.noise`: noise parameters and key when noise is present;
- `config.external`: external-input parameters when present;
- `config.initial_state.dynamics`, `.coupling`, and `.external`: runtime carry state;
- `config._internal`: prepared implementation data; do not edit casually.

Print or traverse the actual config before assigning a parameter. Reduced Wong-Wang has no dynamics parameter named `G`; global coupling belongs under `config.coupling.<name>.G`.

Native solvers save post-step states. For `t0=0`, `t1=4`, and `dt=0.1`, timestamps run from `0.1` through `4.0` and contain 40 samples.

## Choose graphs, coupling, and solvers

Use compatible component pairs:

| Need | Graph | Coupling |
|---|---|---|
| Instantaneous dense network | `DenseGraph` | `LinearCoupling` or another instantaneous subclass |
| Delayed dense network | `DenseDelayGraph` | `DelayedLinearCoupling` or another delayed subclass |
| Instantaneous sparse network | `SparseGraph` | a compatible instantaneous coupling |
| Delayed sparse network | `SparseDelayGraph` | a compatible delayed coupling |

Use measured memory/runtime behavior to choose dense versus sparse representations; do not rely on a universal node-count threshold.

## Sweep and differentiate delays

Delay read indices are rebuilt from the graph on every forward pass, so delays are live values. Assigning to them from a `GridAxis`, a `Space` sweep, or a gradient step changes the simulation without another `prepare()` call.

Use `DenseLengthGraph` when conduction speed is the quantity of interest. It owns `lengths` and a scalar `speed` and derives `delays = lengths / speed`, which makes speed a single sweepable leaf at `config.graph.speed`:

```python
from tvboptim.experimental.network_dynamics.graph import DenseLengthGraph

graph = DenseLengthGraph(weights=weights, lengths=lengths, speed=3.0)
```

Delay gradients need an interpolating history read. The default nearest-slot read leaves delays sweepable but not gradient-accessible, because the read index is piecewise constant:

```python
coupling = DelayedLinearCoupling(source="S", G=0.1, history_interpolation="linear")
```

`history_interpolation="linear"` blends the two neighboring history slots so `d/d(delays)` and `d/d(speed)` carry signal, and it enables the solver's stage-time shift, which removes the delay bias introduced by freezing coupling across stages. Choose it deliberately: it changes the numerical result, not only the gradient, and costs a second history read per connection. It pays off for deterministic runs and delay gradients. For noisy forward runs the default is usually enough.

`KuramotoCoupling` and `DelayedKuramotoCoupling` are available for phase models.

Use native `Euler`, `Heun`, or `RungeKutta4` for delays, auxiliaries, variables-of-interest filtering, block scans, and prepared temporal observations. Use `BoundedSolver` only when state clipping is an intentional numerical/modeling choice.

Before choosing `DiffraxSolver`, inspect the current dispatch. The current experimental path rejects delayed coupling, prepared temporal observations, auxiliary recording, and variables-of-interest filtering in cases the native path supports. When exact output times matter, configure a `SaveAt(ts=...)` grid to avoid padded or irregular output.

Native `Heun` and `RungeKutta4` freeze coupling across stages by default. Set `recompute_coupling_per_stage=True` when instantaneous coupling must retain the base method's full stage order. Delayed coupling that reads only the history does not need it. Delayed coupling that also reads the local state (`DelayedDifferenceCoupling`, `DelayedKuramotoCoupling`) reaches second order only with this flag and `history_interpolation="linear"` together.

Prefer `Heun` for noisy runs: `RungeKutta4` has the same order for statistics at twice the drift evaluations. Use the largest `dt` that resolves the fastest time constant, stays below the shortest relevant delay and leaves the reported statistic unchanged when halved, judged against its spread over several noise keys.

With state-dependent noise, native solvers integrate the Itô form, while `diffrax.Heun` converges to the Stratonovich solution. Do not swap one for the other without the drift correction.

## Warm-start simulations

Use a transient run when the scientific workflow requires settled dynamics:

```python
transient = solve(network, Heun(), t0=0.0, t1=1000.0, dt=1.0)
network.update_history(transient)
solve_fn, config = prepare(network, Heun(), t0=0.0, t1=5000.0, dt=1.0)
result = solve_fn(config)
```

`update_history` requires a three-dimensional solution whose variable names contain every entry in the dynamics model's `STATE_NAMES`. It slices away recorded auxiliaries and warns when the supplied history is shorter than the maximum delay.

## Control long-simulation memory and gradients

Treat these as separate controls:

- `Heun(block_size=K)` checkpoints a nested scan for backward memory and enables block-wise noise generation. It does not remove the stacked trajectory by itself.
- `observe=monitor` computes and returns the requested scientific time series inside native-solver blocks, avoiding retention of the full-rate trajectory when the monitor emits fewer samples.
- `Heun(grad_horizon=W)` applies truncated backpropagation through time. The forward trajectory is unchanged, but gradients no longer cross window boundaries.
- `block_size` controls memory granularity; `grad_horizon` controls scientific credit-assignment horizon. Do not equate them.
- `Heun(gradient=DelayAdjoint())` differentiates delayed couplings in reverse mode without passing a gradient for the whole history through every step. For fits of delayed networks it needs much less memory than the default `Autodiff()` and is usually faster, most clearly for single fits and on CPU. For large GPU batches of large dense networks `Autodiff()` can be faster if it fits in memory; time both. It supports `grad`, `jacrev`, `vmap`, `pmap`, `block_size`, `observe=` and the same `horizon` windows, but not `jvp`/`jacfwd` on the simulation. Unsupported couplings fall back to `Autodiff` with a warning (`on_unsupported="error"` raises); check `model.gradient.accelerated`.
- For long BOLD fits, combine them: `Heun(gradient=DelayAdjoint(), block_size=K)` with `observe=monitor` and `K` equal to one monitor sampling interval in steps.

With default streaming noise, changing `block_size` changes the realization even
with the same key, including in forward-only blocked runs. For common-random-number
comparisons, keep both key and block size fixed while varying `grad_horizon`;
choose a block size dividing every compared horizon. Non-multiple horizons are
rounded with a warning. Forward invariance assumes fixed noise. If comparing
different block sizes is necessary, one identical injected full tensor via
`config._internal.noise_samples` preserves noise, but costs full-tensor memory
and relies on an experimental internal path.

For delayed networks, keep the default `circular` history buffer. The `preallocated` strategy grows with the simulation length; with `Autodiff` and `block_size` it is saved at every block boundary and can outweigh the checkpointing benefit. The delay adjoint carries only the readable part of the history across blocks.

The temporary `reduce=` API and its reducer factories are deprecated in 0.5.0
and will be removed in 0.6.0. Use `observe=` followed by ordinary post-hoc
statistics.

## Diagnose failures

- Unknown coupling key: compare `network.coupling` keys with `dynamics.COUPLING_INPUTS`.
- Missing coupling key: confirm zero-filling is scientifically intended.
- Delay error: pair a delayed coupling subclass with a delay graph and ensure history covers the maximum delay.
- Shape mismatch: distinguish integrated states from recorded variables of interest.
- Different stochastic results: compare keys and block/noise strategy before blaming the solver.
- Recompilation or tracer errors: keep shapes/static choices fixed and avoid Python/NumPy conversions inside transformed functions.
- Unexpected parameter invariance: confirm the edited config path is read by the selected component and assert an output changes.
