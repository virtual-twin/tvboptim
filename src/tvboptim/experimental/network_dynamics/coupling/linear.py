"""Concrete coupling implementations.

This module provides common coupling functions:
- LinearCoupling: Simple linear coupling
- DifferenceCoupling: Coupling based on state differences
- DelayedLinearCoupling: Linear coupling with delays
"""

import warnings

import jax.numpy as jnp

from ..core.bunch import Bunch
from .base import PER_SOURCE, DelayedCoupling, InstantaneousCoupling


class LinearCoupling(InstantaneousCoupling):
    """Simple linear coupling function.

    Standard linear coupling with gain and offset parameters, implementing the
    transformation:

    $$c = G \\cdot \\sum_{j} w_{ij} x_j + b$$

    where $w_{ij}$ are the graph weights, $x_j$ are the incoming states, $G$ is the
    global coupling strength, and $b$ is an offset term.

    Parameters
    ----------
    source : str or list of str
        State name(s) to collect from connected nodes (required)
    local : str or list of str, optional
        State name(s) from current node (default: ``[]``)

    Attributes
    ----------
    N_OUTPUT_STATES : PER_SOURCE
        One output channel per source state
    DEFAULT_PARAMS : Bunch
        Default parameters: ``G=1.0`` (global coupling strength), ``b=0.0`` (offset/bias)

    Examples
    --------
    >>> # Couple via 'x' state from connected nodes
    >>> coupling = LinearCoupling(source='x', G=1.0)
    >>>
    >>> # With offset
    >>> coupling = LinearCoupling(source='x', G=0.5, b=0.1)
    """

    N_OUTPUT_STATES = PER_SOURCE
    DEFAULT_PARAMS = Bunch(G=1.0, b=0.0)

    # No pre() override: the default identity runs on source-node messages.

    def post(
        self, summed_inputs: jnp.ndarray, local_states: jnp.ndarray, params: Bunch
    ) -> jnp.ndarray:
        """Apply linear transformation to summed inputs.

        Parameters
        ----------
        summed_inputs : jnp.ndarray
            Summed coupling inputs with shape ``[n_inputs, n_nodes]``
        local_states : jnp.ndarray
            Local states (not used)
        params : Bunch
            Parameters with G (coupling strength) and b (offset)

        Returns
        -------
        jnp.ndarray
            Transformed coupling with shape ``[n_inputs, n_nodes]``
        """
        return params.G * summed_inputs + params.b


class SumLinearCoupling(LinearCoupling):
    """Linear coupling of the sum of several source states.

    Adds the source states of each sending node before transport, giving one
    output channel:

    $$c_i = G \\cdot \\sum_{j} w_{ij} \\sum_{s} x_{s,j} + b$$

    Equivalent to summing the channels of ``LinearCoupling`` with the same
    sources, at the cost of a single transport.

    Parameters
    ----------
    source : list of str
        State names to sum on each sending node (required)

    Attributes
    ----------
    N_OUTPUT_STATES : int
        Number of output coupling states: ``1``
    DEFAULT_PARAMS : Bunch
        Default parameters: ``G=1.0`` (global coupling strength), ``b=0.0`` (offset/bias)

    Examples
    --------
    >>> coupling = SumLinearCoupling(source=("xi1", "xi2", "xi3"), G=0.1)
    """

    N_OUTPUT_STATES = 1
    PRE_PARAMS = ()

    def pre(
        self, incoming_states: jnp.ndarray, local_states: jnp.ndarray, params: Bunch
    ) -> jnp.ndarray:
        """Sum the source states into one message ``[1, *M]``."""
        return incoming_states.sum(axis=0, keepdims=True)


class FastLinearCoupling(LinearCoupling):
    """Deprecated compatibility spelling for :class:`LinearCoupling`.

    ``LinearCoupling`` now uses the same incoming-only node-message path, so a
    separate fast implementation is unnecessary. This wrapper preserves the
    historical ``local_states=...`` source spelling while forwarding all math
    to ``LinearCoupling``.

    $$c = G \\cdot \\sum_{j} w_{ij} x_j + b$$

    Parameters
    ----------
    incoming_states : str or list of str, optional
        Preferred source-state spelling.
    local_states : str or list of str, optional
        Deprecated historical alias for ``incoming_states``.

    Notes
    -----
    New code should construct ``LinearCoupling(source=...)`` directly.

    Examples
    --------
    >>> # Historical spelling; emits DeprecationWarning
    >>> coupling = FastLinearCoupling(local_states='S', G=1.0)
    """

    def __init__(self, incoming_states=None, local_states=None, **kwargs):
        """Accept the historical ``local_states`` spelling as a source alias."""
        warnings.warn(
            "FastLinearCoupling is deprecated; use LinearCoupling(source=...) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        if incoming_states is not None and local_states is not None:
            raise ValueError(
                "FastLinearCoupling accepts either incoming_states or the "
                "historical local_states alias, not both"
            )
        source_states = incoming_states if incoming_states is not None else local_states
        super().__init__(source=source_states, local=[], **kwargs)


class DifferenceCoupling(InstantaneousCoupling):
    """Diffusive coupling based on state differences.

    Computes coupling based on the difference between incoming and local states,
    implementing:

    $$c_i = G \\cdot \\sum_{j} w_{ij} (x_j - x_i)$$

    This type of coupling is useful for synchronization and consensus dynamics,
    as it drives nodes toward common states. Automatically uses sparse-optimized
    computation for sparse graphs.

    The same coupling can be written as ``LinearCoupling`` on a graph Laplacian,
    which avoids per-connection differences but rounds near synchrony. See the
    coupling guide.

    Parameters
    ----------
    source : str or list of str
        State name(s) to collect from connected nodes (required)
    local : str or list of str
        State name(s) from current node, paired in order with ``source``

    Attributes
    ----------
    N_OUTPUT_STATES : PER_SOURCE
        One output channel per source state
    DEFAULT_PARAMS : Bunch
        Default parameters: ``G=1.0`` (global coupling strength)

    Examples
    --------
    >>> # Diffusive coupling via 'x' state
    >>> coupling = DifferenceCoupling(source='x', local='x', G=1.0)
    """

    N_OUTPUT_STATES = PER_SOURCE
    DEFAULT_PARAMS = Bunch(G=1.0)
    PRE_USES_LOCAL = True

    def pre(
        self, incoming_states: jnp.ndarray, local_states: jnp.ndarray, params: Bunch
    ) -> jnp.ndarray:
        """Compute an elementwise difference on aligned messages.

        Args:
            incoming_states: Source states ``[n_incoming, *M]``.
            local_states: Target states aligned as ``[n_local, *M]``.
            params: Coupling parameters (not used in pre)

        Returns:
            State differences ``[n_output, *M]``. ``M`` is a dense
            target/source grid or the prepared sparse edge axis.
        """
        return incoming_states - local_states

    def post(
        self, summed_inputs: jnp.ndarray, local_states: jnp.ndarray, params: Bunch
    ) -> jnp.ndarray:
        """Apply coupling strength to summed differences.

        Args:
            summed_inputs: Summed differences [n_inputs, n_nodes]
            local_states: Local states (not used)
            params: Bunch with G

        Returns:
            Scaled coupling [n_inputs, n_nodes]
        """
        return params.G * summed_inputs


class SigmoidCoupling(InstantaneousCoupling):
    """Linear coupling with sigmoid post-processing.

    Applies a sigmoid nonlinearity after linear transformation, implementing:

    $$c = G \\cdot \\sigma\\left(s \\cdot (a \\cdot \\sum_{j} w_{ij} x_j + b - m)\\right)$$

    where $\\sigma(x) = 1/(1+e^{-x})$ is the sigmoid function, $s$ is the slope,
    and $m$ is the midpoint. Useful for saturating coupling effects.

    Parameters
    ----------
    source : str or list of str
        State name(s) to collect from connected nodes (required)
    local : str or list of str, optional
        State name(s) from current node (default: ``[]``)

    Attributes
    ----------
    N_OUTPUT_STATES : PER_SOURCE
        One output channel per source state
    DEFAULT_PARAMS : Bunch
        Default parameters: ``G=1.0`` (global coupling strength), ``a=1.0`` (input scaling),
        ``b=0.0`` (offset), ``slope=1.0`` (sigmoid steepness), ``midpoint=0.0`` (sigmoid center)

    Examples
    --------
    >>> coupling = SigmoidCoupling(source='x', G=1.0, slope=2.0, midpoint=0.0)
    """

    N_OUTPUT_STATES = PER_SOURCE
    DEFAULT_PARAMS = Bunch(G=1.0, a=1.0, b=0.0, slope=1.0, midpoint=0.0)

    def post(
        self, summed_inputs: jnp.ndarray, local_states: jnp.ndarray, params: Bunch
    ) -> jnp.ndarray:
        """Apply linear transformation followed by sigmoid.

        Args:
            summed_inputs: Summed coupling inputs [n_inputs, n_nodes]
            local_states: Local states (not used)
            params: Bunch with G, a, b, slope, midpoint

        Returns:
            Sigmoid-transformed coupling [n_inputs, n_nodes]
        """
        import jax.nn

        linear = params.a * summed_inputs + params.b
        sigmoid = jax.nn.sigmoid(params.slope * (linear - params.midpoint))
        return params.G * sigmoid


class TanhCoupling(InstantaneousCoupling):
    """Coupling with hyperbolic tangent saturation.

    Applies tanh nonlinearity for symmetric saturation, implementing:

    $$c = G \\cdot \\tanh\\left(s \\cdot \\sum_{j} w_{ij} x_j\\right)$$

    where $s$ is the scaling factor. The tanh function provides symmetric saturation
    in the range $(-1, 1)$.

    Parameters
    ----------
    source : str or list of str
        State name(s) to collect from connected nodes (required)
    local : str or list of str, optional
        State name(s) from current node (default: ``[]``)

    Attributes
    ----------
    N_OUTPUT_STATES : PER_SOURCE
        One output channel per source state
    DEFAULT_PARAMS : Bunch
        Default parameters: ``G=0.5`` (global coupling strength), ``scale=2.0`` (scaling before tanh)

    Examples
    --------
    >>> coupling = TanhCoupling(source='x', G=0.5, scale=2.0)
    """

    N_OUTPUT_STATES = PER_SOURCE
    DEFAULT_PARAMS = Bunch(G=0.5, scale=2.0)

    def post(
        self, summed_inputs: jnp.ndarray, local_states: jnp.ndarray, params: Bunch
    ) -> jnp.ndarray:
        """Apply tanh saturation to summed inputs.

        Args:
            summed_inputs: Summed coupling inputs [n_inputs, n_nodes]
            local_states: Local states (not used)
            params: Bunch with G, scale

        Returns:
            Tanh-transformed coupling [n_inputs, n_nodes]
        """
        return params.G * jnp.tanh(params.scale * summed_inputs)


# Delayed coupling variants


class DelayedLinearCoupling(DelayedCoupling):
    """Linear coupling with transmission delays.

    Standard linear coupling with delays between nodes, implementing:

    $$c_i(t) = G \\cdot \\sum_{j} w_{ij} x_j(t - \\tau_{ij}) + b$$

    where $\\tau_{ij}$ are the transmission delays between nodes.

    Parameters
    ----------
    source : str or list of str
        State name(s) to collect from connected nodes (required)
    local : str or list of str, optional
        State name(s) from current node (default: ``[]``)

    Attributes
    ----------
    N_OUTPUT_STATES : PER_SOURCE
        One output channel per source state
    DEFAULT_PARAMS : Bunch
        Default parameters: ``G=1.0`` (coupling strength), ``b=0.0`` (offset/bias)

    Examples
    --------
    >>> coupling = DelayedLinearCoupling(source='S', G=1.0)
    """

    N_OUTPUT_STATES = PER_SOURCE
    DEFAULT_PARAMS = Bunch(G=1.0, b=0.0)

    def post(
        self, summed_inputs: jnp.ndarray, local_states: jnp.ndarray, params: Bunch
    ) -> jnp.ndarray:
        """Apply linear transformation to summed delayed inputs.

        Args:
            summed_inputs: Summed delayed coupling inputs [n_inputs, n_nodes]
            local_states: Local states (not used)
            params: Bunch with G, b

        Returns:
            Transformed coupling [n_inputs, n_nodes]
        """
        return params.G * summed_inputs + params.b


class DelayedSumLinearCoupling(DelayedLinearCoupling):
    """Delayed linear coupling of the sum of several source states.

    Delayed counterpart of ``SumLinearCoupling``:

    $$c_i(t) = G \\cdot \\sum_{j} w_{ij} \\sum_{s} x_{s,j}(t - \\tau_{ij}) + b$$

    Parameters
    ----------
    source : list of str
        State names to sum on each sending node (required)

    Attributes
    ----------
    N_OUTPUT_STATES : int
        Number of output coupling states: ``1``
    DEFAULT_PARAMS : Bunch
        Default parameters: ``G=1.0`` (coupling strength), ``b=0.0`` (offset/bias)

    Examples
    --------
    >>> coupling = DelayedSumLinearCoupling(source=("xi1", "xi2", "xi3"), G=0.1)
    """

    N_OUTPUT_STATES = 1
    PRE_PARAMS = ()

    def pre(
        self, delayed_states: jnp.ndarray, local_states: jnp.ndarray, params: Bunch
    ) -> jnp.ndarray:
        """Sum the delayed source states into one message ``[1, *M]``."""
        return delayed_states.sum(axis=0, keepdims=True)


class DelayedDifferenceCoupling(DelayedCoupling):
    """Diffusive coupling with transmission delays.

    Computes coupling based on the difference between delayed incoming states
    and current local states, implementing:

    $$c_i(t) = G \\cdot \\sum_{j} w_{ij} (x_j(t - \\tau_{ij}) - x_i(t))$$

    This combines diffusive coupling with delayed transmission, useful for modeling
    synchronization dynamics with finite propagation speeds.

    The sum is evaluated as ``sum_j w_ij x_j(t - tau_ij) - x_i(t) sum_j w_ij``.
    Close to synchrony the two terms nearly cancel. The result then carries
    rounding of order ``eps * |x_i| * sum_j w_ij`` where a sum of
    per-connection differences would be exactly zero. This matters mostly in
    float32 for states with a large common offset. Use float64 when small
    deviations from synchrony are the quantity of interest.

    Parameters
    ----------
    source : str or list of str
        State name(s) to collect from connected nodes (required)
    local : str or list of str
        State name(s) from current node, paired in order with ``source``

    Attributes
    ----------
    N_OUTPUT_STATES : PER_SOURCE
        One output channel per source state
    DEFAULT_PARAMS : Bunch
        Default parameters: ``G=1.0`` (global coupling strength)

    Examples
    --------
    >>> coupling = DelayedDifferenceCoupling(source='x', local='x', G=1.0)
    """

    N_OUTPUT_STATES = PER_SOURCE
    DEFAULT_PARAMS = Bunch(G=1.0)
    PRE_USES_LOCAL = True
    PRE_PARAMS = ()
    _APPEND_WEIGHT_SUM = True

    def pre_source(self, incoming_states, params):
        """Send the raw source signals."""
        return incoming_states

    def pre_target(self, summed, local_states, params):
        """Subtract the local state times the weight sum (last row of ``summed``)."""
        return summed[:-1] - local_states * summed[-1:]

    def pre(
        self, delayed_states: jnp.ndarray, local_states: jnp.ndarray, params: Bunch
    ) -> jnp.ndarray:
        """Compute an elementwise delayed/local difference on aligned messages.

        Args:
            delayed_states: Delayed source states ``[n_incoming, *M]``.
            local_states: Current target states aligned as ``[n_local, *M]``.
            params: Coupling parameters (not used in pre)

        Returns:
            State differences ``[n_output, *M]``. ``M`` is a dense
            target/source grid or the prepared sparse edge axis.
        """
        return delayed_states - local_states

    def post(
        self, summed_inputs: jnp.ndarray, local_states: jnp.ndarray, params: Bunch
    ) -> jnp.ndarray:
        """Apply coupling strength to summed delayed differences.

        Args:
            summed_inputs: Summed differences [n_inputs, n_nodes]
            local_states: Local states (not used)
            params: Bunch with G

        Returns:
            Scaled coupling [n_inputs, n_nodes]
        """
        return params.G * summed_inputs


class DelayedSigmoidCoupling(DelayedCoupling):
    """Sigmoid coupling with transmission delays.

    Applies sigmoid nonlinearity to delayed coupling inputs, implementing:

    $$c_i(t) = G \\cdot \\sigma\\left(s \\cdot \\left(\\sum_{j} w_{ij} x_j(t - \\tau_{ij}) - m\\right)\\right)$$

    where $\\sigma(x) = 1/(1+e^{-x})$ is the sigmoid function, $s$ is the slope,
    and $m$ is the midpoint.

    Parameters
    ----------
    source : str or list of str
        State name(s) to collect from connected nodes (required)

    Attributes
    ----------
    N_OUTPUT_STATES : PER_SOURCE
        One output channel per source state
    DEFAULT_PARAMS : Bunch
        Default parameters: ``G=1.0`` (global coupling strength), ``slope=1.0`` (sigmoid steepness),
        ``midpoint=0.0`` (sigmoid center)

    Examples
    --------
    >>> coupling = DelayedSigmoidCoupling(source='x', G=1.0, slope=1.0, midpoint=0.0)
    """

    N_OUTPUT_STATES = PER_SOURCE
    DEFAULT_PARAMS = Bunch(G=1.0, slope=1.0, midpoint=0.0)

    def post(
        self, summed_inputs: jnp.ndarray, local_states: jnp.ndarray, params: Bunch
    ) -> jnp.ndarray:
        """Apply sigmoid to summed delayed inputs.

        Args:
            summed_inputs: Summed delayed coupling inputs [n_inputs, n_nodes]
            local_states: Local states (not used)
            params: Bunch with G, slope, midpoint

        Returns:
            Sigmoid-transformed coupling [n_inputs, n_nodes]
        """
        import jax.nn

        sigmoid = jax.nn.sigmoid(params.slope * (summed_inputs - params.midpoint))
        return params.G * sigmoid
