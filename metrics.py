"""State distances and the item-level linear probe for Toy1D."""

import numpy as np


def gap(stored, states):
    """Compute marginal W1 across all items and times, then separately at each time."""
    if stored.ndim != 3 or stored.shape != states.shape or not stored.size:
        raise ValueError("Expected matching, nonempty (items, time, features) arrays")
    if stored.shape[1] < 2:
        raise ValueError("Include the initial state and at least one update")

    pooled = 0.0
    positions = np.zeros(stored.shape[1])
    for k in range(stored.shape[2]):
        a, b = stored[:, :, k], states[:, :, k]
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError("State arrays must be finite")
        # Equal sample counts make W1 the mean distance between sorted values.
        x = np.sort(a.astype(np.float64), axis=0)
        y = np.sort(b.astype(np.float64), axis=0)
        positions += np.abs(x - y).mean(axis=0)
        x = np.sort(x, axis=None)
        y = np.sort(y, axis=None)
        pooled += np.abs(x - y).mean()

    width = stored.shape[2]
    return {"mean_w1": float(pooled / width), "per_position_w1": (positions / width).tolist()}


def probe_r2(states, truth):
    """Hold out 20% of items before flattening the time axis."""
    from sklearn.linear_model import LinearRegression

    if truth.shape[:2] != states.shape[:2] or truth.size != states.shape[0] * states.shape[1]:
        raise ValueError("Expected one decoded coordinate per item and time step")
    n = len(states)
    if n < 2:
        raise ValueError("Need at least two items for the probe")
    order = np.random.default_rng(0).permutation(n)
    split = min(round(0.8 * n), n - 1)
    train, test = np.sort(order[:split]), np.sort(order[split:])
    width = states.shape[-1]
    model = LinearRegression().fit(states[train].reshape(-1, width), truth[train].reshape(-1, 1))
    return float(model.score(states[test].reshape(-1, width), truth[test].reshape(-1, 1)))


def score(stored, states, truth):
    """Table 1 metrics on the same held-out items for each method."""
    if stored.shape[1] < 16:
        raise ValueError("Transient W1 requires positions 1 through 15")
    distances = gap(stored, states)
    return {
        "mean_w1": distances["mean_w1"],
        "transient_w1": max(distances["per_position_w1"][1:16]),
        "probe_r2": probe_r2(states, truth),
        "mse": float(np.mean((states - stored) ** 2)),
    }
