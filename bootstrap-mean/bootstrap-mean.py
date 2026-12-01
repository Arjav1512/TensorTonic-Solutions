import numpy as np

def bootstrap_mean(x: list, n_bootstrap: int = 1000,
                   ci: float = 0.95, seed: int = 0) -> dict:

    x = np.array(x, dtype=float)
    rng = np.random.default_rng(seed)

    indices = rng.integers(0, len(x), size=(n_bootstrap, len(x)))
    means = np.mean(x[indices], axis=1)

    alpha = (1 - ci) / 2

    return {
        "bootstrap_mean": float(np.mean(means)),
        "lower": float(np.percentile(means, alpha * 100)),
        "upper": float(np.percentile(means, (1 - alpha) * 100))
    }