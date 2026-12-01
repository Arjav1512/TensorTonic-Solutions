import numpy as np

def pearson_correlation(X: list) -> np.ndarray:
    X = np.array(X, dtype=float)

    centered = X - np.mean(X, axis=0)

    cov = (centered.T @ centered) / (X.shape[0] - 1)

    std = np.sqrt(np.diag(cov))

    with np.errstate(divide='ignore', invalid='ignore'):
        return cov / np.outer(std, std)