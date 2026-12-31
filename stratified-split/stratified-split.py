
import numpy as np

def stratified_split(X: list, y: list, test_size: float = 0.2, seed: int = 42) -> dict:
    X = np.array(X)
    y = np.array(y)

    rng = np.random.default_rng(seed)

    train_indices = []
    test_indices = []

    for label in np.unique(y):
        indices = np.where(y == label)[0]
        shuffled = rng.permutation(indices)

        n_test = round(len(indices) * test_size)

        if len(indices) > 1:
            n_test = min(n_test, len(indices) - 1)

        test_indices.extend(shuffled[:n_test])
        train_indices.extend(shuffled[n_test:])

    train_indices = np.sort(train_indices)
    test_indices = np.sort(test_indices)

    return {
        "X_train": X[train_indices],
        "X_test": X[test_indices],
        "y_train": y[train_indices],
        "y_test": y[test_indices]
    }