import numpy as np

def matrix_inverse(A: list) -> np.ndarray | None:
    A = np.array(A, dtype=float)
    n = len(A)

    aug = np.hstack((A, np.eye(n)))

    for i in range(n):
        # Partial pivoting
        pivot = i + np.argmax(np.abs(aug[i:, i]))

        # Check for singular matrix
        if abs(aug[pivot, i]) < 1e-12:
            return None

        # Swap rows
        aug[[i, pivot]] = aug[[pivot, i]]

        # Normalize pivot row
        aug[i] /= aug[i, i]

        # Eliminate other rows
        for j in range(n):
            if j != i:
                aug[j] -= aug[j, i] * aug[i]

    return aug[:, n:]