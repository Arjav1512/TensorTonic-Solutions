import numpy as np

def t_test_one_sample(x: list, mu0: float) -> float:
    x = np.array(x, dtype=float)

    mean = np.mean(x)
    std = np.std(x, ddof=1)

    if std == 0:
        return 0.0 if mean == mu0 else float(np.sign(mean - mu0) * np.inf)

    return float((mean - mu0) / (std / np.sqrt(len(x))))