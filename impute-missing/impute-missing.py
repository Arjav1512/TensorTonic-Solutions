def impute_missing(X: list, strategy: str = "mean") -> np.ndarray:
    arr = np.array(X, dtype=float, copy=True)

    if arr.ndim == 1:
        observed = arr[~np.isnan(arr)]

        if observed.size == 0:
            fill_value = 0.0
        elif strategy == "mean":
            fill_value = np.mean(observed)
        else:
            fill_value = np.median(observed)

        arr[np.isnan(arr)] = fill_value

    else:
        for j in range(arr.shape[1]):
            column = arr[:, j]
            observed = column[~np.isnan(column)]

            if observed.size == 0:
                fill_value = 0.0
            elif strategy == "mean":
                fill_value = np.mean(observed)
            else:
                fill_value = np.median(observed)

            arr[np.isnan(column), j] = fill_value

    return arr